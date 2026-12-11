#import <Foundation/Foundation.h>
#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
#include "native_api.h"
#include "native_tokenizer.h"
#include "native_kernel_config.h"
#include "native_runtime_config.h"
#ifdef NATIVE_HTTP_OWNED_TARGET
#include "native_owned_http_backend.h"
#endif

static volatile sig_atomic_t stopping;
static void stop_server(int signal_number) { (void)signal_number; stopping = 1; }

typedef struct {
    int fd;
    BOOL stream;
    BOOL include_usage;
    BOOL chat;
    BOOL parser_done;
    BOOL output_failed;
    kv_tokenizer_parser *parser;
    __strong NSString *parser_finish;
    __strong NSMutableString *content;
    __strong NSMutableString *reasoning;
    __strong NSMutableArray *tools;
    NSInteger created;
    __strong NSString *request_id;
    __strong NSString *model_id;
    NSTimeInterval deadline;
} Connection;

static BOOL send_bytes(int fd, const void *bytes, size_t length) {
    const char *cursor = bytes;
    while (length) {
        ssize_t sent = send(fd, cursor, length, 0);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) return NO;
        cursor += sent;
        length -= (size_t)sent;
    }
    return YES;
}

static BOOL send_data(int fd, NSData *data) {
    return send_bytes(fd, data.bytes, data.length);
}

static BOOL send_string(int fd, NSString *text) {
    return send_data(fd, [text dataUsingEncoding:NSUTF8StringEncoding]);
}

static NSData *json_data(id value) {
    return [NSJSONSerialization dataWithJSONObject:value options:0 error:NULL];
}

static BOOL response(int fd, int status, id value) {
    NSData *body = json_data(value);
    if (!body) return NO;
    return send_string(fd, [NSString stringWithFormat:
        @"HTTP/1.1 %d %@\r\nContent-Type: application/json\r\nContent-Length: %lu\r\nConnection: close\r\n\r\n",
        status, status == 200 ? @"OK" : @"Error", (unsigned long)body.length]) && send_data(fd, body);
}

static NSDictionary *error_body(NSString *message, int status) {
    return @{@"error": @{@"message": message, @"type": status >= 500 ? @"server_error" : @"invalid_request_error",
        @"param": NSNull.null, @"code": NSNull.null}};
}

static BOOL error_response(int fd, int status, NSString *message) {
    return response(fd, status, error_body(message, status));
}

static BOOL event(int fd, id payload) {
    NSData *data = json_data(payload);
    return data && send_string(fd, @"data: ") && send_data(fd, data) && send_string(fd, @"\n\n");
}

static int cancelled(void *context) {
    Connection *connection = context;
    if (stopping || (connection->deadline && NSProcessInfo.processInfo.systemUptime >= connection->deadline)) return 1;
    struct pollfd watch = {.fd = connection->fd, .events = POLLIN};
    int ready = poll(&watch, 1, 0);
    if (ready <= 0) return 0;
    if (watch.revents & (POLLERR | POLLHUP | POLLNVAL)) return 1;
    char byte;
    return (watch.revents & POLLIN) && recv(connection->fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
}

static NSDictionary *envelope(Connection *connection, NSArray *choices, NSDictionary *usage) {
    NSMutableDictionary *payload = [@{@"id": connection->request_id, @"model": connection->model_id,
        @"object": connection->chat ? (connection->stream ? @"chat.completion.chunk" : @"chat.completion") :
            (connection->stream ? @"token.completion.chunk" : @"token.completion"),
        @"choices": choices} mutableCopy];
    if (connection->chat) payload[@"created"] = @(connection->created);
    if (usage) payload[@"usage"] = usage;
    else if (connection->include_usage) payload[@"usage"] = NSNull.null;
    return payload;
}

static NSString *owned_text(kv_tokenizer_bytes bytes) {
    NSString *text = bytes.data ? [[NSString alloc] initWithBytes:bytes.data length:bytes.len encoding:NSUTF8StringEncoding] : nil;
    kv_tokenizer_bytes_free(bytes);
    return text;
}

static id owned_json(kv_tokenizer_bytes bytes) {
    NSData *data = bytes.data ? [NSData dataWithBytes:bytes.data length:bytes.len] : nil;
    kv_tokenizer_bytes_free(bytes);
    return data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] : nil;
}

static BOOL chat_delta(Connection *connection, NSDictionary *delta, id finish) {
    return event(connection->fd, envelope(connection, @[@{@"index": @0, @"delta": delta,
        @"finish_reason": finish}], nil));
}

static void parser_event(void *context, uint32_t kind, const uint8_t *payload, size_t len) {
    Connection *connection = context;
    if (connection->output_failed) return;
    NSDictionary *delta;
    if (kind == KV_TOKENIZER_TOOL) {
        NSData *data = [NSData dataWithBytes:payload length:len];
        NSDictionary *parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
        if (!parsed) { connection->output_failed = YES; return; }
        NSMutableDictionary *tool = [parsed mutableCopy];
        tool[@"index"] = @(connection->tools.count);
        [connection->tools addObject:parsed];
        delta = @{@"tool_calls": @[tool]};
    } else {
        NSString *text = [[NSString alloc] initWithBytes:payload length:len encoding:NSUTF8StringEncoding];
        if (!text) { connection->output_failed = YES; return; }
        if (kind == KV_TOKENIZER_REASONING) {
            [connection->reasoning appendString:text];
            delta = @{@"reasoning_content": text};
        } else {
            [connection->content appendString:text];
            delta = @{@"content": text};
        }
    }
    if (connection->stream && !chat_delta(connection, delta, NSNull.null)) connection->output_failed = YES;
}

static int emit_token(void *context, size_t token) {
    Connection *connection = context;
    if (cancelled(context)) return 1;
    if (connection->chat) {
        @autoreleasepool {
            bool done = false, tool_calls = false;
            int status = kv_tokenizer_parser_feed_events(connection->parser, (uint32_t)token, parser_event, connection, &done, &tool_calls);
            connection->parser_done = done;
            connection->parser_finish = tool_calls ? @"tool_calls" : @"stop";
            if (status) connection->output_failed = YES;
            return connection->output_failed || connection->parser_done;
        }
    }
    if (!connection->stream) return 0;
    @autoreleasepool {
        return !event(connection->fd, envelope(connection, @[@{@"index": @0,
            @"token_ids": @[@(token)], @"finish_reason": NSNull.null}], nil));
    }
}

static BOOL is_boolean(id value) {
    return value && CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID();
}

static BOOL number(id value, double min, double max, BOOL integer) {
    if (![value isKindOfClass:NSNumber.class] || is_boolean(value)) return NO;
    double n = [value doubleValue];
    return isfinite(n) && n >= min && n <= max && (!integer || floor(n) == n);
}

static BOOL token_array(id value, size_t vocabulary, NSMutableData *storage) {
    if (![value isKindOfClass:NSArray.class]) return NO;
    for (id item in value) {
        if (!number(item, 0, vocabulary - 1, YES)) return NO;
        size_t token = [item unsignedLongLongValue];
        [storage appendBytes:&token length:sizeof(token)];
    }
    return YES;
}

static void generate(int fd, id body, native_api_model *model, NSString *model_id,
                     size_t capacity, size_t chunk, NSTimeInterval timeout, kv_tokenizer *tokenizer, BOOL chat) {
    if (![body isKindOfClass:NSDictionary.class]) {
        error_response(fd, 400, @"Expected JSON object"); return;
    }
    NSDictionary *request = body;
    NSMutableSet *allowed = [NSMutableSet setWithArray:@[@"model", @"prompt_token_ids", @"eos_token_ids",
        @"max_tokens", @"max_completion_tokens", @"temperature", @"top_p", @"top_k", @"seed",
        @"stream", @"stream_options", @"n"]];
    if (chat) {
        [allowed minusSet:[NSSet setWithArray:@[@"prompt_token_ids", @"eos_token_ids"]]];
        [allowed addObjectsFromArray:@[@"messages", @"tools", @"tool_choice", @"reasoning_effort", @"add_generation_prompt"]];
    }
    for (NSString *key in request) if (![allowed containsObject:key]) {
        error_response(fd, 400, [@"Unsupported parameter: " stringByAppendingString:key]); return;
    }
    if ((!chat || request[@"model"]) && ![request[@"model"] isKindOfClass:NSString.class]) {
        error_response(fd, 400, @"model is required"); return;
    }
    if (request[@"model"] && ![request[@"model"] isEqual:model_id]) {
        error_response(fd, 404, @"Model not found"); return;
    }
    size_t vocab = native_api_model_vocabulary(model);
    NSMutableData *prompt = [NSMutableData data], *eos = [NSMutableData data];
    id prompt_ids = request[@"prompt_token_ids"], eos_ids = request[@"eos_token_ids"] ?: @[];
    NSData *tool_names = nil;
    if (chat) {
        if (request[@"add_generation_prompt"] && !is_boolean(request[@"add_generation_prompt"])) { error_response(fd, 400, @"Invalid add_generation_prompt"); return; }
        if (!tokenizer) { error_response(fd, 503, @"Tokenizer unavailable"); return; }
        NSData *data = json_data(request);
        kv_tokenizer_bytes out = {0}, error = {0};
        if (kv_tokenizer_chat(tokenizer, data.bytes, data.length, true, true, NULL, &out, &error)) {
            error_response(fd, 400, owned_text(error) ?: @"Chat preparation failed"); return;
        }
        NSDictionary *prepared = owned_json(out);
        prompt_ids = prepared[@"ids"];
        tool_names = json_data(prepared[@"tool_names"]);
        if (!tool_names || kv_tokenizer_special(tokenizer, &out, &error)) {
            kv_tokenizer_bytes_free(error);
            error_response(fd, 500, @"Tokenizer metadata unavailable"); return;
        }
        NSDictionary *special = owned_json(out);
        eos_ids = @[special[@"eos"], special[@"user"], special[@"system"], special[@"tool"]];
    }
    if (!token_array(prompt_ids, vocab, prompt) || !prompt.length ||
        !token_array(eos_ids, vocab, eos)) {
        error_response(fd, 400, @"Expected valid prompt_token_ids and eos_token_ids arrays"); return;
    }
    size_t prompt_count = prompt.length / sizeof(size_t);
    id limit = request[@"max_completion_tokens"] ?: request[@"max_tokens"] ?: @(MIN((size_t)128, capacity - MIN(prompt_count, capacity) + 1));
    id temperature = request[@"temperature"] ?: @0;
    id top_p = request[@"top_p"] ?: @1;
    id top_k = request[@"top_k"] ?: @0;
    id seed = request[@"seed"] ?: @0;
    id stream = request[@"stream"] ?: @NO;
    id stream_options = request[@"stream_options"] ?: @{};
    if (request[@"max_tokens"] && request[@"max_completion_tokens"]) {
        error_response(fd, 400, @"Specify only one of max_tokens and max_completion_tokens"); return;
    }
    if (!number(limit, 1, capacity, YES)) {
        error_response(fd, 400, [NSString stringWithFormat:@"Maximum output tokens must be an integer between 1 and %zu", capacity]); return;
    }
    if (prompt_count > capacity || [limit unsignedLongLongValue] - 1 > capacity - prompt_count) {
        error_response(fd, 400, [NSString stringWithFormat:
            @"Context capacity exceeded: prompt has %zu tokens, requested output is %@ tokens, capacity is %zu",
            prompt_count, limit, capacity]); return;
    }
    if (
        !number(temperature, 0, 2, NO) || !number(top_p, 0, 1, NO) ||
        !number(top_k, 0, vocab, YES) || !number(seed, 0, 9007199254740991., YES) ||
        !number(request[@"n"] ?: @1, 1, 1, YES) || !is_boolean(stream) ||
        ![stream_options isKindOfClass:NSDictionary.class] ||
        ([stream_options count] && ![stream_options[@"include_usage"] isKindOfClass:NSNumber.class]) ||
        [stream_options count] > 1 || !is_boolean(stream_options[@"include_usage"] ?: @NO) ||
        (request[@"stream_options"] && ![stream boolValue])) {
        error_response(fd, 400, @"Invalid sampling or streaming parameters (temperature, top_p, top_k, seed, n, stream, or stream_options)"); return;
    }
    native_generation_options options = {.vocab_size = vocab, .max_new_tokens = [limit unsignedLongLongValue],
        .eos_tokens = eos.bytes, .eos_count = eos.length / sizeof(size_t), .temperature = [temperature doubleValue],
        .top_p = [top_p doubleValue], .top_k = [top_k unsignedLongLongValue]};
#ifdef NATIVE_HTTP_OWNED_TARGET
    if (options.temperature != 0 || options.top_p != 1 || options.top_k != 0) {
        error_response(fd, 400, @"Owned Metal target supports only greedy generation (temperature=0, top_p=1, top_k=0)"); return;
    }
#endif
    NSString *request_id = [ (chat ? @"chatcmpl-" : @"tok-") stringByAppendingString:NSUUID.UUID.UUIDString];
    Connection connection = {.fd = fd, .stream = [stream boolValue],
        .include_usage = [stream_options[@"include_usage"] boolValue], .request_id = request_id,
        .model_id = model_id, .deadline = timeout ? NSProcessInfo.processInfo.systemUptime + timeout : 0};
    connection.chat = chat;
    if (chat) {
        connection.created = (NSInteger)NSDate.date.timeIntervalSince1970;
        connection.content = [NSMutableString string];
        connection.reasoning = [NSMutableString string];
        connection.tools = [NSMutableArray array];
        kv_tokenizer_bytes error = {0};
        if (kv_tokenizer_parser_open(tokenizer, tool_names.bytes, tool_names.length, &connection.parser, &error)) {
            error_response(fd, 500, owned_text(error) ?: @"Parser allocation failed"); return;
        }
    }
    native_api_session *session = native_api_session_open_chunked(model, capacity, 0, chunk);
    size_t *output = calloc(options.max_new_tokens, sizeof(size_t));
    if (!session || !output) {
        if (session) native_api_session_close(session);
        kv_tokenizer_parser_free(connection.parser);
        free(output); error_response(fd, 503, @"Session allocation failed"); return;
    }
    if (connection.stream && !send_string(fd, @"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")) {
        native_api_session_close(session); kv_tokenizer_parser_free(connection.parser); free(output); return;
    }
    if (chat && connection.stream && !chat_delta(&connection, @{@"role": @"assistant"}, NSNull.null)) {
        native_api_session_close(session); kv_tokenizer_parser_free(connection.parser); free(output); return;
    }
    native_generation_result result = {0};
    int ok = native_api_session_generate(session, &options, prompt.bytes, prompt_count,
        [seed unsignedLongLongValue], cancelled, &connection, emit_token, &connection,
        output, options.max_new_tokens, &result);
    native_api_session_close(session);
    BOOL interrupted = cancelled(&connection) || (result.stop == NATIVE_GENERATION_CANCELLED && !connection.parser_done);
    if (chat && ok && !interrupted && !connection.output_failed) {
        bool done = false, tool_calls = false;
        int status = kv_tokenizer_parser_close_events(connection.parser, parser_event, &connection, &done, &tool_calls);
        connection.parser_done = done;
        connection.parser_finish = tool_calls ? @"tool_calls" : @"stop";
        if (status) connection.output_failed = YES;
    }
    if (!ok || interrupted || connection.output_failed) {
        int status = connection.output_failed ? 500 : interrupted ? 504 : 500;
        NSString *message = status == 504 ? @"Generation cancelled" : @"Generation failed";
        if (connection.stream) {
            event(fd, error_body(message, status)); send_string(fd, @"data: [DONE]\n\n");
        } else error_response(fd, status, message);
    } else {
        NSString *finish = result.stop == NATIVE_GENERATION_EOS ? @"stop" : @"length";
        NSDictionary *usage = @{@"prompt_tokens": @(result.prompt_forwarded),
            @"completion_tokens": @(result.generated), @"total_tokens": @(result.prompt_forwarded + result.generated)};
        NSMutableArray *tokens = [NSMutableArray array];
        if (!connection.stream) for (size_t i = 0; i < result.generated; ++i) [tokens addObject:@(output[i])];
        NSArray *choices = @[@{@"index": @0, @"token_ids": tokens, @"finish_reason": finish}];
        if (chat) {
            if (connection.parser_done) finish = connection.parser_finish;
            if (connection.stream) {
                chat_delta(&connection, @{}, finish);
                if (connection.include_usage) event(fd, envelope(&connection, @[], usage));
                send_string(fd, @"data: [DONE]\n\n");
            } else {
                NSMutableDictionary *message = [@{@"role": @"assistant", @"content": connection.content.length || !connection.tools.count ? connection.content : NSNull.null} mutableCopy];
                if (connection.reasoning.length) message[@"reasoning_content"] = connection.reasoning;
                if (connection.tools.count) message[@"tool_calls"] = connection.tools;
                response(fd, 200, envelope(&connection, @[@{@"index": @0, @"message": message, @"finish_reason": finish}], usage));
            }
        } else if (connection.stream) {
            event(fd, envelope(&connection, choices, nil));
            if (connection.include_usage) event(fd, envelope(&connection, @[], usage));
            send_string(fd, @"data: [DONE]\n\n");
        } else response(fd, 200, envelope(&connection, choices, usage));
    }
    kv_tokenizer_parser_free(connection.parser);
    free(output);
}

static void handle(int fd, native_api_model *model, NSString *model_id, size_t capacity,
                   size_t chunk, NSTimeInterval timeout, NSString *api_key, kv_tokenizer *tokenizer) {
    NSMutableData *header = [NSMutableData data];
    char byte;
    while (header.length < 16384 && recv(fd, &byte, 1, 0) == 1) {
        [header appendBytes:&byte length:1];
        if (header.length >= 4 && !memcmp((const char *)header.bytes + header.length - 4, "\r\n\r\n", 4)) break;
    }
    if (header.length < 4 || memcmp((const char *)header.bytes + header.length - 4, "\r\n\r\n", 4)) {
        error_response(fd, 400, @"Invalid HTTP headers"); return;
    }
    NSString *text = [[NSString alloc] initWithData:header encoding:NSUTF8StringEncoding];
    NSArray *lines = [text componentsSeparatedByString:@"\r\n"];
    NSArray *request = [lines.firstObject componentsSeparatedByString:@" "];
    if (request.count != 3 || ![@[@"HTTP/1.0", @"HTTP/1.1"] containsObject:request[2]]) {
        error_response(fd, 400, @"Invalid HTTP request line"); return;
    }
    NSMutableDictionary *headers = [NSMutableDictionary dictionary];
    for (NSUInteger i = 1; i < lines.count && [lines[i] length]; ++i) {
        NSString *line = lines[i];
        NSRange colon = [line rangeOfString:@":"];
        if (colon.location == NSNotFound) { error_response(fd, 400, @"Invalid HTTP header"); return; }
        NSString *key = [[line substringToIndex:colon.location] lowercaseString];
        if (headers[key]) { error_response(fd, 400, @"Duplicate HTTP header"); return; }
        headers[key] = [[line substringFromIndex:colon.location + 1] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
    }
    if (api_key && ![headers[@"authorization"] isEqual:[@"Bearer " stringByAppendingString:api_key]]) {
        error_response(fd, 401, @"Invalid API key"); return;
    }
    if ([request[0] isEqual:@"GET"]) {
        if ([request[1] isEqual:@"/readyz"]) response(fd, 200, @{@"ready": @YES});
        else if ([request[1] isEqual:@"/v1/models"]) response(fd, 200, @{@"object": @"list", @"data": @[@{@"id": model_id, @"object": @"model", @"created": @0, @"owned_by": @"local"}]});
        else error_response(fd, 404, @"Route not found");
        return;
    }
    if (![request[0] isEqual:@"POST"] || ![@[@"/v1/token/completions", @"/v1/chat/completions", @"/v1/render", @"/v1/tokenize", @"/v1/detokenize", @"/apply-template", @"/tokenize", @"/chat/completions"] containsObject:request[1]]) {
        error_response(fd, 404, @"Route not found"); return;
    }
    NSString *length_text = headers[@"content-length"];
    if (headers[@"transfer-encoding"] || !length_text.length ||
        [length_text rangeOfCharacterFromSet:[[NSCharacterSet characterSetWithCharactersInString:@"0123456789"] invertedSet]].location != NSNotFound ||
        length_text.longLongValue <= 0 || length_text.longLongValue > 1024 * 1024) {
        error_response(fd, 400, @"Invalid Content-Length or Transfer-Encoding"); return;
    }
    NSMutableData *body = [NSMutableData dataWithLength:(NSUInteger)length_text.longLongValue];
    size_t read_count = 0;
    while (read_count < body.length) {
        ssize_t got = recv(fd, (char *)body.mutableBytes + read_count, body.length - read_count, 0);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) { error_response(fd, 400, @"Incomplete request body"); return; }
        read_count += (size_t)got;
    }
    id parsed = [NSJSONSerialization JSONObjectWithData:body options:0 error:NULL];
    NSString *route = request[1];
    if ([route hasSuffix:@"/completions"]) {
        generate(fd, parsed, model, model_id, capacity, chunk, timeout, tokenizer, ![route isEqual:@"/v1/token/completions"]);
    } else {
        if (!tokenizer) { error_response(fd, 503, @"Tokenizer unavailable"); return; }
        if (![parsed isKindOfClass:NSDictionary.class]) { error_response(fd, 400, @"Expected JSON object"); return; }
        kv_tokenizer_bytes out = {0}, error = {0};
        int status;
        if ([route isEqual:@"/v1/render"] || [route isEqual:@"/apply-template"]) {
            status = kv_tokenizer_chat(tokenizer, body.bytes, body.length, false, false, NULL, &out, &error);
            if (!status) response(fd, 200, @{([route isEqual:@"/apply-template"] ? @"prompt" : @"text"): owned_text(out)});
        } else if ([route isEqual:@"/v1/tokenize"] || [route isEqual:@"/tokenize"]) {
            BOOL upstream = [route isEqual:@"/tokenize"];
            id text = parsed[upstream ? @"content" : @"text"], special = parsed[upstream ? @"add_special" : @"add_special_tokens"] ?: @NO;
            if (![text isKindOfClass:NSString.class] || !is_boolean(special)) { error_response(fd, 400, @"Invalid text or add_special_tokens"); return; }
            NSData *data = [text dataUsingEncoding:NSUTF8StringEncoding];
            kv_tokenizer_ids ids = {0};
            status = kv_tokenizer_encode(tokenizer, data.bytes, data.length, [special boolValue], &ids, &error);
            if (!status) {
                NSMutableArray *tokens = [NSMutableArray array];
                for (size_t i = 0; i < ids.len; ++i) [tokens addObject:@(ids.data[i])];
                kv_tokenizer_ids_free(ids);
                response(fd, 200, @{(upstream ? @"tokens" : @"token_ids"): tokens});
            }
        } else {
            NSMutableData *ids = [NSMutableData data];
            if (!token_array(parsed[@"token_ids"], native_api_model_vocabulary(model), ids)) { error_response(fd, 400, @"Invalid token_ids"); return; }
            NSMutableData *narrow = [NSMutableData data];
            const size_t *wide = ids.bytes;
            for (size_t i = 0; i < ids.length / sizeof(size_t); ++i) {
                uint32_t token = (uint32_t)wide[i];
                [narrow appendBytes:&token length:sizeof(token)];
            }
            status = kv_tokenizer_decode(tokenizer, narrow.bytes, narrow.length / sizeof(uint32_t), &out, &error);
            if (!status) response(fd, 200, @{@"text": owned_text(out)});
        }
        if (status) error_response(fd, 400, owned_text(error) ?: @"Tokenizer operation failed");
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSDictionary *options = nil;
        if (argc > 1 && !strncmp(argv[1], "--", 2)) {
            options = native_cli_options(argc, argv, @[@"checkpoint", @"model", @"port",
                @"context", @"prefill-width", @"kernel-config", @"runtime-config"]);
        } else if (argc == 6 || (argc == 8 && !strcmp(argv[6], "--kernel-config"))) {
            NSMutableDictionary *legacy = [@{@"checkpoint": @(argv[1]), @"model": @(argv[2]),
                @"port": @(argv[3]), @"context": @(argv[4]), @"prefill-width": @(argv[5])} mutableCopy];
            if (argc == 8) legacy[@"kernel-config"] = @(argv[7]);
            options = legacy;
        }
        if (![options[@"checkpoint"] length]) {
            fprintf(stderr, "usage: %s --checkpoint=PATH [--model=inkling-2-mini] [--port=8080] [--context=4096] [--prefill-width=1] [--kernel-config=PATH] [--runtime-config=PATH]\n", argv[0]); return 2;
        }
        NSString *checkpoint = options[@"checkpoint"];
        NSString *model_id = options[@"model"] ?: @"inkling-2-mini";
        NSInteger port, capacity, chunk;
        if (!native_cli_integer(options[@"port"] ?: @"8080", &port) ||
            !native_cli_integer(options[@"context"] ?: @"4096", &capacity) ||
            !native_cli_integer(options[@"prefill-width"] ?: @"1", &chunk)) {
            fprintf(stderr, "Invalid numeric command-line option\n"); return 2;
        }
        NSString *directory = [NSBundle.mainBundle.executablePath stringByDeletingLastPathComponent];
        if (!native_kernel_configure(directory, options[@"kernel-config"])) return 2;
        if (options[@"runtime-config"] &&
            !native_runtime_configure(directory,options[@"runtime-config"],nil,YES)) return 2;
        NSDictionary *env = NSProcessInfo.processInfo.environment;
        NSTimeInterval timeout = [env[@"NATIVE_HTTP_GENERATION_TIMEOUT"] doubleValue];
        if (!model_id.length || port < 0 || port > 65535 || capacity < 1 || capacity > 1048576 || chunk < 1 || chunk > capacity || !isfinite(timeout) || timeout < 0) return 2;
#ifdef NATIVE_HTTP_OWNED_TARGET
        NSString *shaders = env[@"NATIVE_HTTP_SHADER_DIRECTORY"] ?: [NSBundle.mainBundle.executablePath stringByDeletingLastPathComponent];
        if (!shaders.length || chunk > 8) return 2;
        native_api_model *model = native_owned_http_model_open(checkpoint.fileSystemRepresentation, getenv("NATIVE_HTTP_OVERRIDE"),
            shaders.fileSystemRepresentation, (size_t)capacity, (size_t)chunk);
#else
        native_api_model *model = native_api_model_open(checkpoint.fileSystemRepresentation, getenv("NATIVE_HTTP_OVERRIDE"));
#endif
        if (!model) { fprintf(stderr, "Model open failed\n"); return 1; }
        kv_tokenizer *tokenizer = NULL;
        NSString *tokenizer_path = env[@"NATIVE_HTTP_TOKENIZER"] ?: [checkpoint stringByAppendingPathComponent:@"tokenizer.json"];
        if (env[@"NATIVE_HTTP_TOKENIZER"] || [NSFileManager.defaultManager fileExistsAtPath:tokenizer_path]) {
            kv_tokenizer_bytes error = {0};
            if (kv_tokenizer_open(tokenizer_path.fileSystemRepresentation, &tokenizer, &error)) {
                fprintf(stderr, "Tokenizer open failed: %s\n", [owned_text(error) UTF8String]);
                native_api_model_close(model); return 1;
            }
        }
        int listener = socket(AF_INET, SOCK_STREAM, 0);
        int yes = 1;
        struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
        if (listener < 0 || setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes)) ||
            bind(listener, (struct sockaddr *)&address, sizeof(address)) || listen(listener, 16)) {
            perror("listen"); if (listener >= 0) close(listener); kv_tokenizer_free(tokenizer); native_api_model_close(model); return 1;
        }
        socklen_t address_size = sizeof(address);
        getsockname(listener, (struct sockaddr *)&address, &address_size);
        struct sigaction action = {.sa_handler = stop_server};
        sigemptyset(&action.sa_mask);
        sigaction(SIGINT, &action, NULL); sigaction(SIGTERM, &action, NULL);
        signal(SIGPIPE, SIG_IGN);
        fprintf(stderr, "Listening on 127.0.0.1:%u\n", ntohs(address.sin_port));
        while (!stopping) {
            int fd = accept(listener, NULL, NULL);
            if (fd < 0) { if (errno == EINTR) continue; perror("accept"); break; }
            struct timeval io_timeout = {.tv_sec = 10};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &io_timeout, sizeof(io_timeout));
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &io_timeout, sizeof(io_timeout));
            @autoreleasepool { handle(fd, model, model_id, (size_t)capacity, (size_t)chunk, timeout, env[@"NATIVE_HTTP_API_KEY"], tokenizer); }
            close(fd);
        }
        close(listener);
        kv_tokenizer_free(tokenizer);
        native_api_model_close(model);
    }
    return 0;
}
