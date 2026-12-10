#ifndef KV_NATIVE_TOKENIZER_H
#define KV_NATIVE_TOKENIZER_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct kv_tokenizer kv_tokenizer;
typedef struct kv_tokenizer_parser kv_tokenizer_parser;
typedef struct { uint8_t *data; size_t len; } kv_tokenizer_bytes;
typedef struct { uint32_t *data; size_t len; } kv_tokenizer_ids;

/* Return 0 on success, -1 on failure. Optional error receives owned UTF-8
 * bytes on failure. All byte outputs include a trailing NUL outside len.
 * Release outputs using the matching free function, never libc free(). */
int kv_tokenizer_open(const char *tokenizer_json, kv_tokenizer **out, kv_tokenizer_bytes *error);
void kv_tokenizer_free(kv_tokenizer *tokenizer);
void kv_tokenizer_bytes_free(kv_tokenizer_bytes bytes);
void kv_tokenizer_ids_free(kv_tokenizer_ids ids);
int kv_tokenizer_encode(const kv_tokenizer *, const uint8_t *, size_t, bool add_special, kv_tokenizer_ids *, kv_tokenizer_bytes *error);
int kv_tokenizer_decode(const kv_tokenizer *, const uint32_t *, size_t, kv_tokenizer_bytes *, kv_tokenizer_bytes *error);
/* JSON object mapping the upstream grammar names to token IDs. */
int kv_tokenizer_special(const kv_tokenizer *, kv_tokenizer_bytes *, kv_tokenizer_bytes *error);
/* Input is OpenAI request JSON. prepare=false returns raw rendered text;
 * prepare=true returns JSON {ids, effort, tool_names}. NULL effort uses medium.
 * repeat_guard applies only to preparation. */
int kv_tokenizer_chat(const kv_tokenizer *, const uint8_t *, size_t, bool prepare, bool repeat_guard, const char *default_effort, kv_tokenizer_bytes *, kv_tokenizer_bytes *error);
/* Input is JSON array of allowed tool names. The tokenizer must outlive parser.
 * Feed/close return JSON {events, done, finish}. Events are upstream pairs.
 * Parser is request-local; caller serializes access to an individual parser. */
int kv_tokenizer_parser_open(const kv_tokenizer *, const uint8_t *, size_t, kv_tokenizer_parser **, kv_tokenizer_bytes *error);
void kv_tokenizer_parser_free(kv_tokenizer_parser *);
int kv_tokenizer_parser_feed(kv_tokenizer_parser *, uint32_t, kv_tokenizer_bytes *, kv_tokenizer_bytes *error);
int kv_tokenizer_parser_close(kv_tokenizer_parser *, kv_tokenizer_bytes *, kv_tokenizer_bytes *error);
/* Fast synchronous parser API. Payload is borrowed until callback returns;
 * reasoning/content are UTF-8 text, tool is an OpenAI tool-call JSON object.
 * Callback must not reenter or free the parser. Output flags are required. */
enum { KV_TOKENIZER_REASONING, KV_TOKENIZER_CONTENT, KV_TOKENIZER_TOOL };
typedef void (*kv_tokenizer_event_callback)(void *, uint32_t kind, const uint8_t *, size_t);
int kv_tokenizer_parser_feed_events(kv_tokenizer_parser *, uint32_t, kv_tokenizer_event_callback, void *, bool *done, bool *tool_calls);
int kv_tokenizer_parser_close_events(kv_tokenizer_parser *, kv_tokenizer_event_callback, void *, bool *done, bool *tool_calls);
#ifdef __cplusplus
}
#endif
#endif
