/* Single-request loopback benchmark for raw token IDs. No prompt cache. */
#include "guarded_worker.h"
#include <arpa/inet.h>
#include <json-c/json.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <time.h>

#define Q4_OUTPUT_COUNT 128

static int post(int fd, uint32_t *prompt) {
    char buf[8192] = {0}, *body = NULL;
    size_t n = 0;
    while (!body && n < sizeof(buf)-1) {
        ssize_t r = recv(fd, buf+n, sizeof(buf)-1-n, 0);
        if (r <= 0) return 0;
        n += r;
        body = strstr(buf, "\r\n\r\n");
    }
    if (!body || strncmp(buf, "POST /completion HTTP/1.1\r\n",
                         strlen("POST /completion HTTP/1.1\r\n"))) return 0;
    *body = 0;
    body += 4;
    const char *length = strcasestr(buf, "\r\nContent-Length: ");
    if (!length) return 0;
    char *end;
    long size = strtol(length + strlen("\r\nContent-Length: "), &end, 10);
    if ((*end && *end!='\r') || size<=0 || size>4096 || body-buf+size>=(long)sizeof buf)
        return 0;
    size_t need = body-buf+size;
    while (n < need) {
        ssize_t r = recv(fd, buf+n, need-n, 0);
        if (r<=0) return 0;
        n += r;
    }
    if (n != need || strlen(body)!=(size_t)size) return 0;
    struct json_object *request = json_tokener_parse(body);
    if (!request) return 0;
    struct json_object *ids = json_object_object_get(request, "prompt");
    int valid = json_object_is_type(ids,json_type_array) && json_object_array_length(ids)==Prompt;
    for (int i=0; valid && i<Prompt; ++i) {
        struct json_object *v = json_object_array_get_idx(ids,i);
        int64_t token = json_object_get_int64(v);
        valid = json_object_is_type(v,json_type_int) && token>=0 && token<Vocab;
        prompt[i] = (uint32_t)token;
    }
    if (valid) {
        json_object_object_del(request, "prompt");
        struct json_object *expected = json_tokener_parse(
            "{\"temperature\":0,\"seed\":0,\"ignore_eos\":false,"
            "\"cache_prompt\":false,\"stream\":true,\"return_tokens\":true,"
            "\"repeat_penalty\":1.0,\"presence_penalty\":0.0,\"frequency_penalty\":0.0}");
        valid = expected && !json_object_object_add(expected, "n_predict",
                    json_object_new_int(Q4_OUTPUT_COUNT)) && json_object_equal(request, expected);
        json_object_put(expected);
    }
    json_object_put(request);
    return valid;
}

static uint64_t started, first;
static unsigned sent;
static int connection=-1;

int begin_request(const char *path,uint32_t *ids) {
    signal(SIGPIPE,SIG_IGN);
    int server=socket(AF_INET,SOCK_STREAM,0);
    struct sockaddr_in addr={.sin_family=AF_INET,.sin_addr.s_addr=htonl(INADDR_LOOPBACK)};
    socklen_t len=sizeof addr;
    if (server<0 || bind(server,(struct sockaddr *)&addr,len) || listen(server,1) ||
        getsockname(server,(struct sockaddr *)&addr,&len)) return 0;
    FILE *port=fopen(path,"wx");
    if (!port || fprintf(port,"%u\n",ntohs(addr.sin_port))<0 || fclose(port)) return 0;
    alarm(120);
    connection=accept(server,NULL,NULL);
    close(server);
    int one=1;
    if (connection<0 || setsockopt(connection,IPPROTO_TCP,TCP_NODELAY,&one,sizeof one) ||
        !post(connection,ids)) return 0;
    if (dprintf(connection,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                           "Connection: close\r\n\r\n")<0) return 0;
    started=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    return 1;
}

int send_verified(uint32_t id) {
    if (id>=Vocab || id==248044 || id==248046 || sent>=128) return 0;
    if (!sent) first=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    if (dprintf(connection,"data: {\"tokens\":[%u],\"stop\":false}\n\n",id)<0) return 0;
    if (++sent<128) return 1;
    uint64_t last=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    return dprintf(connection,"data: {\"stop\":true,\"timings\":{\"prompt_n\":64,\"cache_n\":0,"
        "\"prompt_ms\":%.6f,\"predicted_n\":128,\"feedback_n\":127,"
        "\"feedback_ms\":%.6f}}\n\n",(first-started)/1e6,(last-first)/1e6)>0 && !close(connection);
}
