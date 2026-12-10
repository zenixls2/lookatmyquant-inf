#include "checkpoint_json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

json_object *checkpoint_json_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = NULL;
    json_object *root = NULL;
    json_tokener *tok = NULL;
    if (fseek(f, 0, SEEK_END)) goto done;
    long size = ftell(f);
    if (size < 2 || size > 16*1024*1024 || fseek(f, 0, SEEK_SET)) goto done;
    buf = malloc((size_t)size+1);
    if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size ||
        memchr(buf, 0, (size_t)size)) goto done;
    buf[size] = 0;
    tok = json_tokener_new();
    if (!tok) goto done;
    json_tokener_set_flags(tok, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    root = json_tokener_parse_ex(tok, buf, (int)size+1);
    if (json_tokener_get_error(tok) != json_tokener_success ||
        (!json_object_is_type(root, json_type_object) &&
         !json_object_is_type(root, json_type_array))) {
        if (root) json_object_put(root);
        root = NULL;
    }
done:
    if (tok) json_tokener_free(tok);
    free(buf);
    fclose(f);
    return root;
}
