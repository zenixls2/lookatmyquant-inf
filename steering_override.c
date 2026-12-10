#include "steering_override.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Normalize the dtypes used by steering initializers without changing values.
 * Other NPY dtypes remain intact and are rejected if a consumer needs them. */
static int normalize_npz(tensor *t) {
    if (strlen(t->dtype) < 3 || !strchr("<>=|", t->dtype[0])) return 0;
    char order = t->dtype[0], kind = t->dtype[1];
    size_t width = 0;
    for (const char *p = t->dtype + 2; *p; ++p) {
        if (*p < '0' || *p > '9' || width > (SIZE_MAX - (size_t)(*p - '0')) / 10)
            return 0;
        width = width * 10 + (size_t)(*p - '0');
    }
    if (!width) return 0;
    if (order == '|' && width != 1) return 0;
    const char *canonical = NULL;
    if (kind == 'f' && width == 2) canonical = "F16";
    else if (kind == 'f' && width == 4) canonical = "F32";
    else if (kind == 'i' && width == 1) canonical = "I8";
    else if (kind == 'u' && width == 1) canonical = "U8";
    if (!canonical) return 1;
    size_t count = 1;
    for (size_t i = 0; i < t->rank; ++i) {
        if (t->shape[i] && count > SIZE_MAX / t->shape[i]) return 0;
        count *= t->shape[i];
    }
    if (count > SIZE_MAX / width || t->bytes != count * width ||
        (count && !t->data)) return 0;
    unsigned char *data = malloc(t->bytes ? t->bytes : 1);
    if (!data) return 0;
    const uint16_t one = 1;
    int little = order == '<' || order == '|' ||
                 (order == '=' && *(const unsigned char *)&one);
    for (size_t i = 0; i < count; ++i) {
        size_t source = i;
        if (t->fortran_order) {
            size_t rest = i, stride = 1;
            source = 0;
            /* Coordinate extraction runs from the last axis; the Fortran
             * stride for an axis is the product of all preceding axes. */
            for (size_t axis = t->rank; axis-- > 0;) {
                size_t coord = rest % t->shape[axis];
                rest /= t->shape[axis];
                stride = 1;
                for (size_t j = 0; j < axis; ++j) stride *= t->shape[j];
                source += coord * stride;
            }
        }
        for (size_t j = 0; j < width; ++j)
            data[i * width + j] = t->data[source * width + (little ? j : width - 1 - j)];
    }
    free(t->data);
    t->data = data;
    t->fortran_order = 0;
    strcpy(t->dtype, canonical);
    return 1;
}

static int valid(const tensor_store *s) {
    if (!s || s->count > SIZE_MAX / sizeof(tensor) ||
        (s->count && !s->items)) return 0;
    for (size_t i = 0; i < s->count; ++i) {
        const tensor *t = &s->items[i];
        if (!t->name || t->rank > TENSOR_MAX_RANK ||
            !memchr(t->dtype, '\0', sizeof(t->dtype)) ||
            (t->bytes && !t->data)) return 0;
        for (size_t j = 0; j < i; ++j)
            if (!strcmp(t->name, s->items[j].name)) return 0;
    }
    return 1;
}

static int copy_tensor(tensor *dst, const tensor *src) {
    size_t n = strlen(src->name);
    if (n == SIZE_MAX) return 0;
    char *name = malloc(n + 1);
    unsigned char *data = malloc(src->bytes ? src->bytes : 1);
    if (!name || !data) {
        free(name);
        free(data);
        return 0;
    }
    memcpy(name, src->name, n + 1);
    if (src->bytes) memcpy(data, src->data, src->bytes);
    *dst = *src;
    dst->name = name;
    dst->data = data;
    return 1;
}

int steering_override_load(tensor_store *dst, const tensor_store *base,
                           const char *path) {
    if (!dst || !valid(base)) return 0;
    tensor_store ov = {0}, result = {0};
    if (path) {
        size_t n = strlen(path);
        if (n >= 12 && !strcmp(path + n - 12, ".safetensors")) {
            if (!tensor_store_safetensors(&ov, path)) return 0;
        } else if (n >= 4 && !strcmp(path + n - 4, ".npz")) {
            if (!tensor_store_npz(&ov, path)) return 0;
            for (size_t i = 0; i < ov.count; ++i)
                if (!normalize_npz(&ov.items[i])) goto fail;
        } else return 0;
    }
    if (!valid(&ov) || base->count > SIZE_MAX - ov.count ||
        base->count + ov.count > SIZE_MAX / sizeof(tensor)) goto fail;
    size_t capacity = base->count + ov.count;
    if (capacity) {
        result.items = calloc(capacity, sizeof(tensor));
        if (!result.items) goto fail;
    }
    for (size_t i = 0; i < base->count; ++i) {
        const tensor *replacement = tensor_store_find(&ov, base->items[i].name);
        if (!copy_tensor(&result.items[result.count], replacement ? replacement : &base->items[i]))
            goto fail;
        ++result.count;
    }
    for (size_t i = 0; i < ov.count; ++i) {
        if (tensor_store_find(base, ov.items[i].name)) continue;
        if (!copy_tensor(&result.items[result.count], &ov.items[i])) goto fail;
        ++result.count;
    }
    tensor_store_free(&ov);
    tensor_store_free(dst);
    *dst = result;
    return 1;
fail:
    tensor_store_free(&ov);
    tensor_store_free(&result);
    return 0;
}
