#include "head_init.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void head_free(initialized_head *h) {
    if (!h) return;
    for (size_t i = 0; i < h->count; ++i) {
        head_bucket *b = &h->buckets[i];
        free(b->codes.data);
        free(b->scales.data);
        free(b->lut.data);
        tensor_init_free(&b->signs);
        tensor_init_free(&b->levels);
    }
    free(h->buckets);
    free(h->order);
    free(h->inverse);
    *h = (initialized_head){0};
}

static int number(json_object *o, const char *key, size_t *out) {
    json_object *v;
    if (!json_object_object_get_ex(o, key, &v) ||
        !json_object_is_type(v, json_type_int) ||
        json_object_get_int64(v) < 0 || json_object_get_uint64(v) > SIZE_MAX)
        return 0;
    *out = (size_t)json_object_get_uint64(v);
    return 1;
}

static int descriptor(const tensor *t, const char *type, size_t width,
                      size_t rank, size_t a, size_t b) {
    if (!t || t->fortran_order || t->rank != rank ||
        t->shape[0] != a || (rank == 2 && t->shape[1] != b) ||
        (a && rank == 2 && b > SIZE_MAX / a)) return 0;
    size_t n = rank == 2 ? a * b : a;
    if (n > SIZE_MAX / width || t->bytes != n * width ||
        (t->bytes && !t->data)) return 0;
    if (strlen(t->dtype) != 3 || strcmp(t->dtype + 1, type)) return 0;
    return width == 1 ? (t->dtype[0] == '|' || t->dtype[0] == '<' ||
                         t->dtype[0] == '>' || t->dtype[0] == '=') :
                        (t->dtype[0] == '<' || t->dtype[0] == '>' ||
                         t->dtype[0] == '=');
}

static int little(const tensor *t) {
    if (t->dtype[0] == '<') return 1;
    if (t->dtype[0] == '>') return 0;
    const uint16_t n = 1;
    return *(const unsigned char *)&n;
}

static int raw_copy(head_raw_tensor *dst, const tensor *t) {
    dst->data = malloc(t->bytes);
    if (!dst->data) return 0;
    memcpy(dst->data, t->data, t->bytes);
    memcpy(dst->dtype, t->dtype, sizeof(dst->dtype));
    dst->rank = t->rank;
    memcpy(dst->shape, t->shape, sizeof(dst->shape));
    dst->bytes = t->bytes;
    return 1;
}

static const tensor *bucket(const checkpoint_part *p, size_t id, const char *suffix) {
    char name[96];
    int n = snprintf(name, sizeof(name), "b%zu_%s", id, suffix);
    return n < 0 || (size_t)n >= sizeof(name) ? NULL :
           tensor_store_find(&p->weights, name);
}

static int convert(initialized_tensor *dst, const tensor *t, size_t n) {
    tensor_init_dtype dtype;
    if (descriptor(t, "f2", 2, 1, n, 0)) dtype = TENSOR_INIT_F16;
    else if (descriptor(t, "f4", 4, 1, n, 0)) dtype = TENSOR_INIT_F32;
    else if (descriptor(t, "i1", 1, 1, n, 0)) dtype = TENSOR_INIT_I8;
    else if (descriptor(t, "u1", 1, 1, n, 0)) dtype = TENSOR_INIT_U8;
    else return 0;
    return tensor_init_f32_shaped(dst, t->data, t->bytes, dtype, little(t),
                                  1, t->shape) == 0;
}

int head_init(initialized_head *dst, const checkpoint_part *head,
              const checkpoint_part *luts, double cap, size_t hidden) {
    initialized_head h = {0};
    if (!dst || !head || !luts || !hidden ||
        !json_object_is_type(head->metadata, json_type_array)) return 0;
    h.count = json_object_array_length(head->metadata);
    h.hidden_size = hidden;
    h.cap = cap;
    if (!h.count || h.count > SIZE_MAX / sizeof(*h.buckets)) return 0;
    h.buckets = calloc(h.count, sizeof(*h.buckets));
    if (!h.buckets) return 0;
    for (size_t i = 0; i < h.count; ++i) {
        head_bucket *b = &h.buckets[i];
        json_object *meta = json_object_array_get_idx(head->metadata, i), *opt;
        if (!json_object_is_type(meta, json_type_object) ||
            !number(meta, "kb", &b->id) || !number(meta, "rows", &b->rows) ||
            !b->rows ||
            !json_object_object_get_ex(meta, "opt", &opt) ||
            !json_object_is_type(opt, json_type_string)) goto fail;
        for (size_t j = 0; j < i; ++j)
            if (h.buckets[j].id == b->id) goto fail;
        const char *fmt = json_object_get_string(opt);
        if ((size_t)json_object_get_string_len(opt) != strlen(fmt)) goto fail;
        int fid = head_format_id(fmt);
        const inkling_format *f = inkling_format_get(fid);
        json_object *rate = json_object_object_get(meta, "k");
        if (!f || (!json_object_is_type(rate,json_type_int) &&
                   !json_object_is_type(rate,json_type_double)) ||
            !inkling_rate_matches(fid,json_object_get_double(rate)) ||
            b->rows > SIZE_MAX - h.vocabulary || hidden % f->period ||
            hidden / f->period > SIZE_MAX / f->bits)
            goto fail;
        b->k = json_object_get_double(rate);
        memcpy(b->format, fmt, strlen(fmt) + 1);
        b->offset = h.vocabulary;
        h.vocabulary += b->rows;
        size_t bits = hidden / f->period * f->bits;
        const tensor *codes = bucket(head, b->id, "codes");
        const tensor *scales = bucket(head, b->id, "scales");
        if (inkling_is_lm(fid)) {
            if (bits % 8 || b->rows > SIZE_MAX / (bits / 8) ||
                (!descriptor(codes, "u1", 1, 1, b->rows * (bits / 8), 0) &&
                 !descriptor(codes, "u1", 1, 2, b->rows, bits / 8)) ||
                 !convert(&b->levels, bucket(head, b->id, "levels"),
                          (size_t)1 << f->bits))
                goto fail;
        } else {
            if (bits % 32 || !number(meta, "g", &b->g) || b->g != 1 ||
                !number(meta, "K", &b->K) || b->K != 4096 ||
                !number(meta, "hash_mult", &b->hash_mult) || b->hash_mult != 0 ||
                !descriptor(codes, "u4", 4, 2, b->rows, bits / 32)) goto fail;
            const tensor *lut = tensor_store_find(&luts->weights, fmt);
            if (!descriptor(lut, "f2", 2, 1, 4096, 0) || !raw_copy(&b->lut, lut))
                goto fail;
        }
        if ((!descriptor(scales, "f2", 2, 1, b->rows, 0) &&
             !descriptor(scales, "f4", 4, 1, b->rows, 0)) ||
            !raw_copy(&b->codes, codes) || !raw_copy(&b->scales, scales) ||
            !convert(&b->signs, bucket(head, b->id, "signs_in"), hidden)) goto fail;
    }
    if (h.vocabulary > INT32_MAX || h.vocabulary > SIZE_MAX / sizeof(int32_t))
        goto fail;
    const tensor *order = tensor_store_find(&head->weights, "order");
    if (!descriptor(order, "i4", 4, 1, h.vocabulary, 0)) goto fail;
    h.order = malloc(h.vocabulary * sizeof(*h.order));
    h.inverse = malloc(h.vocabulary * sizeof(*h.inverse));
    if (!h.order || !h.inverse) goto fail;
    for (size_t i = 0; i < h.vocabulary; ++i) h.inverse[i] = -1;
    for (size_t i = 0; i < h.vocabulary; ++i) {
        const unsigned char *p = order->data + i * 4;
        uint32_t v = little(order) ?
            (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24 :
            (uint32_t)p[3] | (uint32_t)p[2]<<8 | (uint32_t)p[1]<<16 | (uint32_t)p[0]<<24;
        if (v >= h.vocabulary || h.inverse[v] != -1) goto fail;
        h.order[i] = (int32_t)v;
        h.inverse[v] = (int32_t)i;
    }
    head_free(dst);
    *dst = h;
    return 1;
fail:
    head_free(&h);
    return 0;
}
