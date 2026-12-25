#include "linear_init.h"
#include "inkling_format.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const keys[DECODER_LINEAR_COUNT] = {
    "self_attn.q_proj.linear", "self_attn.k_proj.linear",
    "self_attn.v_proj.linear", "self_attn.o_proj.linear",
    "self_attn.o_proj.gate_proj", "self_attn.relative_position_bias.linear"
};

void decoder_linears_free(decoder_linears *dst) {
    if (!dst) return;
    for (size_t i = 0; i < DECODER_LINEAR_COUNT; ++i) {
        initialized_linear *p = &dst->items[i];
        free(p->codes.data);
        free(p->scales.data);
        free(p->lut.data);
        tensor_init_free(&p->signs_in);
        tensor_init_free(&p->signs_out);
        tensor_init_free(&p->levels);
    }
    *dst = (decoder_linears){0};
}

static int number(json_object *obj, const char *key, size_t *out) {
    json_object *v;
    if (!json_object_object_get_ex(obj, key, &v) ||
        !json_object_is_type(v, json_type_int) ||
        json_object_get_int64(v) < 0 || json_object_get_uint64(v) > SIZE_MAX)
        return 0;
    *out = (size_t)json_object_get_uint64(v);
    return 1;
}

static const char *string(json_object *obj, const char *key) {
    json_object *v;
    if (!json_object_object_get_ex(obj, key, &v) ||
        !json_object_is_type(v, json_type_string)) return NULL;
    const char *s = json_object_get_string(v);
    return (size_t)json_object_get_string_len(v) == strlen(s) ? s : NULL;
}

static int desc(const tensor *t, const char *type, size_t width,
                size_t rank, size_t a, size_t b) {
    if (!t || t->fortran_order || t->rank != rank || t->shape[0] != a ||
        (rank == 2 && t->shape[1] != b) ||
        (rank == 2 && a && b > SIZE_MAX / a)) return 0;
    size_t count = rank == 2 ? a * b : a;
    if (count > SIZE_MAX / width || t->bytes != count * width ||
        (t->bytes && !t->data) || !memchr(t->dtype, 0, sizeof(t->dtype)) ||
        strlen(t->dtype) != 3 ||
        strcmp(t->dtype + 1, type)) return 0;
    return t->dtype[0] == '<' || t->dtype[0] == '>' || t->dtype[0] == '=' ||
           (width == 1 && t->dtype[0] == '|');
}

static int raw_copy(linear_raw_tensor *dst, const tensor *src) {
    dst->data = malloc(src->bytes);
    if (!dst->data) return 0;
    memcpy(dst->data, src->data, src->bytes);
    memcpy(dst->dtype, src->dtype, sizeof(dst->dtype));
    dst->rank = src->rank;
    memcpy(dst->shape, src->shape, sizeof(dst->shape));
    dst->bytes = src->bytes;
    return 1;
}

static int convert(initialized_tensor *dst, const tensor *src, size_t count,
                   int allow_byte) {
    tensor_init_dtype dtype;
    if (desc(src, "f2", 2, 1, count, 0)) dtype = TENSOR_INIT_F16;
    else if (desc(src, "f4", 4, 1, count, 0)) dtype = TENSOR_INIT_F32;
    else if (allow_byte && desc(src, "i1", 1, 1, count, 0)) dtype = TENSOR_INIT_I8;
    else if (allow_byte && desc(src, "u1", 1, 1, count, 0)) dtype = TENSOR_INIT_U8;
    else return 0;
    const uint16_t one = 1;
    int little = src->dtype[0] == '<' ||
        (src->dtype[0] == '=' && *(const unsigned char *)&one);
    return tensor_init_f32_shaped(dst, src->data, src->bytes, dtype, little,
                                  1, src->shape) == 0;
}

static const tensor *find_array(const checkpoint_part *part, const char *safe,
                                const char *suffix) {
    char name[256];
    int len = snprintf(name, sizeof(name), "lin_%s_%s", safe, suffix);
    return len < 0 || (size_t)len >= sizeof(name) ? NULL :
        tensor_store_find(&part->weights, name);
}

int decoder_linears_init(decoder_linears *dst, const checkpoint_part *layer,
                         const checkpoint_part *luts) {
    decoder_linears tmp = {0};
    json_object *linears;
    if (!dst || !layer || !luts ||
        !json_object_is_type(layer->metadata, json_type_object) ||
        !json_object_object_get_ex(layer->metadata, "linears", &linears) ||
        !json_object_is_type(linears, json_type_object)) return 0;
    for (size_t i = 0; i < DECODER_LINEAR_COUNT; ++i) {
        initialized_linear *p = &tmp.items[i];
        json_object *meta, *rot, *rate;
        if (!json_object_object_get_ex(linears, keys[i], &meta) ||
            !json_object_is_type(meta, json_type_object)) goto fail;
        const char *fmt = string(meta, "fmt"), *safe = string(meta, "safe");
        if (!fmt || !safe || !*safe ||
            !number(meta, "m", &p->m) || !p->m ||
            !number(meta, "n", &p->n) || !p->n ||
            !json_object_object_get_ex(meta,"k",&rate) ||
            !(json_object_is_type(rate,json_type_int) ||
              json_object_is_type(rate,json_type_double))) goto fail;
        int fid=inkling_format_id(fmt);
        const inkling_format *layout=inkling_format_get(fid);
        if (!layout || !inkling_rate_matches(fid,json_object_get_double(rate))) goto fail;
        p->k=layout->bits;
        int ht2 = !strcmp(fmt, "ht2"), ht3 = !strcmp(fmt, "ht3");
        int ht = ht2 || ht3, rtr = layout->rtr_slot>=0 &&
            (layout->period==1 ? p->k>=2 && p->k<=4 :
             layout->period==2 && (p->k==5 || p->k==7));
        int lm = inkling_is_lm(fid);
        if ((!ht && !rtr && !lm) ||
            (!lm && (!number(meta, "g", &p->g) ||
                     !number(meta, "K", &p->K) ||
                     !number(meta, "hash_mult", &p->hash_mult))) ||
            (ht && (p->k != (size_t)(ht2 ? 2 : 3) ||
                    p->g != (size_t)(ht2 ? 4 : 2) ||
                    p->K != (size_t)(ht2 ? 512 : 1024) ||
                    p->hash_mult != UINT32_C(2654435761))) ||
            (rtr && (p->g != 1 || p->K != 4096 ||
                     p->hash_mult != 0)) ||
            p->n % layout->period || p->n / layout->period > SIZE_MAX / p->k) goto fail;
        size_t bits = p->n / layout->period * p->k;
        if (bits % (lm && fid!=INKLING_LM5 ? 8 : 32)) goto fail;
        memcpy(p->format, fmt, strlen(fmt) + 1);
        if (json_object_object_get_ex(meta, "out_rot", &rot)) {
            if (!json_object_is_type(rot, json_type_boolean)) goto fail;
            p->out_rot = json_object_get_boolean(rot);
        }
        const tensor *codes = find_array(layer, safe, "codes");
        const tensor *scales = find_array(layer, safe, "scales");
        if (lm) {
            if (p->m > SIZE_MAX / (bits / 8) ||
                !(fid==INKLING_LM5 ?
                    (desc(codes,"u4",4,2,p->m,bits/32) ||
                     desc(codes,"i4",4,2,p->m,bits/32)) :
                    (desc(codes,"u1",1,2,p->m,bits/8) ||
                     desc(codes,"u1",1,1,p->m*(bits/8),0))) ||
                !convert(&p->levels, find_array(layer, safe, "levels"),
                         (size_t)1 << p->k, 0)) goto fail;
        } else {
            const tensor *lut = tensor_store_find(&luts->weights, fmt);
            if (!desc(codes, "u4", 4, 2, p->m, bits / 32) ||
                !(ht ? desc(lut, "f2", 2, 2, p->K, p->g) :
                        desc(lut, "f2", 2, 1, 4096, 0)) ||
                !raw_copy(&p->lut, lut)) goto fail;
        }
        if (!desc(scales, "f2", 2, 1, p->m, 0) ||
            !raw_copy(&p->codes, codes) || !raw_copy(&p->scales, scales) ||
            !convert(&p->signs_in, find_array(layer, safe, "signs_in"), p->n, 1) ||
            (p->out_rot && !convert(&p->signs_out,
                                   find_array(layer, safe, "signs_out"), p->m, 1)))
            goto fail;
    }
    decoder_linears_free(dst);
    *dst = tmp;
    return 1;
fail:
    decoder_linears_free(&tmp);
    return 0;
}
