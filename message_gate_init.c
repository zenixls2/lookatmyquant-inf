#include "message_gate_init.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void weights_free(message_gate_weights *w) {
    free(w->down_proj.data);
    free(w->forget_proj.data);
    free(w->message_proj.data);
}

void message_gate_free(message_gate_state *dst) {
    if (!dst) return;
    weights_free(&dst->q);
    weights_free(&dst->k);
    weights_free(&dst->v);
    weights_free(&dst->mlp);
    *dst = (message_gate_state){0};
}

static uint16_t from_f32(uint32_t bits) {
    if ((bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000) &&
        (bits & UINT32_C(0x007fffff))) return UINT16_C(0x7fc0);
    return (uint16_t)((bits + UINT32_C(0x7fff) + ((bits >> 16) & 1u)) >> 16);
}

static uint32_t half_to_f32_bits(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 31u, frac = h & 1023u;
    if (exp == 31) return sign | 0x7f800000u | (frac << 13);
    if (exp) return sign | ((exp + 112u) << 23) | (frac << 13);
    if (!frac) return sign;
    exp = 113;
    while (!(frac & 1024u)) { frac <<= 1; --exp; }
    return sign | (exp << 23) | ((frac & 1023u) << 13);
}

static int read_weight(message_gate_tensor *dst, const tensor_store *store,
                       size_t layer, const char *gate, const char *proj,
                       size_t rows, size_t cols) {
    char name[160];
    int n = snprintf(name, sizeof(name), "model.layers.%zu.%s_message_gate.%s.weight",
                     layer, gate, proj);
    if (n < 0 || (size_t)n >= sizeof(name)) return 0;
    const tensor *src = tensor_store_find(store, name);
    if (!src || src->rank != 2 || src->shape[0] != rows ||
        src->shape[1] != cols || src->fortran_order || !src->data) return 0;
    size_t width;
    if (!strcmp(src->dtype, "BF16") || !strcmp(src->dtype, "F16")) width = 2;
    else if (!strcmp(src->dtype, "F32")) width = 4;
    else if (!strcmp(src->dtype, "I8") || !strcmp(src->dtype, "U8")) width = 1;
    else return 0;
    if (rows > SIZE_MAX / cols) return 0;
    size_t count = rows * cols;
    if (count > SIZE_MAX / width || count > SIZE_MAX / sizeof(uint16_t) ||
        src->bytes != count * width) return 0;
    uint16_t *data = malloc(count * sizeof(*data));
    if (!data) return 0;
    for (size_t i = 0; i < count; ++i) {
        const unsigned char *p = src->data + i * width;
        uint32_t bits;
        if (!strcmp(src->dtype, "BF16")) {
            data[i] = (uint16_t)((uint32_t)p[0] | (uint32_t)p[1] << 8);
            continue;
        } else if (width == 4) {
            bits = (uint32_t)p[0] | (uint32_t)p[1] << 8;
            bits |= (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
        } else {
            if (width == 2) {
                uint16_t half = (uint16_t)((uint32_t)p[0] | (uint32_t)p[1] << 8);
                bits = half_to_f32_bits(half);
            } else {
                int v = !strcmp(src->dtype, "I8") && p[0] >= 128 ? (int)p[0] - 256 : p[0];
                float value = (float)v;
                memcpy(&bits, &value, sizeof(bits));
            }
        }
        data[i] = from_f32(bits);
    }
    *dst = (message_gate_tensor){.data = data, .shape = {rows, cols}, .count = count};
    return 1;
}

static int read_gate(message_gate_weights *dst, const tensor_store *store, size_t layer,
                     const char *gate, size_t hidden, size_t rank) {
    return read_weight(&dst->down_proj, store, layer, gate, "down_proj", rank, 2 * hidden) &&
           read_weight(&dst->forget_proj, store, layer, gate, "forget_gate_proj", hidden, rank) &&
           read_weight(&dst->message_proj, store, layer, gate, "message_gate_proj", hidden, rank);
}

int message_gate_init(message_gate_state *dst, const checkpoint_part *steering,
                      size_t layer_idx, int is_loop, size_t hidden, size_t rank) {
    if (!dst || !steering || !hidden || !rank || hidden > SIZE_MAX / 2 ||
        (is_loop != 0 && is_loop != 1) ||
        (steering->weights.count && !steering->weights.items)) return 0;
    message_gate_state tmp = {.layer_idx = layer_idx, .is_loop = is_loop};
    const tensor_store *s = &steering->weights;
    if (is_loop &&
        (!read_gate(&tmp.q, s, layer_idx, "q", hidden, rank) ||
         !read_gate(&tmp.k, s, layer_idx, "k", hidden, rank) ||
         !read_gate(&tmp.v, s, layer_idx, "v", hidden, rank) ||
         !read_gate(&tmp.mlp, s, layer_idx, "mlp", hidden, rank))) {
        message_gate_free(&tmp);
        return 0;
    }
    message_gate_free(dst);
    *dst = tmp;
    return 1;
}
