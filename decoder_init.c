#include "decoder_init.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == sizeof(uint32_t), "requires 32-bit float");

void decoder_norms_free(decoder_norms *dst) {
    if (!dst) return;
    tensor_init_free(&dst->in_ln);
    tensor_init_free(&dst->q_in_ln);
    tensor_init_free(&dst->k_in_ln);
    tensor_init_free(&dst->v_in_ln);
    tensor_init_free(&dst->qkv_in_ln);
    tensor_init_free(&dst->post_attn_ln);
    *dst = (decoder_norms){0};
}

static int read_norm(initialized_tensor *out, const checkpoint_part *part,
                     size_t layer, size_t hidden, const char *suffix) {
    char name[128];
    int n = snprintf(name, sizeof(name), "model.layers.%zu.%s", layer, suffix);
    if (n < 0 || (size_t)n >= sizeof(name)) return 0;
    const tensor *t = tensor_store_find(&part->weights, name);
    if (!t || t->rank != 1 || t->shape[0] != hidden || t->fortran_order ||
        !t->data) return 0;
    tensor_init_dtype dtype;
    if (!strcmp(t->dtype, "BF16")) dtype = TENSOR_INIT_BF16;
    else if (!strcmp(t->dtype, "F16")) dtype = TENSOR_INIT_F16;
    else if (!strcmp(t->dtype, "F32")) dtype = TENSOR_INIT_F32;
    else if (!strcmp(t->dtype, "I8")) dtype = TENSOR_INIT_I8;
    else if (!strcmp(t->dtype, "U8")) dtype = TENSOR_INIT_U8;
    else return 0;
    return tensor_init_f32_shaped(out, t->data, t->bytes, dtype, 1,
                                  t->rank, t->shape) == 0;
}

int decoder_norms_init(decoder_norms *dst, const checkpoint_part *steering,
                       size_t layer_idx, size_t hidden_size,
                       int is_sliding, int fast) {
    if (!dst || !steering || !hidden_size || (is_sliding != 0 && is_sliding != 1) ||
        (fast != 0 && fast != 1) ||
        (steering->weights.count && !steering->weights.items)) return 0;
    decoder_norms candidate = {.layer_idx = layer_idx, .is_sliding = is_sliding,
                               .fast = fast};
    if (is_sliding) {
        if (!read_norm(&candidate.in_ln, steering, layer_idx, hidden_size,
                       "input_layernorm.weight")) goto fail;
    } else {
        if (!read_norm(&candidate.q_in_ln, steering, layer_idx, hidden_size,
                       "q_input_layernorm.weight") ||
            !read_norm(&candidate.k_in_ln, steering, layer_idx, hidden_size,
                       "k_input_layernorm.weight") ||
            !read_norm(&candidate.v_in_ln, steering, layer_idx, hidden_size,
                       "v_input_layernorm.weight")) goto fail;
        if (fast) {
            if (hidden_size > SIZE_MAX / 3 / sizeof(float)) goto fail;
            initialized_tensor *s = &candidate.qkv_in_ln;
            s->data = malloc(3 * hidden_size * sizeof(float));
            if (!s->data) goto fail;
            s->count = 3 * hidden_size;
            s->rank = 2;
            s->shape[0] = 3;
            s->shape[1] = hidden_size;
            memcpy(s->data, candidate.q_in_ln.data, hidden_size * sizeof(float));
            memcpy(s->data + hidden_size, candidate.k_in_ln.data, hidden_size * sizeof(float));
            memcpy(s->data + 2 * hidden_size, candidate.v_in_ln.data, hidden_size * sizeof(float));
        }
    }
    if (!read_norm(&candidate.post_attn_ln, steering, layer_idx, hidden_size,
                   "post_attention_layernorm.weight")) goto fail;
    decoder_norms_free(dst);
    *dst = candidate;
    return 1;
fail:
    decoder_norms_free(&candidate);
    return 0;
}
