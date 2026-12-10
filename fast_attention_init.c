#include "fast_attention_init.h"
#include <float.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "binary32 float required");

void fast_attention_free(fast_attention_state *s) {
    if (!s) return;
    free(s->rel_proj_t_f16.data);
    free(s->sink_w_f16.data);
    free(s->k_dyn_pr_f16.data);
    free(s->v_dyn_pr_f16.data);
    *s = (fast_attention_state){0};
}

/* Round binary32 to binary16; preserve sign and high NaN payload, quiet NaNs. */
static uint16_t to_half(const float *input) {
    uint32_t bits;
    memcpy(&bits, input, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    uint32_t exp = (bits >> 23) & 255u, mant = bits & 0x7fffffu;
    if (exp == 255)
        return (uint16_t)(sign | 0x7c00u | (mant ? ((mant >> 13) | 0x200u) : 0));
    if (exp > 142) return (uint16_t)(sign | 0x7c00u);
    if (exp < 102) return sign;
    if (exp <= 112) {
        unsigned shift = 126u - exp;
        uint32_t sig = mant | 0x800000u;
        uint32_t q = sig >> shift, rem = sig & ((1u << shift) - 1);
        uint32_t mid = 1u << (shift - 1);
        q += rem > mid || (rem == mid && (q & 1));
        return (uint16_t)(sign | q);
    }
    uint32_t q = ((exp - 112) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    q += rem > 0x1000u || (rem == 0x1000u && (q & 1));
    return (uint16_t)(sign | q);
}

static int valid(const initialized_tensor *t) {
    return t->rank == 2 && t->shape[0] && t->shape[1] && t->data &&
           t->shape[0] <= SIZE_MAX / t->shape[1] &&
           t->shape[0] * t->shape[1] == t->count &&
           t->count <= SIZE_MAX / sizeof(float) &&
           t->count <= SIZE_MAX / sizeof(uint16_t);
}

static int derive(fast_attention_tensor *dst, const initialized_tensor *src,
                  int transpose) {
    dst->data = malloc(src->count * sizeof(*dst->data));
    if (!dst->data) return 0;
    size_t rows = src->shape[0], cols = src->shape[1];
    dst->shape[0] = transpose ? cols : rows;
    dst->shape[1] = transpose ? rows : cols;
    dst->count = src->count;
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            dst->data[transpose ? j * rows + i : i * cols + j] =
                to_half(&src->data[i * cols + j]);
    return 1;
}

int fast_attention_init(fast_attention_state *dst, const attention_steering *attention,
                        const initialized_conv_layer *conv) {
    if (!dst || !attention || !conv || attention->layer_idx != conv->layer_index ||
        (conv->is_sliding != 0 && conv->is_sliding != 1) ||
        !valid(&attention->rel_proj) || !valid(&attention->sink_w)) return 0;
    if (!conv->is_sliding &&
        (!valid(&conv->k_dyn_proj) || !valid(&conv->v_dyn_proj) ||
         conv->k_dyn_proj.shape[0] != conv->v_dyn_proj.shape[0] ||
         conv->k_dyn_proj.shape[1] != conv->v_dyn_proj.shape[1] ||
         conv->k_dyn_proj.shape[1] != attention->sink_w.shape[1])) return 0;
    fast_attention_state tmp = {.layer_idx = attention->layer_idx,
                                .is_sliding = conv->is_sliding};
    if (!derive(&tmp.rel_proj_t_f16, &attention->rel_proj, 1) ||
        !derive(&tmp.sink_w_f16, &attention->sink_w, 0) ||
        (!conv->is_sliding &&
         (!derive(&tmp.k_dyn_pr_f16, &conv->k_dyn_proj, 0) ||
          !derive(&tmp.v_dyn_pr_f16, &conv->v_dyn_proj, 0)))) {
        fast_attention_free(&tmp);
        return 0;
    }
    fast_attention_free(dst);
    *dst = tmp;
    return 1;
}
