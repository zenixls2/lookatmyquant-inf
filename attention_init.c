#include "attention_init.h"

#include <stdio.h>
#include <string.h>

void attention_steering_free(attention_steering *dst) {
    if (!dst) return;
    tensor_init_free(&dst->attn_in_q);
    tensor_init_free(&dst->mlp_in_q);
    tensor_init_free(&dst->q_scale);
    tensor_init_free(&dst->rel_scale);
    tensor_init_free(&dst->rel_proj);
    tensor_init_free(&dst->sink_w);
    *dst = (attention_steering){0};
}

static const tensor *find(const tensor_store *store, size_t layer, const char *suffix) {
    char key[160];
    int n = snprintf(key, sizeof(key), "model.layers.%zu.%s", layer, suffix);
    if (n < 0 || (size_t)n >= sizeof(key)) return NULL;
    return tensor_store_find(store, key);
}

static int convert(initialized_tensor *dst, const tensor *src,
                   size_t rank, const size_t *shape) {
    if (!src || src->rank != rank || src->fortran_order) return 0;
    for (size_t i = 0; i < rank; ++i)
        if (src->shape[i] != shape[i]) return 0;
    tensor_init_dtype dtype;
    if (!strcmp(src->dtype, "BF16")) dtype = TENSOR_INIT_BF16;
    else if (!strcmp(src->dtype, "F16")) dtype = TENSOR_INIT_F16;
    else if (!strcmp(src->dtype, "F32")) dtype = TENSOR_INIT_F32;
    else if (!strcmp(src->dtype, "I8")) dtype = TENSOR_INIT_I8;
    else if (!strcmp(src->dtype, "U8")) dtype = TENSOR_INIT_U8;
    else return 0;
    return tensor_init_f32_shaped(dst, src->data, src->bytes, dtype, 1,
                                  rank, shape) == 0;
}

int attention_steering_init(attention_steering *dst, const checkpoint_part *steering,
                            size_t layer_idx, size_t hidden, size_t heads,
                            size_t head_dim, size_t d_rel, size_t rel_extent) {
    if (!dst || !steering || !hidden || !heads || !head_dim || !d_rel || !rel_extent ||
        (steering->weights.count && !steering->weights.items)) return 0;
    const tensor_store *s = &steering->weights;
    attention_steering tmp = {.layer_idx = layer_idx};
    size_t v[] = {hidden}, aq[] = {3, hidden};
    size_t qs[] = {heads, head_dim}, rs[] = {heads, d_rel};
    size_t rp[] = {d_rel, rel_extent}, sw[] = {heads, hidden};
    const tensor *attn = find(s, layer_idx, "attention_input.query");
    if (attn) {
        if (!convert(&tmp.attn_in_q, attn, attn->rank == 1 ? 1 : 2,
                     attn->rank == 1 ? v : aq)) goto fail;
        tmp.has_attn_in_q = 1;
    }
    if (!convert(&tmp.mlp_in_q, find(s, layer_idx, "mlp_input.query"), 1, v) ||
        !convert(&tmp.q_scale, find(s, layer_idx, "self_attn.q_proj.norm.scale"), 2, qs) ||
        !convert(&tmp.rel_scale, find(s, layer_idx, "self_attn.relative_position_bias.norm.scale"), 2, rs) ||
        !convert(&tmp.rel_proj, find(s, layer_idx, "self_attn.relative_position_bias.proj"), 2, rp) ||
        !convert(&tmp.sink_w, find(s, layer_idx, "self_attn.sink_proj.weight"), 2, sw)) goto fail;
    attention_steering_free(dst);
    *dst = tmp;
    return 1;
fail:
    attention_steering_free(&tmp);
    return 0;
}
