#include "conv_init.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void conv_layer_free(initialized_conv_layer *p) {
    if (!p) return;
    tensor_init_free(&p->in_ln);
    tensor_init_free(&p->q_in_ln);
    tensor_init_free(&p->k_in_ln);
    tensor_init_free(&p->v_in_ln);
    tensor_init_free(&p->post_attn_ln);
    tensor_init_free(&p->post_attn_conv);
    tensor_init_free(&p->post_mlp_conv);
    tensor_init_free(&p->k_conv);
    tensor_init_free(&p->v_conv);
    tensor_init_free(&p->k_dyn_static);
    tensor_init_free(&p->k_dyn_proj);
    tensor_init_free(&p->v_dyn_static);
    tensor_init_free(&p->v_dyn_proj);
    *p = (initialized_conv_layer){0};
}

static const tensor *lookup(const checkpoint_part *part, size_t layer, const char *suffix) {
    char name[256];
    int n = snprintf(name, sizeof(name), "model.layers.%zu.%s", layer, suffix);
    if (n < 0 || (size_t)n >= sizeof(name)) return NULL;
    return tensor_store_find(&part->weights, name);
}

/* Canonical scalar payloads are little-endian. */
static int load(initialized_tensor *dst, const tensor *t,
                size_t rank, const size_t *shape) {
    if (!t || t->fortran_order || t->rank != rank) return 0;
    size_t count = 1, width;
    tensor_init_dtype type;
    if (!strcmp(t->dtype, "F32")) { width = 4; type = TENSOR_INIT_F32; }
    else if (!strcmp(t->dtype, "F16")) { width = 2; type = TENSOR_INIT_F16; }
    else if (!strcmp(t->dtype, "BF16")) { width = 2; type = TENSOR_INIT_BF16; }
    else if (!strcmp(t->dtype, "I8")) { width = 1; type = TENSOR_INIT_I8; }
    else if (!strcmp(t->dtype, "U8")) { width = 1; type = TENSOR_INIT_U8; }
    else return 0;
    for (size_t i = 0; i < rank; ++i) {
        if (!shape[i] || t->shape[i] != shape[i] || count > SIZE_MAX / shape[i])
            return 0;
        count *= shape[i];
    }
    if (count > SIZE_MAX / width || t->bytes != count * width || !t->data)
        return 0;
    return tensor_init_f32_shaped(dst, t->data, t->bytes, type, 1, rank, shape) == 0;
}

static int vector(initialized_tensor *dst, const checkpoint_part *p, size_t layer,
                  const char *name, size_t n) {
    return load(dst, lookup(p, layer, name), 1, &n);
}

static int matrix(initialized_tensor *dst, const checkpoint_part *p, size_t layer,
                  const char *name, size_t a, size_t b) {
    size_t shape[] = {a, b};
    return load(dst, lookup(p, layer, name), 2, shape);
}

/* [:, 0, :].T on [channels, 1, kernel]; output is contiguous [kernel, channels]. */
static int transpose(initialized_tensor *dst, const checkpoint_part *p, size_t layer,
                     const char *name, size_t channels, size_t kernel) {
    size_t shape[] = {channels, 1, kernel};
    initialized_tensor src = {0};
    if (!load(&src, lookup(p, layer, name), 3, shape)) return 0;
    float *data = malloc(src.count * sizeof(*data));
    if (!data) { tensor_init_free(&src); return 0; }
    for (size_t c = 0; c < channels; ++c)
        for (size_t k = 0; k < kernel; ++k)
            memcpy(&data[k * channels + c], &src.data[c * kernel + k], sizeof(float));
    *dst = (initialized_tensor){.data = data, .count = src.count,
                                 .rank = 2, .shape = {kernel, channels}};
    tensor_init_free(&src);
    return 1;
}

int conv_layer_init(initialized_conv_layer *dst, const checkpoint_part *p,
                    size_t layer, int sliding, size_t hidden, size_t channels,
                    size_t heads, size_t kv_kernel, size_t post_kernel) {
    initialized_conv_layer v = {0};
    if (!dst || !p || (sliding != 0 && sliding != 1) || !hidden || !channels ||
        !heads || channels % heads || !kv_kernel || !post_kernel ||
        heads > SIZE_MAX / kv_kernel) return 0;
    v.layer_index = layer;
    v.is_sliding = sliding;
    if (sliding) {
        if (!vector(&v.in_ln, p, layer, "input_layernorm.weight", hidden) ||
            !transpose(&v.k_conv, p, layer, "self_attn.k_proj.sconv.conv1d.weight",
                       channels, kv_kernel) ||
            !transpose(&v.v_conv, p, layer, "self_attn.v_proj.sconv.conv1d.weight",
                       channels, kv_kernel)) goto fail;
    } else {
        if (!vector(&v.q_in_ln, p, layer, "q_input_layernorm.weight", hidden) ||
            !vector(&v.k_in_ln, p, layer, "k_input_layernorm.weight", hidden) ||
            !vector(&v.v_in_ln, p, layer, "v_input_layernorm.weight", hidden) ||
            !matrix(&v.k_dyn_static, p, layer, "self_attn.k_proj.sconv.static_weight",
                    kv_kernel, channels) ||
            !matrix(&v.v_dyn_static, p, layer, "self_attn.v_proj.sconv.static_weight",
                    kv_kernel, channels) ||
            !matrix(&v.k_dyn_proj, p, layer, "self_attn.k_proj.sconv.weight_proj.weight",
                    heads * kv_kernel, hidden) ||
            !matrix(&v.v_dyn_proj, p, layer, "self_attn.v_proj.sconv.weight_proj.weight",
                    heads * kv_kernel, hidden)) goto fail;
    }
    if (!vector(&v.post_attn_ln, p, layer, "post_attention_layernorm.weight", hidden) ||
        !transpose(&v.post_attn_conv, p, layer, "post_attention_convolution.conv1d.weight",
                   hidden, post_kernel) ||
        !transpose(&v.post_mlp_conv, p, layer, "post_mlp_convolution.conv1d.weight",
                   hidden, post_kernel)) goto fail;
    conv_layer_free(dst);
    *dst = v;
    return 1;
fail:
    conv_layer_free(&v);
    return 0;
}
