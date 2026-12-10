#include "global_init.h"

#include <string.h>

void global_steering_free(global_steering *dst) {
    if (!dst) return;
    tensor_init_free(&dst->final_in_q);
    tensor_init_free(&dst->final_norm_w);
    tensor_init_free(&dst->message_in_q);
    *dst = (global_steering){0};
}

static int convert(initialized_tensor *out, const tensor_store *store,
                   const char *name, size_t rank, const size_t *shape) {
    const tensor *src = tensor_store_find(store, name);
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
    return tensor_init_f32_shaped(out, src->data, src->bytes, dtype, 1,
                                  rank, shape) == 0;
}

int global_steering_init(global_steering *dst, const checkpoint_part *steering,
                         size_t hidden_size, size_t loop_layers) {
    if (!dst || !steering || !hidden_size ||
        (steering->weights.count && !steering->weights.items)) return 0;
    global_steering candidate = {0};
    size_t vector_shape[] = {hidden_size};
    size_t message_shape[] = {loop_layers, 4, hidden_size};
    if (!convert(&candidate.final_in_q, &steering->weights,
                 "model.final_input.query", 1, vector_shape) ||
        !convert(&candidate.final_norm_w, &steering->weights,
                 "model.norm.weight", 1, vector_shape) ||
        !convert(&candidate.message_in_q, &steering->weights,
                 "model.message_input.query", 3, message_shape)) {
        global_steering_free(&candidate);
        return 0;
    }
    global_steering_free(dst);
    *dst = candidate;
    return 1;
}
