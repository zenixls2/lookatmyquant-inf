#include "tensor_init.h"
#include "tensor_bytes.h"
#include "tensor_numeric.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void tensor_init_free(initialized_tensor *dst) {
    if (!dst) return;
    free(dst->data);
    *dst = (initialized_tensor){0};
}

int tensor_init_f32(initialized_tensor *dst, const void *src, size_t bytes,
                    tensor_init_dtype dtype, int little_endian) {
    size_t width;
    switch (dtype) {
        case TENSOR_INIT_F16:
        case TENSOR_INIT_BF16: width = 2; break;
        case TENSOR_INIT_I8:
        case TENSOR_INIT_U8: width = 1; break;
        case TENSOR_INIT_F32: width = 4; break;
        default: return -1;
    }
    if (!dst || bytes % width || bytes / width > SIZE_MAX / sizeof(float))
        return -1;
    tensor_bytes raw = {0};
    if (tensor_bytes_init(&raw, src, bytes, width, little_endian))
        return -1;
    size_t count = bytes / width;
    float *data = count ? malloc(count * sizeof(float)) : NULL;
    if (count && !data) {
        tensor_bytes_free(&raw);
        return -1;
    }
    if (dtype == TENSOR_INIT_F16)
        tensor_f16_to_f32((const uint16_t *)raw.data, data, count);
    else if (dtype == TENSOR_INIT_BF16)
        tensor_bf16_to_f32((const uint16_t *)raw.data, data, count);
    else if (dtype == TENSOR_INIT_I8)
        tensor_i8_to_f32((const int8_t *)raw.data, data, count);
    else if (dtype == TENSOR_INIT_U8)
        tensor_u8_to_f32(raw.data, data, count);
    else if (bytes)
        memcpy(data, raw.data, bytes);
    tensor_bytes_free(&raw);
    tensor_init_free(dst);
    *dst = (initialized_tensor){.data = data, .count = count,
                                .rank = 1, .shape = {count}};
    return 0;
}

int tensor_init_f32_shaped(initialized_tensor *dst, const void *src, size_t bytes,
                          tensor_init_dtype dtype, int little_endian,
                          size_t rank, const size_t *shape) {
    if (!dst || rank > TENSOR_INIT_MAX_RANK || (rank && !shape)) return -1;
    size_t width;
    switch (dtype) {
        case TENSOR_INIT_F16:
        case TENSOR_INIT_BF16: width = 2; break;
        case TENSOR_INIT_I8:
        case TENSOR_INIT_U8: width = 1; break;
        case TENSOR_INIT_F32: width = 4; break;
        default: return -1;
    }
    size_t count = 1;
    for (size_t i = 0; i < rank; ++i) {
        if (!shape[i]) { count = 0; break; }
    }
    if (count)
        for (size_t i = 0; i < rank; ++i) {
            if (count > SIZE_MAX / shape[i]) return -1;
            count *= shape[i];
        }
    if (bytes % width || bytes / width != count) return -1;
    initialized_tensor candidate = {0};
    if (tensor_init_f32(&candidate, src, bytes, dtype, little_endian)) return -1;
    candidate.rank = rank;
    memset(candidate.shape, 0, sizeof(candidate.shape));
    if (rank) memcpy(candidate.shape, shape, rank * sizeof(*shape));
    tensor_init_free(dst);
    *dst = candidate;
    return 0;
}
