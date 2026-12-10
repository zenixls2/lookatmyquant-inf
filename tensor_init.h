#ifndef TENSOR_INIT_H
#define TENSOR_INIT_H
#include <stddef.h>

typedef enum { TENSOR_INIT_F16, TENSOR_INIT_I8, TENSOR_INIT_U8,
               TENSOR_INIT_F32, TENSOR_INIT_BF16 } tensor_init_dtype;
#define TENSOR_INIT_MAX_RANK 32
typedef struct {
    float *data;
    size_t count;
    size_t rank;
    size_t shape[TENSOR_INIT_MAX_RANK];
} initialized_tensor;

/* Zero-initialize dst before first use. Failed calls preserve dst.
 * Input is contiguous serialized scalar data, not packed codes. */
int tensor_init_f32(initialized_tensor *dst, const void *src, size_t bytes,
                    tensor_init_dtype dtype, int little_endian);
/* Contiguous C-order shape; rank zero is a scalar. */
int tensor_init_f32_shaped(initialized_tensor *dst, const void *src, size_t bytes,
                          tensor_init_dtype dtype, int little_endian,
                          size_t rank, const size_t *shape);
void tensor_init_free(initialized_tensor *dst);
#endif
