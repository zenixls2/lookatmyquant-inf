#ifndef TENSOR_BYTES_H
#define TENSOR_BYTES_H
#include <stddef.h>

/* Owned copy of ordinary fixed-width scalar bytes in host byte order.
 * Initialize to zero; failure preserves the old allocation. */
typedef struct {
    unsigned char *data;
    size_t bytes;
} tensor_bytes;

int tensor_bytes_init(tensor_bytes *dst, const void *src, size_t bytes,
                      size_t width, int little_endian);
void tensor_bytes_free(tensor_bytes *dst);
#endif
