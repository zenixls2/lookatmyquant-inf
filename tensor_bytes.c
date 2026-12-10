#include "tensor_bytes.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void tensor_bytes_free(tensor_bytes *dst) {
    if (!dst) return;
    free(dst->data);
    *dst = (tensor_bytes){0};
}

int tensor_bytes_init(tensor_bytes *dst, const void *src, size_t bytes,
                      size_t width, int little_endian) {
    if (!dst || (bytes && !src) ||
        (width != 1 && width != 2 && width != 4 && width != 8) ||
        bytes % width || (little_endian != 0 && little_endian != 1))
        return -1;
    unsigned char *copy = bytes ? malloc(bytes) : NULL;
    if (bytes && !copy) return -1;
    const uint16_t one = 1;
    int host_little = *(const unsigned char *)&one == 1;
    const unsigned char *raw = src;
    if (bytes && (width == 1 || host_little == little_endian))
        memcpy(copy, raw, bytes);
    else
        for (size_t i = 0; i < bytes; i += width)
            for (size_t j = 0; j < width; ++j)
                copy[i+j] = raw[i+width-1-j];
    tensor_bytes_free(dst);
    *dst = (tensor_bytes){copy, bytes};
    return 0;
}
