#ifndef NATIVE_DFLASH2_METAL_H
#define NATIVE_DFLASH2_METAL_H
#include "tensor_store.h"
#include <stdint.h>
void *dflash2_metal_create(const tensor_store *, const char *library, int quantize);
void dflash2_metal_destroy(void *);
int dflash2_metal_push(void *, const float *, size_t, size_t, uint64_t);
int dflash2_metal_hidden(void *, const float *, float *, size_t, uint64_t);
#endif
