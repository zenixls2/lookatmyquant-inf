#ifndef TENSOR_STORE_H
#define TENSOR_STORE_H
#include <stddef.h>

#define TENSOR_MAX_RANK 32
typedef struct {
    char *name;
    char dtype[24];
    size_t rank, shape[TENSOR_MAX_RANK], bytes;
    int fortran_order;
    unsigned char *data;
} tensor;

typedef struct {
    tensor *items;
    size_t count;
} tensor_store;

/* Initialize stores to {0}; successful loads replace previous contents.
 * Borrowed tensor pointers remain valid until replacement or destruction. */
int tensor_store_npz(tensor_store *store, const char *path);
int tensor_store_safetensors(tensor_store *store, const char *path);
const tensor *tensor_store_find(const tensor_store *store, const char *name);
void tensor_store_free(tensor_store *store);
int npy_read_header(const unsigned char *raw, size_t size, tensor *out, size_t *offset);
#endif
