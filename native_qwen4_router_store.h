#ifndef NATIVE_QWEN4_ROUTER_STORE_H
#define NATIVE_QWEN4_ROUTER_STORE_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_router_store native_qwen4_router_store;
enum { NATIVE_QWEN4_GATE_BYTES = 256 * 2048 * 2 };

static inline int native_qwen4_router_mode_valid(const char *mode) {
    return mode && (!strcmp(mode,"stock") || !strcmp(mode,"fast"));
}

/* The legacy entry points select stock. Explicit mode validates all 40
 * gates for that mode and never substitutes another set of weights. */
int native_qwen4_router_store_check_mode(const char *model_dir,const char *mode);
native_qwen4_router_store *native_qwen4_router_store_create_mode(void *device,
    const char *model_dir,const char *mode,uint64_t layer_mask,size_t budget);

/* Experimental. Validate model_dir/steering.safetensors, including all 40
 * stock entries, using only its header and file size. 1 success, 0 + errno. */
int native_qwen4_router_store_check(const char *model_dir);

/* Bit i selects layer i (0..39); use UINT64_C(1)<<i for a single gate.
 * Keep the file immutable through create. Budget is the sum of requested
 * Metal buffer lengths, excluding driver and CPU metadata. EFBIG before
 * allocation or payload reads if exceeded. Returns NULL + errno on failure. */
native_qwen4_router_store *native_qwen4_router_store_create(void *device,
    const char *model_dir, uint64_t layer_mask, size_t budget);

/* Borrowed read-only tracked shared id<MTLBuffer> of BF16 [256][2048] for
 * native_qwen4_router_encode, or NULL if absent. No I/O. Fence every use
 * before destroy; the store does not submit commands or wait. */
void *native_qwen4_router_store_layer(const native_qwen4_router_store *store,
    uint32_t layer);
void native_qwen4_router_store_destroy(native_qwen4_router_store *store);

#ifdef __cplusplus
}
#endif
#endif
