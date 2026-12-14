#ifndef NATIVE_QWEN4_ROUTER_STORE_H
#define NATIVE_QWEN4_ROUTER_STORE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_router_store native_qwen4_router_store;
enum { NATIVE_QWEN4_GATE_BYTES = 256 * 2048 * 2 };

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
