#ifndef NATIVE_QWEN4_TOKEN_CACHE_H
#define NATIVE_QWEN4_TOKEN_CACHE_H
#include "native_qwen4_gdn_cache.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_token_cache native_qwen4_token_cache;
typedef struct {
    native_qwen4_gdn_buffers gdn; /* already reserved for layer%4 != 3 */
    void *keys,*values; /* layer%4 == 3: tracked BF16[capacity,2,256] each */
} native_qwen4_token_buffers;

/* Single sequence, single owner. Requested buffer lengths including GDN;
 * zero for invalid capacities (valid: 1..2048). No command submission. */
size_t native_qwen4_token_cache_bytes(unsigned capacity);
native_qwen4_token_cache *native_qwen4_token_cache_create(void *device,
    unsigned capacity,size_t budget);
/* Destroy only after drain. */
void native_qwen4_token_cache_destroy(native_qwen4_token_cache *cache);

/* Start at position zero. Reserve layers 0..39 once in order. Inactive
 * fields are zero. Overwrite GDN outputs and the entire current K,V row
 * on every attempt; read only the prefix through position after writing. */
int native_qwen4_token_cache_next(native_qwen4_token_cache *cache,
    unsigned position,unsigned layer,native_qwen4_token_buffers *buffers);
/* Caller discards unsubmitted commands and confirms all submitted work
 * drained (drained=1). Accept only a fully successful token; accept=0
 * resets reservations for retry at position. Failure leaves state intact. */
int native_qwen4_token_cache_finish(native_qwen4_token_cache *cache,
    unsigned position,int drained,int accept);
#ifdef __cplusplus
}
#endif
#endif
