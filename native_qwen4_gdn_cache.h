#ifndef NATIVE_QWEN4_GDN_CACHE_H
#define NATIVE_QWEN4_GDN_CACHE_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_gdn_cache native_qwen4_gdn_cache;
typedef struct {
    void *conv_in,*conv_out; /* FP32[3,8192], widened BF16 history */
    void *rec_in,*rec_out;   /* FP32[32,128,128] */
} native_qwen4_gdn_buffers;

/* Single sequence, single owner. Two tracked slots per recurrent layer.
 * Budget covers requested buffer lengths only. No GPU work during setup.
 * Drain all commands before finish or destroy; these calls never wait. */
size_t native_qwen4_gdn_cache_bytes(void);
native_qwen4_gdn_cache *native_qwen4_gdn_cache_create(void *device,size_t budget);
void native_qwen4_gdn_cache_destroy(native_qwen4_gdn_cache *cache);
/* Reserve layers 0,1,2,4,...,38 once in order, at the accepted position.
 * On any failure discard unsubmitted commands, drain and finish with accept=0.
 * Pending outputs must be fully overwritten on every attempt. */
int native_qwen4_gdn_cache_next(native_qwen4_gdn_cache *cache,uint64_t position,
    unsigned layer,native_qwen4_gdn_buffers *buffers);
/* Publish only after the entire token (including non-GDN work) succeeds.
 * Invalid/partial acceptance leaves the transaction open for discard. */
int native_qwen4_gdn_cache_finish(native_qwen4_gdn_cache *cache,uint64_t position,int accept);
#ifdef __cplusplus
}
#endif
#endif
