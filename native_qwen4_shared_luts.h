#ifndef NATIVE_QWEN4_SHARED_LUTS_H
#define NATIVE_QWEN4_SHARED_LUTS_H
#include "native_qwen4_shared_store.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_luts native_qwen4_shared_luts;
typedef struct {
    void *lm6,*lm8;   /* half[64], half[256] for shared_pack levels */
    void *rtr3,*rtr4; /* half[4096] each, shared_dense slots 10 and 11 */
} native_qwen4_shared_lut_buffers;

/* Compile qwen4_shared_luts.metal once. All Metal handles are borrowed. */
native_qwen4_shared_luts *native_qwen4_shared_luts_create(void *device,
    const char *source,char *error,size_t error_bytes);
void native_qwen4_shared_luts_destroy(native_qwen4_shared_luts *state);

/* Record one FP32->FP16 conversion per supported format present in store.
 * LM5 and NVFP4R are skipped. Supply exact-sized, dedicated, tracked shared
 * MTLBuffers at offset zero on the same device; absent formats are ignored.
 * Outputs must not alias each other or any store resources (including heaps).
 * Returns 1 if recorded, 0 for no supported tables, invalid inputs or encoder
 * failure. No submission or wait. Keep store and outputs alive; caller MUST
 * fence successful completion before CPU reads, including shared_pack_create. */
int native_qwen4_shared_luts_encode(native_qwen4_shared_luts *state,void *command,
    const native_qwen4_shared_store *store,const native_qwen4_shared_lut_buffers *out);
#ifdef __cplusplus
}
#endif
#endif
