#ifndef PARITY_NATIVE_QWEN4_MOE_H
#define PARITY_NATIVE_QWEN4_MOE_H
#include "native_qwen4_hot_store.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct moe_fixture moe_fixture;
/* Single-owner direct qwen4_lm5_guard worker only. Immutable absolute split
 * root. Seven trusted NUL-terminated sources: GU, DN, rotate, swiglu,
 * scatter, gu_input, reduce. LUTs: GU then DN bindings 6..12 (byte sizes
 * 1024,1024,1024,131072,65536,131072,8192 per side). Copied at setup.
 * Fixed layer 0, 128 MiB hot cap, 16 MiB cold cap, four reader threads.
 * Returns NULL on error. Integer functions return 1 success, 0 with errno. */
moe_fixture *moe_fixture_create(const char *root,const char *const sources[7],
    const void *const luts[14],const size_t sizes[14]);
/* Routed-only fixture: append router source and copy BF16 gate[256,2048] once. */
moe_fixture *moe_fixture_create_routed(const char *root,const char *const sources[8],
    const void *const luts[14],const size_t sizes[14],const uint16_t *gate,size_t gate_bytes);
int moe_fixture_stats(const moe_fixture *f,native_qwen4_hot_stats *hot,
    native_qwen4_cold_stats *cold);
/* rows=1..4. Six disjoint contiguous native-endian arrays in this order:
 * BF16 bits [rows,2048], U32 [rows,8], F32 [rows,8], BF16 bits [rows,2048],
 * writable F32 [rows,8,2048], writable BF16 bits [rows,2048].
 * sizes contains six exact BYTE lengths. Synchronous copy in/out. */
int moe_fixture_run(moe_fixture *f,size_t rows,const uint16_t *x,const uint32_t *ids,
    const float *weights,const uint16_t *shared,float *routes,uint16_t *output,
    const size_t sizes[6]);
/* Same layout, rows=1, ids and weights are writable outputs in router order. */
int moe_fixture_run_routed(moe_fixture *f,const uint16_t *x,uint32_t *ids,
    float *weights,const uint16_t *shared,float *routes,uint16_t *output,
    const size_t sizes[6]);
/* Always allowed. On failure keep handle alive and retry destroy. */
int moe_fixture_destroy(moe_fixture *f);
#ifdef __cplusplus
}
#endif
#endif
