#ifndef NATIVE_QWEN4_SHARED_RUNTIME_H
#define NATIVE_QWEN4_SHARED_RUNTIME_H
#include "native_qwen4_routed_moe.h"
#include "native_qwen4_shared_pack.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_runtime native_qwen4_shared_runtime;

/* Return trusted export_qwen4_shared.py UTF-8 text, valid until the next
 * lookup or create returns. NULL means missing. One call per distinct key. */
typedef const char *(*native_qwen4_shared_source_fn)(void *context,
    uint32_t columns,uint32_t fid_mask,uint32_t n_mats);
typedef struct {
    const char *gu_input,*swiglu,*shared_post,*shared_gate; /* qwen4_*.metal */
    const char *shared_nv; /* only required for NVFP4R gate */
    void *lm5_library; /* shared LM5 up only: see native_qwen4_shared_lm5.h */
    native_qwen4_shared_source_fn dense;
    void *context;
} native_qwen4_shared_sources;

typedef struct {
    size_t layers,dense_pipelines,bank_bytes,scratch_bytes,buffer_bytes;
} native_qwen4_shared_runtime_stats;

/* Prepare layers [0,layers), 1..40. Borrow the immutable store through
 * destroy; fenced CPU-ready half LUTs and trusted sources/library only
 * during create. All Metal handles on one device. Budget covers requested
 * bank + scratch buffer lengths, excluding inputs, pipelines and overhead.
 * NULL with errno on failure (EFBIG for budget); optional diagnostic text. */
native_qwen4_shared_runtime *native_qwen4_shared_runtime_create(void *device,
    const native_qwen4_shared_store *store,size_t layers,
    const native_qwen4_shared_pack_luts *luts,const native_qwen4_shared_sources *sources,
    size_t budget,char *error,size_t error_bytes);
const native_qwen4_shared_runtime_stats *native_qwen4_shared_runtime_get_stats(
    const native_qwen4_shared_runtime *runtime);

/* Pass this native_qwen4_shared_encode_fn with runtime as context to
 * routed_moe_run_with_shared. Single owner, serial scratch reuse. Supply
 * disjoint dedicated buffers, including from store resources. Discard the
 * command on 0. Fence/drain all users before destroy; no implicit waits. */
int native_qwen4_shared_runtime_encode(void *context,void *command,
    uint32_t layer,void *x,void *shared);
void native_qwen4_shared_runtime_destroy(native_qwen4_shared_runtime *runtime);
#ifdef __cplusplus
}
#endif
#endif
