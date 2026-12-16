#ifndef NATIVE_QWEN4_ATTN_BANK_H
#define NATIVE_QWEN4_ATTN_BANK_H
#include "native_qwen4_attn_block.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_attn_bank native_qwen4_attn_bank;
/* Trusted export_qwen4_shared.py attn_source UTF-8 text, valid until next
 * lookup or create returns. Called once per distinct key. NULL if missing. */
typedef const char *(*native_qwen4_attn_source_fn)(void *context,
    uint32_t columns,uint32_t rows,uint32_t fid_mask);
typedef struct {
    const native_qwen4_attn_view *view;
    native_qwen4_attn_stage stage[4]; /* block order; LM5 and unused slots empty */
} native_qwen4_attn_bank_view;
typedef struct {
    size_t layers,projections,lm5_projections,dense_pipelines,buffer_bytes;
} native_qwen4_attn_bank_stats;

/* Synchronous setup of [0,layers), 1..40. Borrow the immutable store through
 * destroy. Fenced CPU-ready half LUTs and source callback needed only during
 * create. All handles on one device. Budget covers aggregate pack buffers,
 * excluding store, scratch, pipelines and overhead. NULL + errno on failure
 * (EFBIG for budget); optional compiler diagnostic. Drain users before
 * destroy; no implicit waits. Views, packs and pipelines borrowed until then. */
native_qwen4_attn_bank *native_qwen4_attn_bank_create(void *device,
    const native_qwen4_attn_store *store,size_t layers,
    const native_qwen4_shared_pack_luts *luts,native_qwen4_attn_source_fn source,
    void *context,size_t budget,char *error,size_t error_bytes);
const native_qwen4_attn_bank_view *native_qwen4_attn_bank_layer(
    const native_qwen4_attn_bank *bank,uint32_t layer);
const native_qwen4_attn_bank_stats *native_qwen4_attn_bank_get_stats(
    const native_qwen4_attn_bank *bank);
/* Set only block->view and stage for block->layer. Caller supplies lm5 and
 * other execution bindings. Returns 0 without changes on invalid arguments. */
int native_qwen4_attn_bank_bind(const native_qwen4_attn_bank *bank,
    native_qwen4_attn_block *block);
void native_qwen4_attn_bank_destroy(native_qwen4_attn_bank *bank);
#ifdef __cplusplus
}
#endif
#endif
