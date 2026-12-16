#ifndef NATIVE_QWEN4_SHARED_BANK_H
#define NATIVE_QWEN4_SHARED_BANK_H
#include "native_qwen4_shared_pack.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_shared_bank native_qwen4_shared_bank;
typedef enum {
    NATIVE_QWEN4_SHARED_BANK_FUSED,
    NATIVE_QWEN4_SHARED_BANK_NV_GATE,
    NATIVE_QWEN4_SHARED_BANK_LM5_UP
} native_qwen4_shared_bank_mode;

/* Pass gu and down to native_qwen4_shared_pair_bind. Set pair.special first:
 * NULL for FUSED (gate then up), required otherwise. NV_GATE packs up only;
 * LM5_UP packs gate only. Inspect either pack with native_qwen4_shared_pack_get. */
typedef struct {
    const native_qwen4_shared_pack *gu,*down;
    native_qwen4_shared_bank_mode mode;
} native_qwen4_shared_bank_view;

typedef struct {
    size_t layers,buffer_bytes;
} native_qwen4_shared_bank_stats;

/* Synchronously pack store layers [0,layers), 1..40. Device, store and
 * fenced CPU-ready LUTs are borrowed during create; shared_apply separately
 * requires the same live store at execution. Budget is the combined pack
 * buffer_bytes, excluding store, LUT sources, scratch and driver overhead.
 * NULL + errno on failure; EFBIG if the remaining budget cannot fit a pack.
 * No partial bank escapes. Views and packs are borrowed until destroy.
 * Caller must drain all users before destruction; destroy never waits. */
native_qwen4_shared_bank *native_qwen4_shared_bank_create(void *device,
    const native_qwen4_shared_store *store,size_t layers,
    const native_qwen4_shared_pack_luts *luts,size_t budget);
const native_qwen4_shared_bank_view *native_qwen4_shared_bank_layer(
    const native_qwen4_shared_bank *bank,uint32_t layer);
const native_qwen4_shared_bank_stats *native_qwen4_shared_bank_get_stats(
    const native_qwen4_shared_bank *bank);
void native_qwen4_shared_bank_destroy(native_qwen4_shared_bank *bank);
#ifdef __cplusplus
}
#endif
#endif
