#ifndef NATIVE_QWEN4_HOT_STORE_H
#define NATIVE_QWEN4_HOT_STORE_H
#include "native_qwen4_hot_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_hot_store native_qwen4_hot_store;
typedef struct {
    void *slab, *gu_s_in; /* borrowed id<MTLBuffer>; slab NULL if all cold */
    size_t slab_bytes;
    uint32_t count, gu_disabled, dn_disabled;
} native_qwen4_hot_view;

typedef struct {
    size_t layers, experts, slab_bytes, sign_bytes;
    size_t payload_bytes, payload_preads; /* includes GU signs, excludes routing maps */
} native_qwen4_hot_stats;

/* Single owner. Synchronously load layers [0,layers), 1..40, on borrowed
 * id<MTLDevice>. Keep index and files immutable through create only. Budget
 * covers aggregate requested buffer lengths (slabs + 2048 signs per layer;
 * sign_bytes also includes 6144 bytes of GPU maps per nonempty layer if
 * either gather flag is 1, or 9216 bytes total per nonempty layer for
 * device MV including rotation maps), excluding driver overhead and CPU metadata.
 * Keep flags stable from initialization to destroy. NULL with errno on failure;
 * EFBIG before any buffer allocation or payload I/O if budget is exceeded.
 *
 * Views, stats and tracked shared buffers are borrowed, read-only until
 * destroy. Never modify contents, recycle storage or release borrowed objects.
 * Caller must finish all encoding and fence every command using these buffers
 * before destroy, including on error. Destroy does not wait. */
native_qwen4_hot_store *native_qwen4_hot_store_create(void *device,
    const native_qwen4_hot_index *index,size_t layers,size_t budget);
void native_qwen4_hot_store_destroy(native_qwen4_hot_store *store);
const native_qwen4_hot_stats *native_qwen4_hot_store_stats(const native_qwen4_hot_store *store);
const native_qwen4_hot_view *native_qwen4_hot_store_layer(
    const native_qwen4_hot_store *store,uint32_t layer);
/* Copies a job referencing this layer's slab. Same errors as hot_plan_job. */
int native_qwen4_hot_store_job(const native_qwen4_hot_store *store,uint32_t layer,
    uint32_t expert,uint32_t scatter,size_t rows,native_qwen4_route_job *out);

#ifdef __cplusplus
}
#endif
#endif
