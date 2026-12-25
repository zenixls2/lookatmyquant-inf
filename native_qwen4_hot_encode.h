#ifndef NATIVE_QWEN4_HOT_ENCODE_H
#define NATIVE_QWEN4_HOT_ENCODE_H
#include "native_qwen4_hot_store.h"
#include "native_qwen4_gu_input.h"
#include "native_qwen4_cold_encode.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Single owner, serial uncommitted command. experts has exactly rows*8
 * row-major IDs (0..255). On success bit j of hot_mask indicates a recorded
 * write to FP32 routes[j,2048]; all other destinations are untouched. No
 * submission or reduction. All-cold records nothing and consumes no slots.
 *
 * Borrow tracked buffers: BF16 input[rows,2048], FP16 gu_in[n,2048] and
 * scratch for n=min(8,popcount(mask)). Reserve two fresh project slots per
 * chunk of eight. NATIVE_QWEN4_GATHER_QMV=1 (one row) or
 * NATIVE_QWEN4_GATHER_QMM=1 (2..4 rows) uses the resident RTR maps and
 * consumes no slots. Set before store and pipeline creation. Grouped jobs
 * share a packed decode in pairs, with singleton tails handled by QMV.
 * Keep CPU arguments (including mask) separate from buffers,
 * exclude hidden backing aliases, and retain store and resources through
 * completion. Fence all readers before reuse, arena reset or destruction.
 * On positive errno mask is unchanged: discard the WHOLE command, including
 * earlier chunks. Slots may be dirty or consumed; never rewind on failure. */
int native_qwen4_hot_encode(const native_qwen4_hot_store *store,uint32_t layer,
    const uint32_t *experts,size_t count,size_t rows,native_qwen4_gu_input *gu,
    const native_qwen4_cold_chain *chain,native_qwen4_project_arena *arena,
    void *command,void *input,void *gu_in,const native_qwen4_cold_scratch *scratch,
    void *routes,uint32_t *hot_mask);

#ifdef __cplusplus
}
#endif
#endif
