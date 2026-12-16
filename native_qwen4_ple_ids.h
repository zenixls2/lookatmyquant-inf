#ifndef NATIVE_QWEN4_PLE_IDS_H
#define NATIVE_QWEN4_PLE_IDS_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
/* Pinned Qwen4-35B-A3B LookAtMyQuant 3.5-10.6GB, zero-based layer 1.
 * Single sequence, single owner. Initialize before the first token. */
typedef struct {
    uint32_t position,history[2]; /* committed, oldest first */
    uint32_t token,pending;
} native_qwen4_ple_ids;

void native_qwen4_ple_ids_init(native_qwen4_ple_ids *state);
/* Reserve once per token. Caller-owned logical table row IDs: eight bigram
 * heads followed by eight trigram heads. Failure leaves state and IDs intact. */
int native_qwen4_ple_ids_next(native_qwen4_ple_ids *state,uint32_t position,
    uint32_t token,uint32_t ids[16]);
/* After token cache finish succeeds, pass the same position and accept flag.
 * 1 commits the token, 0 discards it for retry. Returns 0 on invalid calls. */
int native_qwen4_ple_ids_finish(native_qwen4_ple_ids *state,uint32_t position,int accept);
#ifdef __cplusplus
}
#endif
#endif
