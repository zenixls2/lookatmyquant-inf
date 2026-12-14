#ifndef NATIVE_QWEN4_HC_PROJECT_H
#define NATIVE_QWEN4_HC_PROJECT_H
#include "native_qwen4_hc_block.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_hc_project native_qwen4_hc_project;
typedef struct native_qwen4_hc_project_weights native_qwen4_hc_project_weights;
/* Compile qwen4_hc_project.metal once per device. */
native_qwen4_hc_project *native_qwen4_hc_project_create(void *device,
    const char *source,char *error,size_t error_bytes);
void native_qwen4_hc_project_destroy(native_qwen4_hc_project *p);

/* Copy one immutable split-model HC pair (mlp=0 attention, 1 MLP), norm,
 * injection and LUTs. Includes a dedicated rotation buffer. No submission.
 * NULL on error. The returned object retains the pipelines. */
native_qwen4_hc_project_weights *native_qwen4_hc_project_open(
    const native_qwen4_hc_project *p,const char *root,unsigned layer,unsigned mlp);
/* Metadata-only requested buffer lengths for attention and MLP. Returns
 * zero on invalid metadata. open_exact rechecks before allocating buffers. */
int native_qwen4_hc_project_layer_bytes(const char *root,unsigned layer,size_t bytes[2]);
native_qwen4_hc_project_weights *native_qwen4_hc_project_open_exact(
    const native_qwen4_hc_project *p,const char *root,unsigned layer,unsigned mlp,size_t bytes);
void native_qwen4_hc_project_close(native_qwen4_hc_project_weights *w);
/* Set project_context, callbacks, down_rows=256, weight and inject_weight.
 * Caller provides mix and disjoint norm/down/mix_w/up/raw scratch. Keep w
 * alive through completion, serialize uses, never mutate borrowed buffers.
 * Direct packed path even for LM6/8 pairs (no lossy Q8 repack). */
int native_qwen4_hc_project_bind(native_qwen4_hc_project_weights *w,
    native_qwen4_hc_block *block);
int native_qwen4_hc_project_down(void *context,void *command,unsigned layer,
    void *input,void *output,unsigned rows);
int native_qwen4_hc_project_up(void *context,void *command,unsigned layer,
    void *input,void *output,unsigned rows);
#ifdef __cplusplus
}
#endif
#endif
