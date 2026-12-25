#ifndef NATIVE_QWEN4_MODEL_H
#define NATIVE_QWEN4_MODEL_H
#include <stdint.h>
typedef struct native_qwen4_model native_qwen4_model;
/* Choose "stock" or "fast" once at open. Reset keeps the same router.
 * The original open function defaults to "stock". */
native_qwen4_model *native_qwen4_model_open_with_router(const char *root,const char *shaders,
    unsigned capacity,const char *router_mode);
/* Single sequence, serial, short-context T1. A failed close retains ownership. */
native_qwen4_model *native_qwen4_model_open(const char *root,const char *shaders,unsigned capacity);
/* Pass NULL for both outputs only for a known prompt token whose prediction
 * is unused. This commits history but skips the last MoE and readout. */
int native_qwen4_model_step(native_qwen4_model *model,unsigned position,uint32_t input,
                            uint32_t *prediction,float *optional_logits);
/* Drain and start an independent window at position 0, same capacity.
 * Returns 1 on success. On failure only close is permitted (retry until drained). */
int native_qwen4_model_reset(native_qwen4_model *m);
int native_qwen4_model_close(native_qwen4_model *model);
#endif
