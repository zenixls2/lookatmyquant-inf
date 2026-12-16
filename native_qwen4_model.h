#ifndef NATIVE_QWEN4_MODEL_H
#define NATIVE_QWEN4_MODEL_H
#include <stdint.h>
typedef struct native_qwen4_model native_qwen4_model;
/* Single sequence, serial, short-context T1. A failed close retains ownership. */
native_qwen4_model *native_qwen4_model_open(const char *root,const char *shaders,unsigned capacity);
int native_qwen4_model_step(native_qwen4_model *model,unsigned position,uint32_t input,
                            uint32_t *prediction,float *optional_logits);
/* Drain and start an independent window at position 0, same capacity.
 * Returns 1 on success. On failure only close is permitted (retry until drained). */
int native_qwen4_model_reset(native_qwen4_model *m);
int native_qwen4_model_close(native_qwen4_model *model);
#endif
