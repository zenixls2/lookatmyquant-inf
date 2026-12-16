#ifndef NATIVE_QWEN4_VOCAB_H
#define NATIVE_QWEN4_VOCAB_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
enum { NATIVE_QWEN4_VOCAB_SIZE=248320 };
typedef struct native_qwen4_vocab native_qwen4_vocab;

/* Read head_meta.json and only the header and b*.rows tensors from
 * head_packed.safetensors in model_dir. source is qwen4_vocab.metal text. */
native_qwen4_vocab *native_qwen4_vocab_create(void *device,const char *model_dir,
    const char *source,char *error,size_t error_bytes);
void native_qwen4_vocab_destroy(native_qwen4_vocab *state);

/* T=1. packed: FP32[V] projections concatenated in head_meta bucket order
 * (including the first 33 special rows). logits: FP32[V] in token order.
 * token: int32[1], lowest token ID among equal maxima, -1 on nonfinite scores.
 * Bind disjoint tracked shared/private MTLBuffers at offset zero. State
 * owns reduction scratch; serialize reuse on one queue and retain resources
 * until completion. Returns 1 on encode, 0 to discard command. No submission. */
int native_qwen4_vocab_encode(native_qwen4_vocab *state,void *command,
    void *packed,void *logits,void *token);
#ifdef __cplusplus
}
#endif
#endif
