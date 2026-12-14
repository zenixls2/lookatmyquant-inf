#ifndef NATIVE_QWEN4_EMBED_H
#define NATIVE_QWEN4_EMBED_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
enum {
    NATIVE_QWEN4_EMBED_BYTES = 190833318 + 67528,
    NATIVE_QWEN4_EMBED_VOCAB = 248320,
    NATIVE_QWEN4_EMBED_HIDDEN_BYTES = 4 * 2048 * 2
};
typedef struct native_qwen4_embed native_qwen4_embed;

/* Pinned Qwen4-35B-A3B LookAtMyQuant 3.5-10.6GB. Budget covers requested
 * resident MTLBuffer lengths, excluding driver overhead and caller buffers. */
native_qwen4_embed *native_qwen4_embed_create(void *device, const char *root,
    size_t budget, const char *source, char *error, size_t error_bytes);
void native_qwen4_embed_destroy(native_qwen4_embed *state);

/* B=T=1. Write contiguous BF16 hidden[4][2048] at offset zero. Caller owns
 * command and tracked shared/private buffers; retain through completion.
 * Returns 1 if encoded, 0 on failure. Never submits or waits. */
int native_qwen4_embed_encode(native_qwen4_embed *state, void *command,
    uint32_t token, void *hidden);
/* GPU-generated uint32[1] token at offset zero, disjoint from hidden.
 * Caller guarantees token < vocab; invalid device IDs produce a zero row. */
int native_qwen4_embed_encode_buffer(native_qwen4_embed *state, void *command,
    void *token, void *hidden);
#ifdef __cplusplus
}
#endif
#endif
