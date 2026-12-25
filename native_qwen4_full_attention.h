#ifndef NATIVE_QWEN4_FULL_ATTENTION_H
#define NATIVE_QWEN4_FULL_ATTENTION_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_full_attention native_qwen4_full_attention;
typedef struct {
    /* All BF16, tracked, distinct, zero offset. */
    void *q_gate; /* [16,2,256] */
    void *k,*v; /* [2,256] each */
    void *q_norm,*k_norm; /* [256] each */
    void *cosine,*sine; /* [capacity,64] each */
    void *keys,*values; /* [capacity,2,256] each */
    void *query,*output; /* [16,256] each, output feeds o_proj */
} native_qwen4_full_io;
/* Optional, mutually exclusive at creation: NATIVE_QWEN4_GQA_TILED=1 or
 * NATIVE_QWEN4_SDPA_2PASS=1. The first encoded dispatch logs its selection. */
native_qwen4_full_attention *native_qwen4_full_attention_create(void *device,const char *source);
void native_qwen4_full_attention_destroy(native_qwen4_full_attention *s);
/* T1, BF16 KV only. On failure discard command and abort token transaction. */
int native_qwen4_full_attention_encode(native_qwen4_full_attention *s,void *command,
    unsigned position,const native_qwen4_full_io *io);
#ifdef __cplusplus
}
#endif
#endif
