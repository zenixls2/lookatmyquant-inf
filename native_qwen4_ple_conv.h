#ifndef NATIVE_QWEN4_PLE_CONV_H
#define NATIVE_QWEN4_PLE_CONV_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_ple_conv native_qwen4_ple_conv;
typedef struct {
    void *norm_key,*norm_query,*norm_conv; /* steering BF16[8192] each */
    void *conv1d; /* steering BF16[8192,1,4], channel-major */
} native_qwen4_ple_conv_weights;

/* Single sequence/owner, starting at position zero. Includes one pending row. */
enum { NATIVE_QWEN4_PLE_CONV_BYTES = 10*8192*2 };
native_qwen4_ple_conv *native_qwen4_ple_conv_create(void *device,
    const char *source,char *error,size_t error_bytes);
void native_qwen4_ple_conv_destroy(native_qwen4_ple_conv *s);

/* Layer 1 after packed KV. key[8192], value[2048], in-place hidden[8192].
 * All external buffers are disjoint, offset-zero tracked BF16 MTLBuffers,
 * retained by caller through drain. Returns 1 on encode; no submission/wait. */
int native_qwen4_ple_conv_encode(native_qwen4_ple_conv *s,void *command,
    uint32_t position,void *hidden,void *key,void *value,
    const native_qwen4_ple_conv_weights *weights);
/* Once per successful encode after drain, with same decision as PLE IDs.
 * On rejection, regenerate hidden on retry. Destroy only after drain. */
int native_qwen4_ple_conv_finish(native_qwen4_ple_conv *s,uint32_t position,
    int drained,int accept);
#ifdef __cplusplus
}
#endif
#endif
