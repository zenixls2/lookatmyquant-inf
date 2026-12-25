#ifndef NATIVE_QWEN4_ROTATE_H
#define NATIVE_QWEN4_ROTATE_H
#include "native_qwen4_route_layout.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_rotate native_qwen4_rotate;
typedef enum {
    NATIVE_QWEN4_GU_OUT = 0, /* 1024 FP32 -> BF16 before SwiGLU */
    NATIVE_QWEN4_DN_IN  = 1, /*  512 BF16 after SwiGLU -> FP16 for projection */
    NATIVE_QWEN4_DN_OUT = 2  /* 2048 FP32 -> FP32 for scatter */
} native_qwen4_rotation;

native_qwen4_rotate *native_qwen4_rotate_create(void *device, const char *source,
    char *error, size_t error_bytes);
void native_qwen4_rotate_destroy(native_qwen4_rotate *rotate);

/* Device MV: three mode-major tables following both gather maps. */
enum { Q4_ROTATE_MAP_BYTES=256*sizeof(uint32_t) };
/* Eight uint32 router IDs, one row per slot. Pass a nonempty hot view's
 * gu_s_in and matching slab. Cold GU rows become zero; DN_OUT writes
 * hot rows directly to routes. Returns 1 on success, 0 on failure. */
int q4_rotate_device(native_qwen4_rotate *s,void *command,native_qwen4_rotation mode,
    void *ids,void *signs,void *input,void *slab,void *output);

/* Record 1..8 job-packed rows. Only indexed RTR formats are supported.
 * For outputs, pass the side's manifest out_rot=false mask (1u << packed
 * format_id, RTR2/3/4 = 4/5/6). Absent {0,0} output signs also bypass.
 * DN input requires signs and disabled=0. Jobs from route_bind are copied
 * as offsets; retain borrowed buffers and fence slab readers before reuse.
 * Output must not alias either input, including hidden heap aliases.
 * Returns 1 on success, 0 on failure. No submission or synchronization. */
int native_qwen4_rotate_encode(native_qwen4_rotate *rotate, void *command,
    native_qwen4_rotation mode, const native_qwen4_route_job *jobs, size_t count,
    uint32_t disabled, void *input, void *slab, void *output);
#ifdef __cplusplus
}
#endif
#endif
