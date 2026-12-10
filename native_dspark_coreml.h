#ifndef NATIVE_DSPARK_COREML_H
#define NATIVE_DSPARK_COREML_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_dspark_coreml native_dspark_coreml;
typedef struct {
    uint64_t calls, failures, seeds, seed_bytes, delta_bytes;
    double setup_seconds, input_seconds, predict_seconds, output_seconds, wait_seconds;
} native_dspark_coreml_profile;
/* Model is a compiled .mlmodelc directory, exported by export_dspark_coreml.py.
 * cpu_only is useful for fixture validation; otherwise CPU_AND_NE (never GPU).
 * One exclusive caller; one prediction in flight. */
native_dspark_coreml *native_dspark_coreml_create(const char *model, uint32_t capacity,
                                                 int cpu_only);
void native_dspark_coreml_free(native_dspark_coreml *);
void native_dspark_coreml_reset(native_dspark_coreml *);
/* Inputs are host-readable (including shared MTLBuffer.contents), after producer
 * completion. KV is [count,8,128] FP32 for each of 3 layers; mask_embed and
 * final_norm contain 2304 BF16 checkpoint elements. Submit copies only the
 * committed delta; initial seed/rollback copies committed history. No speculative
 * KV needs publishing: accepted target taps replace it in native context. */
int native_dspark_coreml_submit(native_dspark_coreml *, uint32_t count,
    const float *anchor, const uint16_t *mask_embed,
    const float *const keys[3], const float *const values[3]);
/* Wait and publish FP32 [8,2304] normalized hidden into caller's shared buffer.
 * Output remains untouched on failure. Caller must reset on unrelated histories. */
int native_dspark_coreml_wait(native_dspark_coreml *, const uint16_t *final_norm, float *hidden);
void native_dspark_coreml_get_profile(native_dspark_coreml *, native_dspark_coreml_profile *);
#ifdef __cplusplus
}
#endif
#endif
