#ifndef NATIVE_QWEN4_PROJECT_H
#define NATIVE_QWEN4_PROJECT_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_project native_qwen4_project;
/* Opt-in ARC implementation. Compile once from trusted UTF-8 source including
 * the geometry header emitted by export_qwen4_project.py. The project retains
 * its pipeline. All bridged Metal objects are borrowed; keep resources alive
 * and inputs stable through GPU completion. No implicit submission or wait. */
native_qwen4_project *native_qwen4_project_create(void *device,
    const char *source, char *error, size_t error_bytes);
void native_qwen4_project_destroy(native_qwen4_project *project);
/* Bindings: rotated half x, uint codes, half scales (may share one slab),
 * uint format IDs, code offsets (words), scale offsets (halves), half tables
 * HT1..3, RTR1..3, scalar LUTs, uint expert IDs, uint meta[4] = {rows,
 * routes (1..8), x_div, groups}. UINT32_MAX skips a route. Metadata buffers
 * 3..5 and 13..14 must be CPU-ready shared storage. Output is routes*rows
 * floats, disjoint from inputs. Caller verifies record boundaries within
 * shared slabs, LUT contents/order and absence of heap aliasing. Returns 0
 * on validation or encoder failure, 1 after recording the dispatch. */
int native_qwen4_project_encode(native_qwen4_project *project, void *command,
    void *const inputs[15], void *output, unsigned groups);
#ifdef __cplusplus
}
#endif
#endif
