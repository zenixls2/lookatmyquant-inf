#ifndef NATIVE_QWEN4_PLE_LOOKUP_H
#define NATIVE_QWEN4_PLE_LOOKUP_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_ple_lookup native_qwen4_ple_lookup;
enum {
    NATIVE_QWEN4_PLE_LOOKUP_BYTES = 67528 + 4080,
    NATIVE_QWEN4_PLE_LOOKUP_OUTPUT_BYTES = 16 * 128 * 2
};

/* Pinned 3.5-10.6GB pack. Budget covers resident Metal LUTs and signs.
 * Keep the pack immutable while open; the table and index stay on disk. */
native_qwen4_ple_lookup *native_qwen4_ple_lookup_create(void *device,const char *root,
    size_t budget,const char *source,char *error,size_t error_bytes);
void native_qwen4_ple_lookup_destroy(native_qwen4_ple_lookup *state);

/* Pass native_qwen4_ple_ids_next output. Synchronous bounded preads, then
 * 1664 bytes copied inline per command. Writes contiguous BF16[16][128]
 * at offset zero of a caller-owned tracked shared/private MTLBuffer.
 * Retain state and output through completion. 1 encoded, 0 failure.
 * Does not advance history, submit commands or wait for GPU work. */
int native_qwen4_ple_lookup_encode(native_qwen4_ple_lookup *state,void *command,
    const uint32_t ids[16],void *output);
#ifdef __cplusplus
}
#endif
#endif
