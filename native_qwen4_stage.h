#ifndef NATIVE_QWEN4_STAGE_H
#define NATIVE_QWEN4_STAGE_H
#include "native_qwen4_cold.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct native_qwen4_stage native_qwen4_stage;
typedef struct {
    uint64_t offset, bytes;
} native_qwen4_stage_range;

/* Single owner. Compile the implementation with ARC. Device and returned
 * buffer are borrowed bridged Metal objects. The store duplicates fds and
 * copies records; the caller can release both arrays after creation.
 * A single persistent shared buffer owns the entire bounded payload cache.
 * No MLX, weight decompression, GPU submissions, or command waits here. */
native_qwen4_stage *native_qwen4_stage_create(void *device,
    const int *fds, size_t files, const native_qwen4_cold_record *records,
    size_t count, size_t budget_bytes, unsigned workers);
void native_qwen4_stage_destroy(native_qwen4_stage *stage);
/* One outstanding batch of 1..8 keys. Wait with the same count. Invalid
 * wait arguments leave the batch pending; read errors consume it without
 * publishing ranges. Returns 1 on success or 0 with errno on failure. */
int native_qwen4_stage_submit(native_qwen4_stage *stage,
    const uint32_t *keys, size_t count);
int native_qwen4_stage_wait(native_qwen4_stage *stage,
    native_qwen4_stage_range *ranges, size_t count);
/* Buffer lives until destroy; payload ranges last until next submit or
 * destroy. Owner must finish GPU readers before either operation. */
void *native_qwen4_stage_buffer(native_qwen4_stage *stage);
int native_qwen4_stage_stats(native_qwen4_stage *stage,
    native_qwen4_cold_stats *stats);
#ifdef __cplusplus
}
#endif
#endif
