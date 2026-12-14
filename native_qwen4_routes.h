#ifndef NATIVE_QWEN4_ROUTES_H
#define NATIVE_QWEN4_ROUTES_H
#include <stddef.h>
#include <stdint.h>

enum { NATIVE_QWEN4_ROWS = 4, NATIVE_QWEN4_TOPK = 8,
       NATIVE_QWEN4_ROUTES = NATIVE_QWEN4_ROWS * NATIVE_QWEN4_TOPK };

typedef struct {
    uint8_t view;     /* batch-local weight view, never an output index */
    uint8_t scatter;  /* original token * 8 + route */
} native_qwen4_projection;

typedef struct {
    uint32_t keys[NATIVE_QWEN4_ROUTES]; /* first occurrence order */
    native_qwen4_projection jobs[NATIVE_QWEN4_ROUTES];
    uint8_t job_offset[NATIVE_QWEN4_ROUTES + 1];
    uint8_t unique, batches, width;
} native_qwen4_route_plan;

/* One layer/store, row-major keys, exactly rows*8 entries. UINT32_MAX is
 * hot (handled separately); other keys must be < records. Pass the reader's
 * slot count. Returns 1, or 0 with EINVAL and unchanged output on bad input.
 *
 * For b in [0,batches), native_qwen4_cold_submit keys + b*width with count
 * min(width, unique - b*width), then native_qwen4_cold_wait with that count.
 * Only after success, process jobs[job_offset[b]..job_offset[b+1]) in order.
 * Project EACH job with activation[scatter/8] and views[view], writing its
 * own output[scatter]. Only packed weights are shared. Fence all readers
 * (including GPU work) before next submit or destroy: views expire then.
 * After all batches and hot jobs complete, reduce each row in route order.
 * All-hot input yields zero batches; the plan owns no reader resources. */
int native_qwen4_plan_routes(const uint32_t *keys, size_t count, size_t rows,
    size_t records, size_t slots, native_qwen4_route_plan *out);
#endif
