#ifndef NATIVE_METAL_SCHEDULE_H
#define NATIVE_METAL_SCHEDULE_H

#include "native_model_schedule.h"

/* A decoder-owned event encoder. Row spans are contiguous within one
 * speculative window. The encoder owns per-row hidden/message state and
 * append-only cache transactions; it must not publish on callback failure. */
typedef int (*native_metal_span_fn)(void *context,
    const native_model_event *event, size_t first_row, size_t rows);

/* Encode independent prefix and suffix in batches, and the shared-loop
 * dependency region in token order. No submission or synchronization is
 * performed here. This is a scheduling primitive, not a decoder. */
int native_metal_schedule(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, size_t rows,
    native_metal_span_fn encode, void *context);
/* Diagnostic: encode all events in token order while keeping one transaction. */
int native_metal_schedule_rowwise(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, size_t rows,
    native_metal_span_fn encode, void *context);

#endif
