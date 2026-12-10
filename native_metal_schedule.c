#include "native_metal_schedule.h"
#include <stdlib.h>

typedef struct {
    native_model_event *events;
    size_t count, capacity;
} event_list;

static int collect(void *context, const native_model_event *event)
{
    event_list *list = context;
    if (list->count == list->capacity) return 0;
    list->events[list->count++] = *event;
    return 1;
}

static int encode_range(const event_list *list, size_t begin, size_t end,
    size_t first, size_t rows, native_metal_span_fn encode, void *context)
{
    for (size_t i = begin; i < end; ++i)
        if (!encode(context, &list->events[i], first, rows)) return 0;
    return 1;
}

static int schedule(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, size_t rows,
    native_metal_span_fn encode, void *context, int rowwise)
{
    if (!cache || !rows || rows > 8 || !encode) return 0;
    size_t effective_passes = passes ? passes : 1;
    if (effective_passes == SIZE_MAX ||
        cache->slot_count > SIZE_MAX - effective_passes - 1) return 0;
    size_t capacity = cache->slot_count + effective_passes + 1;
    if (capacity > SIZE_MAX / sizeof(native_model_event)) return 0;
    event_list list = {calloc(capacity, sizeof(native_model_event)), 0, capacity};
    if (!list.events) return 0;
    int ok = native_model_traverse(cache, passes, flags, collect, &list);
    size_t begin = list.count, end = list.count;
    for (size_t i = 0; ok && i < list.count; ++i) {
        const native_model_event *read = &list.events[i];
        if (read->kind != NATIVE_MODEL_LAYER || read->mapping.kv_commit)
            continue;
        if (begin == list.count) begin = i;
        /* Each transient reader must precede its shared slot's final writer
         * for this row, and follow the final writer for the preceding row. */
        size_t writer = i + 1;
        for (; writer < list.count; ++writer) {
            const native_model_event *write = &list.events[writer];
            if (write->kind == NATIVE_MODEL_LAYER &&
                write->mapping.kv_commit &&
                write->mapping.kv_slot == read->mapping.kv_slot) break;
        }
        if (writer == list.count) ok = 0;
        else if (end == list.count || writer + 1 > end) end = writer + 1;
    }
    if (rowwise) {
        begin = 0;
        end = list.count;
    }
    if (ok) ok = encode_range(&list, 0, begin, 0, rows, encode, context);
    if (ok && begin < list.count) {
        for (size_t row = 0; ok && row < rows; ++row)
            ok = encode_range(&list, begin, end, row, 1, encode, context);
        if (ok) ok = encode_range(&list, end, list.count, 0, rows, encode, context);
    }
    free(list.events);
    return ok;
}

int native_metal_schedule(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, size_t rows,
    native_metal_span_fn encode, void *context)
{
    return schedule(cache, passes, flags, rows, encode, context, 0);
}

int native_metal_schedule_rowwise(const inference_cache *cache, size_t passes,
    const native_model_layer_schedule *flags, size_t rows,
    native_metal_span_fn encode, void *context)
{
    return schedule(cache, passes, flags, rows, encode, context, 1);
}
