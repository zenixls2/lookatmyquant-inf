#include "native_model_schedule.h"

#include <stdint.h>
#include <stdlib.h>

static int visit_layer(const inference_cache *cache,
                       const native_model_layer_schedule *flags,
                       native_model_visit_fn callback, void *context,
                       size_t layer, size_t pass, size_t *visit, size_t *blocks)
{
    native_model_event event = {0};
    event.kind = NATIVE_MODEL_LAYER;
    event.visit = *visit;
    event.pass = pass;
    event.block_count = *blocks;
    event.layer = layer;
    event.flags = flags[layer];
    event.has_messages = pass != 0;
    if (event.has_messages)
        event.message_query = layer - cache->loop_start;
    if (inference_cache_map(cache, layer, pass, event.flags.is_sliding,
                            &event.mapping) != KV_SLAB_OK ||
        !callback(context, &event))
        return 0;
    *blocks += (size_t)event.flags.is_block_boundary;
    ++*visit;
    return 1;
}

int native_model_traverse(const inference_cache *cache, size_t requested_passes,
                          const native_model_layer_schedule *flags,
                          native_model_visit_fn callback, void *context)
{
    if (!cache || !cache->slots || !flags || !callback || !cache->layers ||
        cache->loop_start > cache->loop_end || cache->loop_end > cache->layers)
        return 0;
    size_t width = cache->loop_end - cache->loop_start;
    size_t passes = requested_passes ? requested_passes : 1;
    size_t mapped_passes = width ? passes : 1;
    if (cache->loop_passes != mapped_passes ||
        (width && passes - 1 > (SIZE_MAX - cache->layers) / width) ||
        cache->slot_count != cache->layers + (mapped_passes - 1) * width)
        return 0;
    for (size_t i = 0; i < cache->layers; ++i) {
        if ((flags[i].is_sliding != 0 && flags[i].is_sliding != 1) ||
            (flags[i].is_block_boundary != 0 && flags[i].is_block_boundary != 1))
            return 0;
    }
    size_t visit = 0, blocks = 0;
    for (size_t i = 0; i < cache->loop_start; ++i) {
        if (!visit_layer(cache, flags, callback, context, i, 0, &visit, &blocks))
            return 0;
    }
    size_t pre_blocks = blocks;
    native_model_event event = {0};
    event.kind = NATIVE_MODEL_SAVE_LOOP;
    event.visit = visit;
    event.block_count = blocks;
    if (!callback(context, &event))
        return 0;

    for (size_t pass = 0; pass < passes; ++pass) {
        if (pass) {
            event = (native_model_event){0};
            event.kind = NATIVE_MODEL_RESTORE_LOOP;
            event.visit = visit;
            event.pass = pass;
            event.block_count = pre_blocks;
            /* Upstream slices [num_pre + 1:], excluding the first new
             * boundary (the restored pre-loop input if aligned). */
            if (blocks > pre_blocks) {
                event.previous_block_start = pre_blocks + 1;
                event.previous_block_count = blocks - pre_blocks - 1;
            } else {
                event.previous_block_start = blocks;
            }
            if (!callback(context, &event))
                return 0;
            blocks = pre_blocks;
        }
        for (size_t i = cache->loop_start; i < cache->loop_end; ++i) {
            if (!visit_layer(cache, flags, callback, context, i, pass, &visit, &blocks))
                return 0;
        }
    }
    for (size_t i = cache->loop_end; i < cache->layers; ++i) {
        if (!visit_layer(cache, flags, callback, context, i, 0, &visit, &blocks))
            return 0;
    }
    event = (native_model_event){0};
    event.kind = NATIVE_MODEL_FINAL;
    event.visit = visit;
    event.block_count = blocks;
    return !!callback(context, &event);
}

struct native_model_plan {
    size_t layers, start, end, passes, slots, count, capacity;
    int shared;
    native_model_event events[];
};

static int record(void *context, const native_model_event *event)
{
    native_model_plan *plan = context;
    if (plan->count == plan->capacity) return 0;
    plan->events[plan->count++] = *event;
    return 1;
}

native_model_plan *native_model_plan_create(const inference_cache *cache,
    size_t requested_passes, const native_model_layer_schedule *flags)
{
    if (!cache) return NULL;
    size_t passes = requested_passes ? requested_passes : 1;
    if (passes == SIZE_MAX || cache->slot_count > SIZE_MAX - 1 - passes) return NULL;
    size_t count = cache->slot_count + passes + 1;
    if (count > (SIZE_MAX - sizeof(native_model_plan)) / sizeof(native_model_event))
        return NULL;
    native_model_plan *plan = calloc(1, sizeof(*plan) + count * sizeof(*plan->events));
    if (!plan) return NULL;
    plan->layers = cache->layers;
    plan->start = cache->loop_start;
    plan->end = cache->loop_end;
    plan->passes = passes;
    plan->slots = cache->slot_count;
    plan->shared = cache->shared_loop_kv;
    plan->capacity = count;
    if (!native_model_traverse(cache, requested_passes, flags, record, plan)) {
        free(plan);
        return NULL;
    }
    return plan;
}

void native_model_plan_free(native_model_plan *plan)
{
    free(plan);
}

int native_model_plan_replay(const native_model_plan *plan, const inference_cache *cache,
    size_t requested_passes, const native_model_layer_schedule *flags,
    native_model_visit_fn callback, void *context)
{
    if (!plan || !cache || !cache->slots || !flags || !callback ||
        plan->layers != cache->layers || plan->start != cache->loop_start ||
        plan->end != cache->loop_end || plan->slots != cache->slot_count ||
        plan->passes != (requested_passes ? requested_passes : 1) ||
        cache->loop_passes != (plan->start == plan->end ? 1 : plan->passes) ||
        plan->shared != cache->shared_loop_kv) return 0;
    /* Validate physical layer flags before issuing any callbacks. */
    for (size_t i = 0; i < plan->count; ++i) {
        const native_model_event *e = &plan->events[i];
        if (e->kind == NATIVE_MODEL_LAYER && !e->pass &&
            (e->flags.is_sliding != flags[e->layer].is_sliding ||
             e->flags.is_block_boundary != flags[e->layer].is_block_boundary)) return 0;
    }
    for (size_t i = 0; i < plan->count; ++i) {
        if (!callback(context, &plan->events[i])) return 0;
    }
    return 1;
}
