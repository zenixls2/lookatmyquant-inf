#include "native_inference_cache.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>


/* C99-compatible compiler atomics: unique across concurrently opened sessions.
 * Exhaustion permanently disables trusted reuse instead of recycling IDs. */
static uint64_t next_lineage(void)
{
    static uint64_t counter = 1;
    uint64_t n = __atomic_load_n(&counter, __ATOMIC_RELAXED);
    while (n && !__atomic_compare_exchange_n(&counter, &n,
            n == UINT64_MAX ? 0 : n + 1, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return n;
}

static size_t rounded_capacity(size_t tokens)
{
    return (tokens + 255) / 256 * 256;
}

kv_slab_status sliding_kv_init(sliding_kv *slot, size_t heads, size_t head_dim,
                              size_t window, size_t max_chunk)
{
    return sliding_kv_init_storage(slot, heads, head_dim, window, max_chunk, KV_STORAGE_F16);
}

kv_slab_status sliding_kv_init_storage(sliding_kv *slot, size_t heads, size_t head_dim,
                                      size_t window, size_t max_chunk, kv_storage storage)
{
    if (!slot || slot->window || !heads || !head_dim || !window || !max_chunk ||
        (storage != KV_STORAGE_F16 && storage != KV_STORAGE_F32 && storage != KV_STORAGE_I8))
        return KV_SLAB_INVALID;
    size_t row = kv_storage_row_bytes(storage, head_dim);
    if (window > SIZE_MAX - 256 || max_chunk > SIZE_MAX - 255 - window ||
        heads > SIZE_MAX / 2 || !row ||
        2 * heads > SIZE_MAX / row)
        return KV_SLAB_LIMIT;
    size_t cap = rounded_capacity(window + max_chunk);
    if (cap > SIZE_MAX / (2 * heads * row))
        return KV_SLAB_LIMIT;
    *slot = (sliding_kv){.heads = heads, .head_dim = head_dim,
                        .window = window, .max_chunk = max_chunk, .storage = storage};
    return KV_SLAB_OK;
}

static void copy_sliding(const sliding_kv *slot, unsigned char *data,
                         size_t cap, size_t shift, size_t keep)
{
    size_t row = kv_storage_row_bytes(slot->storage, slot->head_dim);
    for (size_t p = 0; p < 2 * slot->heads && keep; ++p)
        memcpy(data + p * cap * row,
               slot->data + (p * slot->capacity + shift) * row, keep * row);
}

kv_slab_status sliding_kv_append(sliding_kv *slot, const void *src,
                                size_t src_bytes, size_t tokens, int commit,
                                sliding_kv_view *view)
{
    if (!slot || !slot->window || !src || !tokens || !view ||
        (commit != 0 && commit != 1))
        return KV_SLAB_INVALID;
    if (tokens > slot->max_chunk || tokens > SIZE_MAX - slot->start - slot->len)
        return KV_SLAB_LIMIT;
    size_t row = kv_storage_row_bytes(slot->storage, slot->head_dim), planes = 2 * slot->heads;
    if (src_bytes != planes * tokens * row)
        return KV_SLAB_INVALID;
    size_t keep = slot->len, cap = slot->capacity;
    if (tokens > cap - keep && keep > slot->window)
        keep = slot->window;
    size_t shift = slot->len - keep, need = keep + tokens;
    if (need > cap) {
        /* Keep the established compaction cadence for small windows. Large
         * windows can use smaller prefix allocations without eviction. */
        cap = slot->window >= 256
            ? kv_slab_growth_capacity(need, rounded_capacity(slot->window + slot->max_chunk))
            : rounded_capacity(need);
    }
    unsigned char *data = slot->data;
    if (!commit || shift || cap != slot->capacity) {
        data = calloc(planes * cap, row);
        if (!data)
            return KV_SLAB_NO_MEMORY;
        copy_sliding(slot, data, cap, shift, keep);
    }
    const unsigned char *input = src;
    for (size_t p = 0; p < planes; ++p)
        memcpy(data + (p * cap + keep) * row, input + p * tokens * row,
               tokens * row);
    free(slot->transient);
    slot->transient = NULL;
    size_t start = slot->start + shift;
    if (commit) {
        if (data != slot->data)
            free(slot->data);
        slot->data = data;
        slot->start = start;
        slot->len = need;
        slot->capacity = cap;
    } else {
        slot->transient = data;
    }
    *view = (sliding_kv_view){data, start, need, cap};
    return KV_SLAB_OK;
}

kv_slab_status sliding_kv_trim(sliding_kv *slot)
{
    if (!slot || !slot->window)
        return KV_SLAB_INVALID;
    size_t cap = slot->window + 256;
    if (slot->capacity > cap && slot->len >= slot->window) {
        size_t shift = slot->len - slot->window;
        unsigned char *data = calloc(2 * slot->heads * cap, kv_storage_row_bytes(slot->storage, slot->head_dim));
        if (!data)
            return KV_SLAB_NO_MEMORY;
        copy_sliding(slot, data, cap, shift, slot->window);
        free(slot->data);
        slot->data = data;
        slot->capacity = cap;
        slot->start += shift;
        slot->len = slot->window;
    }
    free(slot->transient);
    slot->transient = NULL;
    return KV_SLAB_OK;
}

void sliding_kv_reset(sliding_kv *slot)
{
    if (slot) {
        free(slot->data);
        free(slot->transient);
        slot->data = slot->transient = NULL;
        slot->start = slot->len = slot->capacity = 0;
    }
}

void sliding_kv_free(sliding_kv *slot)
{
    if (slot) {
        sliding_kv_reset(slot);
        *slot = (sliding_kv){0};
    }
}

kv_slab_status conv_history_init(conv_history *slot, size_t batch,
                                size_t channels, size_t kernel, size_t max_chunk)
{
    if (!slot || slot->kernel || !batch || !channels || !kernel || !max_chunk)
        return KV_SLAB_INVALID;
    if (channels > SIZE_MAX / 4 || batch > SIZE_MAX / (channels * 4) ||
        max_chunk > SIZE_MAX - (kernel - 1) ||
        kernel - 1 + max_chunk > SIZE_MAX / (batch * channels * 4))
        return KV_SLAB_LIMIT;
    *slot = (conv_history){.batch = batch, .channels = channels,
                           .kernel = kernel, .max_chunk = max_chunk};
    return KV_SLAB_OK;
}

kv_slab_status conv_history_append(conv_history *slot, const void *src,
                                  size_t src_bytes, size_t tokens, int commit,
                                  conv_history_view *view)
{
    if (!slot || !slot->kernel || !src || !tokens || !view ||
        (commit != 0 && commit != 1))
        return KV_SLAB_INVALID;
    if (tokens > slot->max_chunk)
        return KV_SLAB_LIMIT;
    size_t row = slot->channels * 4, prior = slot->kernel - 1;
    size_t total = prior + tokens;
    if (src_bytes != slot->batch * tokens * row)
        return KV_SLAB_INVALID;
    unsigned char *full = calloc(slot->batch * total, row);
    if (!full)
        return KV_SLAB_NO_MEMORY;
    unsigned char *history = slot->history;
    if (commit && prior && !history) {
        history = calloc(slot->batch * prior, row);
        if (!history) {
            free(full);
            return KV_SLAB_NO_MEMORY;
        }
    }
    const unsigned char *input = src;
    for (size_t b = 0; b < slot->batch; ++b) {
        unsigned char *dst = full + b * total * row;
        if (slot->history)
            memcpy(dst, slot->history + b * prior * row, prior * row);
        memcpy(dst + prior * row, input + b * tokens * row, tokens * row);
        if (commit && prior)
            memcpy(history + b * prior * row, dst + tokens * row, prior * row);
    }
    free(slot->full);
    slot->full = full;
    slot->history = history;
    *view = (conv_history_view){full, total};
    return KV_SLAB_OK;
}

void conv_history_reset(conv_history *slot)
{
    if (slot) {
        free(slot->history);
        free(slot->full);
        slot->history = slot->full = NULL;
    }
}

void conv_history_free(conv_history *slot)
{
    if (slot) {
        conv_history_reset(slot);
        *slot = (conv_history){0};
    }
}

kv_slab_status inference_cache_init(inference_cache *cache, size_t layers,
                                    size_t loop_start, size_t loop_end,
                                    size_t loop_passes, int shared_loop_kv)
{
    if (!cache || cache->slots || !layers || !loop_passes ||
        loop_start > loop_end || loop_end > layers ||
        (loop_passes > 1 && loop_start == loop_end) ||
        (shared_loop_kv != 0 && shared_loop_kv != 1))
        return KV_SLAB_INVALID;
    size_t width = loop_end - loop_start;
    if (width && loop_passes - 1 > (SIZE_MAX - layers) / width)
        return KV_SLAB_LIMIT;
    size_t count = layers + (loop_passes - 1) * width;
    if (count > SIZE_MAX / sizeof(inference_cache_slot))
        return KV_SLAB_LIMIT;
    inference_cache_slot *slots = calloc(count, sizeof(*slots));
    if (!slots)
        return KV_SLAB_NO_MEMORY;
    *cache = (inference_cache){slots, layers, loop_start, loop_end,
                              loop_passes, count, shared_loop_kv, next_lineage()};
    return KV_SLAB_OK;
}

kv_slab_status inference_cache_map(const inference_cache *cache, size_t layer,
                                   size_t pass, int is_sliding,
                                   inference_cache_mapping *mapping)
{
    if (!cache || !cache->slots || !mapping || layer >= cache->layers ||
        pass >= cache->loop_passes || (is_sliding != 0 && is_sliding != 1))
        return KV_SLAB_INVALID;
    int in_loop = layer >= cache->loop_start && layer < cache->loop_end;
    if (!in_loop && pass)
        return KV_SLAB_INVALID;
    size_t width = cache->loop_end - cache->loop_start;
    size_t slot = pass ? cache->layers + (pass - 1) * width +
                         layer - cache->loop_start : layer;
    size_t kv = slot;
    int commit = 1;
    if (in_loop && !is_sliding && cache->shared_loop_kv &&
        pass + 1 < cache->loop_passes) {
        kv = cache->layers + (cache->loop_passes - 2) * width +
             layer - cache->loop_start;
        commit = 0;
    }
    *mapping = (inference_cache_mapping){slot, kv, commit};
    return KV_SLAB_OK;
}

void inference_cache_reset(inference_cache *cache)
{
    if (!cache || !cache->slots)
        return;
    cache->lineage = next_lineage();
    for (size_t i = 0; i < cache->slot_count; ++i) {
        inference_cache_slot *slot = &cache->slots[i];
        kv_slab_free(&slot->global);
        sliding_kv_free(&slot->sliding);
        for (size_t c = 0; c < 4; ++c)
            conv_history_free(&slot->conv[c]);
    }
}

void inference_cache_free(inference_cache *cache)
{
    if (cache) {
        inference_cache_reset(cache);
        free(cache->slots);
        *cache = (inference_cache){0};
    }
}

struct undo_slot {
    size_t global_len, sliding_start, sliding_len, sliding_capacity;
    unsigned char *sliding_data, *history[4];
    size_t sliding_bytes, history_capacity[4];
    int sliding_saved, history_saved[4];
};

struct inference_cache_undo {
    size_t count;
    struct undo_slot slots[];
};

static size_t history_bytes(const conv_history *conv)
{
    return conv->kernel ? conv->batch * (conv->kernel - 1) * conv->channels * 4 : 0;
}

void inference_cache_undo_finish(inference_cache *cache, inference_cache_undo *undo,
                             int commit)
{
    if (!undo) return;
    if (!commit) cache->lineage = next_lineage();
    for (size_t i = 0; i < undo->count; ++i) {
        struct undo_slot *saved = &undo->slots[i];
        if (!commit) {
            inference_cache_slot *slot = &cache->slots[i];
            slot->global.len = saved->global_len;
            sliding_kv *s = &slot->sliding;
            if (saved->sliding_saved) {
                free(s->data);
                s->data = saved->sliding_data;
                saved->sliding_data = NULL;
                saved->sliding_bytes = 0;
                s->capacity = saved->sliding_capacity;
            } else if (!saved->sliding_capacity) {
                free(s->data);
                s->data = NULL;
                s->capacity = 0;
            }
            s->start = saved->sliding_start;
            s->len = saved->sliding_len;
            free(s->transient);
            s->transient = NULL;
            for (size_t c = 0; c < 4; ++c) {
                conv_history *conv = &slot->conv[c];
                free(conv->full);
                conv->full = NULL;
                if (!saved->history_saved[c]) {
                    free(conv->history);
                    conv->history = NULL;
                } else if (conv->history) {
                    memcpy(conv->history, saved->history[c], history_bytes(conv));
                } else {
                    conv->history = saved->history[c];
                    saved->history[c] = NULL;
                    saved->history_capacity[c] = 0;
                }
            }
        }
    }
}

void inference_cache_undo_end(inference_cache *cache, inference_cache_undo *undo,
                             int commit)
{
    if (!undo) return;
    inference_cache_undo_finish(cache, undo, commit);
    for (size_t i = 0; i < undo->count; ++i) {
        free(undo->slots[i].sliding_data);
        for (size_t c = 0; c < 4; ++c) free(undo->slots[i].history[c]);
    }
    free(undo);
}

static int charge(size_t *total, size_t bytes, size_t limit)
{
    if (bytes > limit - *total) return 0;
    *total += bytes;
    return 1;
}

static int retain_copy(unsigned char **buffer, size_t *capacity,
    const void *source, size_t bytes, size_t *total, size_t limit)
{
    if (bytes > *capacity) {
        if (!charge(total, bytes, limit)) return 0;
        unsigned char *replacement = realloc(*buffer, bytes);
        if (!replacement) return 0;
        *buffer = replacement;
        *capacity = bytes;
    } else if (!charge(total, *capacity, limit)) return 0;
    if (bytes) memcpy(*buffer, source, bytes);
    return 1;
}

static int refresh_undo(const inference_cache *cache, size_t tokens,
    size_t limit, inference_cache_undo **scratch)
{
    inference_cache_undo *undo = *scratch;
    if (!cache || !cache->slots || !tokens ||
        cache->slot_count > (SIZE_MAX - sizeof(inference_cache_undo)) / sizeof(struct undo_slot))
        goto fail;
    size_t total = sizeof(inference_cache_undo) +
        cache->slot_count * sizeof(struct undo_slot);
    if (total > limit) goto fail;
    if (undo && undo->count != cache->slot_count) {
        inference_cache_undo_end(NULL, undo, 1);
        undo = NULL;
    }
    if (!undo) undo = calloc(1, total);
    if (!undo) goto fail;
    undo->count = cache->slot_count;
    for (size_t i = 0; i < undo->count; ++i) {
        const inference_cache_slot *slot = &cache->slots[i];
        struct undo_slot *saved = &undo->slots[i];
        const sliding_kv *s = &slot->sliding;
        saved->global_len = slot->global.len;
        saved->sliding_start = s->start;
        saved->sliding_len = s->len;
        saved->sliding_capacity = s->capacity;
        /* Both eviction and growth change future compaction boundaries. */
        saved->sliding_saved = s->capacity && tokens > s->capacity - s->len;
        size_t bytes = saved->sliding_saved ?
            2 * s->heads * s->capacity * kv_storage_row_bytes(s->storage, s->head_dim) : 0;
        /* Sliding backups transfer ownership on rollback, so their allocation
         * must exactly match the original slab's capacity. */
        if (bytes && saved->sliding_bytes != bytes) {
            free(saved->sliding_data);
            saved->sliding_data = NULL;
            saved->sliding_bytes = 0;
        }
        if (!retain_copy(&saved->sliding_data, &saved->sliding_bytes,
                s->data, bytes, &total, limit)) goto fail;
        for (size_t c = 0; c < 4; ++c) {
            const conv_history *conv = &slot->conv[c];
            saved->history_saved[c] = conv->history != NULL;
            if (!retain_copy(&saved->history[c], &saved->history_capacity[c],
                    conv->history, conv->history ? history_bytes(conv) : 0,
                    &total, limit)) goto fail;
        }
    }
    *scratch = undo;
    return 1;
fail:
    inference_cache_undo_end(NULL, undo, 1);
    *scratch = NULL;
    return 0;
}

int inference_cache_undo_refresh(const inference_cache *cache,
    inference_cache_undo **scratch, size_t limit)
{
    return scratch && refresh_undo(cache, 1, limit, scratch);
}

inference_cache_undo *inference_cache_undo_begin_chunk(
    const inference_cache *cache, size_t tokens, size_t limit)
{
    inference_cache_undo *undo = NULL;
    return refresh_undo(cache, tokens, limit, &undo) ? undo : NULL;
}

inference_cache_undo *inference_cache_undo_begin(const inference_cache *cache)
{
    return inference_cache_undo_begin_chunk(cache, 1, SIZE_MAX);
}

int inference_cache_clone(inference_cache *dst, const inference_cache *src,
    size_t limit, size_t *bytes)
{
    if (!dst || dst == src || !src || !src->slots || !bytes) return 0;
    size_t total = 0;
    if (!charge(&total, src->slot_count * sizeof(*src->slots), limit)) return 0;
    for (size_t i=0; i<src->slot_count; ++i) {
        const inference_cache_slot *s=&src->slots[i];
        if (!charge(&total, 2*s->global.heads*kv_storage_row_bytes(s->global.storage,s->global.head_dim)*s->global.capacity, limit) ||
            !charge(&total, 2*s->sliding.heads*kv_storage_row_bytes(s->sliding.storage,s->sliding.head_dim)*s->sliding.capacity, limit)) return 0;
        for (size_t j=0; j<4; ++j)
            if (s->conv[j].history && !charge(&total, history_bytes(&s->conv[j]), limit)) return 0;
    }
    inference_cache copy = {0};
    if (inference_cache_init(&copy,src->layers,src->loop_start,src->loop_end,
        src->loop_passes,src->shared_loop_kv) != KV_SLAB_OK) return 0;
    for (size_t i=0; i<src->slot_count; ++i) {
        const inference_cache_slot *s=&src->slots[i];
        inference_cache_slot *d=&copy.slots[i];
        d->global=s->global; d->global.data=NULL;
        d->sliding=s->sliding; d->sliding.data=d->sliding.transient=NULL;
        if (s->global.capacity) {
            size_t row=kv_storage_row_bytes(s->global.storage,s->global.head_dim);
            d->global.data=calloc(2*s->global.heads*s->global.capacity,row);
            if (!d->global.data) goto fail;
            for (size_t p=0; p<2*s->global.heads && s->global.len; ++p)
                memcpy(d->global.data+p*s->global.capacity*row,
                    s->global.data+p*s->global.capacity*row,s->global.len*row);
        }
        if (s->sliding.capacity) {
            size_t row=kv_storage_row_bytes(s->sliding.storage,s->sliding.head_dim);
            d->sliding.data=calloc(2*s->sliding.heads*s->sliding.capacity,row);
            if (!d->sliding.data) goto fail;
            copy_sliding(&s->sliding,d->sliding.data,s->sliding.capacity,0,s->sliding.len);
        }
        for (size_t j=0; j<4; ++j) {
            d->conv[j]=s->conv[j]; d->conv[j].history=d->conv[j].full=NULL;
            if (s->conv[j].history) {
                size_t n=history_bytes(&s->conv[j]);
                d->conv[j].history=malloc(n);
                if (!d->conv[j].history) goto fail;
                memcpy(d->conv[j].history,s->conv[j].history,n);
            }
        }
    }
    inference_cache_free(dst);
    *dst=copy;
    *bytes=total;
    return 1;
fail:
    inference_cache_free(&copy);
    return 0;
}
