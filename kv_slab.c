#include "kv_slab.h"
#include "array_layout.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

size_t kv_storage_row_bytes(kv_storage storage, size_t head_dim)
{
    if (!head_dim)
        return 0;
    if (storage == KV_STORAGE_I8)
        return head_dim <= SIZE_MAX - sizeof(float) ? head_dim + sizeof(float) : 0;
    if (storage != KV_STORAGE_F16 && storage != KV_STORAGE_F32)
        return 0;
    return head_dim <= SIZE_MAX / storage ? head_dim * storage : 0;
}

size_t kv_slab_growth_capacity(size_t need, size_t limit)
{
    const char *lazy = getenv("NATIVE_KV_LAZY_ALLOC");
    size_t quantum = 256;
    if (lazy && !strcmp(lazy, "1") && need <= 128) {
        quantum = 32;
        while (quantum < need)
            quantum *= 2;
    }
    size_t extra = (quantum - need % quantum) % quantum;
    if (extra > limit - need)
        extra = limit - need;
    return need + extra;
}

kv_slab_status kv_slab_init(kv_slab *slot, size_t heads, size_t head_dim,
                            size_t max_tokens)
{
    return kv_slab_init_storage(slot, heads, head_dim, max_tokens, KV_STORAGE_F16);
}

kv_slab_status kv_slab_init_storage(kv_slab *slot, size_t heads, size_t head_dim,
                                    size_t max_tokens, kv_storage storage)
{
    size_t row = kv_storage_row_bytes(storage, head_dim);
    size_t shape[] = {2, heads, max_tokens};
    size_t strides[3], bytes;
    if (!slot || slot->data || slot->max_tokens ||
        !heads || !head_dim || !max_tokens ||
        (storage != KV_STORAGE_F16 && storage != KV_STORAGE_F32 && storage != KV_STORAGE_I8))
        return KV_SLAB_INVALID;
    if (!row || array_layout_contiguous(3, shape, row, ARRAY_LAYOUT_C,
                                strides, &bytes) != ARRAY_LAYOUT_OK)
        return KV_SLAB_LIMIT;
    *slot = (kv_slab){.heads = heads, .head_dim = head_dim,
                      .max_tokens = max_tokens, .storage = storage};
    return KV_SLAB_OK;
}

kv_slab_status kv_slab_append(kv_slab *slot, const void *src,
                              size_t src_bytes, size_t tokens, int commit,
                              kv_slab_view *view)
{
    size_t need, capacity, row_bytes, planes, plane;
    unsigned char *data;
    const unsigned char *input = src;

    if (!slot || !slot->max_tokens || !src || !tokens || !view ||
        (commit != 0 && commit != 1))
        return KV_SLAB_INVALID;
    if (tokens > slot->max_tokens - slot->len)
        return KV_SLAB_LIMIT;
    row_bytes = kv_storage_row_bytes(slot->storage, slot->head_dim);
    planes = 2 * slot->heads;
    if (src_bytes != planes * tokens * row_bytes)
        return KV_SLAB_INVALID;

    need = slot->len + tokens;
    capacity = slot->capacity;
    data = slot->data;
    if (need > capacity) {
        capacity = kv_slab_growth_capacity(need, slot->max_tokens);
        data = calloc(planes * capacity, row_bytes);
        if (!data)
            return KV_SLAB_NO_MEMORY;
        if (slot->len) {
            for (plane = 0; plane < planes; ++plane)
                memcpy(data + plane * capacity * row_bytes,
                       slot->data + plane * slot->capacity * row_bytes,
                       slot->len * row_bytes);
        }
    }
    for (plane = 0; plane < planes; ++plane)
        memcpy(data + (plane * capacity + slot->len) * row_bytes,
               input + plane * tokens * row_bytes, tokens * row_bytes);

    if (data != slot->data) {
        free(slot->data);
        slot->data = data;
        slot->capacity = capacity;
    }
    if (commit)
        slot->len = need;
    *view = (kv_slab_view){data, need, capacity};
    return KV_SLAB_OK;
}

void kv_slab_free(kv_slab *slot)
{
    if (slot) {
        free(slot->data);
        *slot = (kv_slab){0};
    }
}
