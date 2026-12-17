#include "kv_slab.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int fail_alloc;

/* The test build substitutes this only in kv_slab.c. */
void *kv_test_calloc(size_t count, size_t width)
{
    if (fail_alloc)
        return NULL;
    return calloc(count, width);
}

enum { PLANES = 4, DIM = 3, LIMIT = 513 };

static void fill(uint16_t *input, size_t tokens, size_t start, int transient)
{
    for (size_t p = 0; p < PLANES; ++p)
        for (size_t t = 0; t < tokens; ++t)
            for (size_t d = 0; d < DIM; ++d)
                input[(p * tokens + t) * DIM + d] =
                    (uint16_t)(p * 2048 + (start + t) * DIM + d +
                               transient * 16384);
}

static void check(kv_slab_view view, size_t committed)
{
    const uint16_t *data = (const uint16_t *)view.data;
    for (size_t p = 0; p < PLANES; ++p)
        for (size_t t = 0; t < view.len; ++t)
            for (size_t d = 0; d < DIM; ++d)
                assert(data[(p * view.capacity + t) * DIM + d] ==
                       p * 2048 + t * DIM + d +
                       (t >= committed ? 16384 : 0));
}

static void unchanged(kv_slab slot, kv_slab before,
                      kv_slab_view view, kv_slab_view old_view,
                      const void *snapshot)
{
    assert(slot.data == before.data && slot.len == before.len &&
           slot.capacity == before.capacity && slot.heads == before.heads &&
           slot.head_dim == before.head_dim && slot.max_tokens == before.max_tokens);
    assert(view.data == old_view.data && view.len == old_view.len &&
           view.capacity == old_view.capacity);
    if (slot.capacity)
        assert(!memcmp(slot.data, snapshot, PLANES * slot.capacity * DIM * 2));
}

int main(void)
{
    kv_slab slot = {0}, before;
    kv_slab_view view = {0}, old_view;
    uint16_t input[PLANES * LIMIT * DIM];
    unsigned char snapshot[sizeof(input)];
    size_t bytes_per_token = PLANES * DIM * 2;

    const char *lazy = getenv("NATIVE_KV_LAZY_ALLOC");
    if (lazy && !strcmp(lazy, "1")) {
        assert(kv_slab_init(&slot, 2, DIM, LIMIT) == KV_SLAB_OK);
        for (size_t t = 0; t < 257; ++t) {
            fill(input, 1, t, 0);
            assert(kv_slab_append(&slot, input, bytes_per_token, 1, 1,
                                  &view) == KV_SLAB_OK);
            size_t expected = t < 32 ? 32 : t < 64 ? 64 :
                              t < 128 ? 128 : t < 256 ? 256 : 512;
            assert(view.capacity == expected);
            check(view, slot.len);
        }
        kv_slab_free(&slot);
    }

    assert(kv_slab_init(&slot, SIZE_MAX, 3, LIMIT) == KV_SLAB_LIMIT);
    assert(kv_slab_init(&slot, 2, 0, LIMIT) == KV_SLAB_INVALID);
    assert(kv_slab_init(&slot, 2, DIM, LIMIT) == KV_SLAB_OK);
    assert(kv_slab_init(&slot, 2, DIM, LIMIT) == KV_SLAB_INVALID);

    before = slot;
    old_view = view;
    fail_alloc = 1;
    fill(input, 255, 0, 0);
    assert(kv_slab_append(&slot, input, 255 * bytes_per_token, 255, 1,
                          &view) == KV_SLAB_NO_MEMORY);
    unchanged(slot, before, view, old_view, snapshot);
    fail_alloc = 0;
    assert(kv_slab_append(&slot, input, 255 * bytes_per_token, 255, 1,
                          &view) == KV_SLAB_OK);
    assert(slot.len == 255 && view.len == 255 && view.capacity == 256);
    check(view, slot.len);

    fill(input, 1, 255, 1);
    assert(kv_slab_append(&slot, input, bytes_per_token, 1, 0,
                          &view) == KV_SLAB_OK);
    assert(slot.len == 255 && view.len == 256 && view.capacity == 256);
    check(view, slot.len);
    before = slot;
    old_view = view;
    memcpy(snapshot, slot.data, bytes_per_token * slot.capacity);
    fail_alloc = 1;
    fill(input, 2, 255, 1);
    assert(kv_slab_append(&slot, input, 2 * bytes_per_token, 2, 0,
                          &view) == KV_SLAB_NO_MEMORY);
    unchanged(slot, before, view, old_view, snapshot);
    assert(kv_slab_append(&slot, input, 1, 2, 0, &view) == KV_SLAB_INVALID);
    unchanged(slot, before, view, old_view, snapshot);
    assert(kv_slab_append(&slot, input, 0, SIZE_MAX, 1, &view) == KV_SLAB_LIMIT);
    unchanged(slot, before, view, old_view, snapshot);
    fail_alloc = 0;

    assert(kv_slab_append(&slot, input, 2 * bytes_per_token, 2, 0,
                          &view) == KV_SLAB_OK);
    assert(slot.len == 255 && view.len == 257 && view.capacity == 512);
    check(view, slot.len);
    for (size_t t = 255; t < LIMIT; ++t) {
        fill(input, 1, t, 0);
        assert(kv_slab_append(&slot, input, bytes_per_token, 1, 1,
                              &view) == KV_SLAB_OK);
        assert(slot.len == t + 1 && view.len == t + 1);
        assert(view.capacity == (t == 512 ? LIMIT : 512));
        check(view, slot.len);
    }
    before = slot;
    old_view = view;
    memcpy(snapshot, slot.data, sizeof(snapshot));
    assert(kv_slab_append(&slot, input, bytes_per_token, 1, 1,
                          &view) == KV_SLAB_LIMIT);
    unchanged(slot, before, view, old_view, snapshot);

    kv_slab_free(&slot);
    assert(!slot.data && !slot.max_tokens && !slot.len && !slot.capacity);
    kv_slab_free(&slot);
    assert(kv_slab_init(&slot, 2, DIM, LIMIT) == KV_SLAB_OK);
    fill(input, LIMIT, 0, 0);
    assert(kv_slab_append(&slot, input, sizeof(input), LIMIT, 1,
                          &view) == KV_SLAB_OK);
    assert(view.len == LIMIT && view.capacity == LIMIT);
    assert(!memcmp(view.data, snapshot, sizeof(snapshot)));
    kv_slab_free(&slot);
    return 0;
}
