#include "native_inference_cache.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int fail_after = -1;
void *cache_test_calloc(size_t n, size_t size)
{
    if (fail_after == 0)
        return NULL;
    if (fail_after > 0)
        --fail_after;
    return calloc(n, size);
}

static void check_sliding(const sliding_kv_view *v, size_t end, size_t window)
{
    assert(v->start + v->len == end);
    assert(v->len >= (end < window ? end : window));
    const uint16_t *data = (const uint16_t *)v->data;
    for (size_t p = 0; p < 4; ++p)
        for (size_t t = 0; t < v->len; ++t)
            assert(data[p * v->capacity + t] == p * 1000 + v->start + t);
}

static void append_sliding(sliding_kv *s, size_t at, size_t n,
                           sliding_kv_view *v)
{
    uint16_t input[4 * 200];
    assert(n <= 200);
    for (size_t p = 0; p < 4; ++p)
        for (size_t t = 0; t < n; ++t)
            input[p * n + t] = (uint16_t)(p * 1000 + at + t);
    assert(sliding_kv_append(s, input, 4 * n * 2, n, 1, v) == KV_SLAB_OK);
    check_sliding(v, at + n, s->window);
}

static void sliding_test(void)
{
    sliding_kv a = {0}, b = {0};
    sliding_kv_view va, vb;
    assert(sliding_kv_init(&a, 2, 1, 128, 200) == KV_SLAB_OK);
    assert(sliding_kv_init(&b, 2, 1, 128, 200) == KV_SLAB_OK);
    for (size_t t = 0; t < 600; t += 200)
        append_sliding(&a, t, 200, &va);
    for (size_t t = 0; t < 600; ++t)
        append_sliding(&b, t, 1, &vb);
    assert(a.capacity <= 512 && b.capacity <= 512);
    for (size_t p = 0; p < 4; ++p)
        assert(!memcmp(va.data + (p * va.capacity + va.len - 128) * 2,
                       vb.data + (p * vb.capacity + vb.len - 128) * 2, 256));
    uint16_t transient[4 * 200] = {0};
    size_t start = a.start, len = a.len;
    unsigned char *data = a.data;
    fail_after = 0;
    assert(sliding_kv_append(&a, transient, sizeof(transient), 200, 0, &va) == KV_SLAB_NO_MEMORY);
    assert(a.data == data && a.start == start && a.len == len && va.data == data);
    assert(sliding_kv_append(&a, transient, sizeof(transient), 200, 1, &va) == KV_SLAB_NO_MEMORY);
    assert(a.data == data && a.start == start && a.len == len && va.data == data);
    fail_after = -1;
    assert(sliding_kv_append(&a, transient, sizeof(transient), 200, 0, &va) == KV_SLAB_OK);
    assert(a.data == data && a.start == start && a.len == len);
    assert(va.start + va.len == 800 && va.data != data);
    append_sliding(&a, 600, 200, &va);
    fail_after = 0;
    assert(sliding_kv_trim(&a) == KV_SLAB_NO_MEMORY);
    assert(a.data == va.data && a.start == va.start && a.len == va.len);
    fail_after = -1;
    assert(sliding_kv_trim(&a) == KV_SLAB_OK);
    assert(a.capacity == 384 && a.start == 672 && a.len == 128);
    assert(sliding_kv_append(&a, transient, sizeof(transient), 201, 1, &va) == KV_SLAB_LIMIT);
    assert(sliding_kv_append(&a, transient, sizeof(transient) - 1, 200, 1, &va) == KV_SLAB_INVALID);
    sliding_kv_reset(&a);
    append_sliding(&a, 0, 1, &va);
    assert(va.start == 0 && va.len == 1);
    sliding_kv_free(&a);
    sliding_kv_free(&b);
    assert(sliding_kv_init(&a, SIZE_MAX, 1, 128, 200) == KV_SLAB_LIMIT);
}

static void sliding_fp32_test(void)
{
    sliding_kv slot = {0};
    sliding_kv_view view;
    assert(sliding_kv_init_storage(&slot, 2, 1, 128, 200, KV_STORAGE_F32) == KV_SLAB_OK);
    float input[4 * 200];
    for (size_t at = 0; at < 800; at += 200) {
        for (size_t p = 0; p < 4; ++p)
            for (size_t t = 0; t < 200; ++t)
                input[p * 200 + t] = p * 1000 + at + t + 0.125f;
        assert(sliding_kv_append(&slot, input, sizeof(input), 200, 1, &view) == KV_SLAB_OK);
    }
    assert(sliding_kv_trim(&slot) == KV_SLAB_OK);
    assert(slot.start == 672 && slot.len == 128 && slot.capacity == 384);
    const float *data = (const float *)slot.data;
    for (size_t p = 0; p < 4; ++p)
        for (size_t t = 0; t < slot.len; ++t)
            assert(data[p * slot.capacity + t] == p * 1000 + slot.start + t + 0.125f);
    sliding_kv_free(&slot);
}

static void convolution_test(void)
{
    conv_history a = {0}, b = {0};
    conv_history_view va, vb;
    const float input[] = {1, 2, 3, 4, 11, 12, 13, 14};
    assert(conv_history_init(&a, 2, 1, 3, 4) == KV_SLAB_OK);
    assert(conv_history_init(&b, 2, 1, 3, 4) == KV_SLAB_OK);
    fail_after = 1;
    assert(conv_history_append(&a, input, sizeof(input), 4, 1, &va) == KV_SLAB_NO_MEMORY);
    assert(!a.history && !a.full);
    fail_after = -1;
    assert(conv_history_append(&a, input, sizeof(input), 4, 1, &va) == KV_SLAB_OK);
    const float expected[] = {0, 0, 1, 2, 3, 4, 0, 0, 11, 12, 13, 14};
    assert(va.tokens == 6 && !memcmp(va.data, expected, sizeof(expected)));
    for (size_t t = 0; t < 4; ++t) {
        float one[] = {input[t], input[t + 4]};
        assert(conv_history_append(&b, one, sizeof(one), 1, 1, &vb) == KV_SLAB_OK);
        assert(!memcmp(vb.data, expected + t, 3 * sizeof(float)));
        assert(!memcmp(vb.data + 3 * sizeof(float), expected + 6 + t, 3 * sizeof(float)));
    }
    assert(!memcmp(a.history, b.history, 4 * sizeof(float)));
    const float next[] = {5, 15};
    assert(conv_history_append(&a, next, sizeof(next), 1, 0, &va) == KV_SLAB_OK);
    assert(!memcmp(a.history, b.history, 4 * sizeof(float)));
    const float following[] = {6, 16};
    assert(conv_history_append(&a, following, sizeof(following), 1, 1, &va) == KV_SLAB_OK);
    const float overwritten[] = {3, 4, 6, 13, 14, 16};
    assert(!memcmp(va.data, overwritten, sizeof(overwritten)));
    conv_history_reset(&a);
    assert(conv_history_append(&a, next, sizeof(next), 1, 1, &va) == KV_SLAB_OK);
    const float reset[] = {0, 0, 5, 0, 0, 15};
    assert(!memcmp(va.data, reset, sizeof(reset)));
    conv_history_free(&a);
    conv_history_free(&b);
    assert(conv_history_init(&a, 2, 1, 1, 1) == KV_SLAB_OK);
    assert(conv_history_append(&a, next, sizeof(next), 1, 1, &va) == KV_SLAB_OK);
    assert(!a.history && va.tokens == 1 && !memcmp(va.data, next, sizeof(next)));
    conv_history_free(&a);
}

static void mapping_test(void)
{
    inference_cache a = {0}, b = {0};
    inference_cache_mapping m;
    fail_after = 0;
    assert(inference_cache_init(&a, 24, 6, 18, 3, 1) == KV_SLAB_NO_MEMORY);
    assert(!a.slots);
    fail_after = -1;
    assert(inference_cache_init(&a, 24, 6, 18, 3, 1) == KV_SLAB_OK);
    assert(inference_cache_init(&b, 24, 6, 18, 3, 0) == KV_SLAB_OK);
    assert(a.lineage && b.lineage && a.lineage != b.lineage);
    assert(a.slot_count == 48 && b.slot_count == 48 && a.slots != b.slots);
    for (size_t pass = 0; pass < 3; ++pass) {
        assert(inference_cache_map(&a, 7, pass, 0, &m) == KV_SLAB_OK);
        size_t own = pass ? 25 + (pass - 1) * 12 : 7;
        assert(m.conv_slot == own && m.kv_slot == 37 && m.kv_commit == (pass == 2));
        assert(inference_cache_map(&a, 7, pass, 1, &m) == KV_SLAB_OK);
        assert(m.conv_slot == own && m.kv_slot == own && m.kv_commit);
        assert(inference_cache_map(&b, 7, pass, 0, &m) == KV_SLAB_OK);
        assert(m.conv_slot == own && m.kv_slot == own && m.kv_commit);
    }
    assert(inference_cache_map(&a, 23, 0, 0, &m) == KV_SLAB_OK);
    assert(m.kv_slot == 23 && m.conv_slot == 23 && m.kv_commit);
    assert(inference_cache_map(&a, 23, 1, 0, &m) == KV_SLAB_INVALID);
    assert(m.kv_slot == 23);
    assert(kv_slab_init(&a.slots[37].global, 1, 1, 16) == KV_SLAB_OK);
    kv_slab_view v;
    uint16_t input[] = {1, 2};
    for (size_t pass = 0; pass < 3; ++pass) {
        assert(inference_cache_map(&a, 7, pass, 0, &m) == KV_SLAB_OK);
        kv_slab *s = &a.slots[m.kv_slot].global;
        input[0] = (uint16_t)(pass + 1);
        assert(kv_slab_append(s, input, sizeof(input), 1, m.kv_commit, &v) == KV_SLAB_OK);
        assert(s->len == (pass == 2 ? 1u : 0u));
    }
    assert(!b.slots[37].global.data);
    size_t cloned_bytes;
    uint64_t before_clone=b.lineage;
    assert(inference_cache_clone(&b,&a,SIZE_MAX,&cloned_bytes));
    assert(b.lineage && b.lineage!=a.lineage && b.lineage!=before_clone);
    uint64_t lineage = a.lineage;
    inference_cache_reset(&a);
    assert(a.lineage && a.lineage != lineage);
    assert(!a.slots[37].global.data && a.slot_count == 48);
    inference_cache_free(&a);
    inference_cache_free(&b);
}

static void undo_test(void)
{
    inference_cache cache = {0};
    assert(inference_cache_init(&cache, 1, 0, 0, 1, 0) == KV_SLAB_OK);
    inference_cache_slot *slot = cache.slots;
    assert(sliding_kv_init(&slot->sliding, 1, 1, 4, 1) == KV_SLAB_OK);
    assert(kv_slab_init(&slot->global, 1, 1, 300) == KV_SLAB_OK);
    assert(conv_history_init(&slot->conv[0], 1, 1, 2, 1) == KV_SLAB_OK);
    sliding_kv_view sliding;
    kv_slab_view global;
    conv_history_view conv;
    for (uint16_t i = 0; i < 256; ++i) {
        uint16_t input[] = {i, i};
        float x = i;
        assert(sliding_kv_append(&slot->sliding, input, sizeof(input), 1, 1, &sliding) == KV_SLAB_OK);
        assert(kv_slab_append(&slot->global, input, sizeof(input), 1, 1, &global) == KV_SLAB_OK);
        assert(conv_history_append(&slot->conv[0], &x, sizeof(x), 1, 1, &conv) == KV_SLAB_OK);
    }
    assert(slot->sliding.len == 256);
    uint16_t input[] = {256, 256};
    float x = 256;
    inference_cache_undo *undo = inference_cache_undo_begin(&cache);
    assert(undo);
    assert(sliding_kv_append(&slot->sliding, input, sizeof(input), 1, 1, &sliding) == KV_SLAB_OK);
    assert(kv_slab_append(&slot->global, input, sizeof(input), 1, 1, &global) == KV_SLAB_OK);
    assert(conv_history_append(&slot->conv[0], &x, sizeof(x), 1, 1, &conv) == KV_SLAB_OK);
    assert(slot->sliding.start == 252);
    uint64_t lineage = cache.lineage;
    inference_cache_undo_end(&cache, undo, 0);
    assert(cache.lineage && cache.lineage != lineage);
    assert(slot->sliding.start == 0 && slot->sliding.len == 256 && slot->global.len == 256);
    for (size_t i = 0; i < 256; ++i) {
        assert(((uint16_t *)slot->sliding.data)[i] == i);
        assert(((uint16_t *)slot->sliding.data)[256+i] == i);
        assert(((uint16_t *)slot->global.data)[i] == i);
    }
    assert(*(float *)slot->conv[0].history == 255);
    inference_cache_free(&cache);
}

static void prefix_growth_undo_test(void)
{
    inference_cache cache = {0};
    assert(inference_cache_init(&cache, 1, 0, 0, 1, 0) == KV_SLAB_OK);
    inference_cache_slot *slot = cache.slots;
    assert(sliding_kv_init(&slot->sliding, 2, 1, 256, 1) == KV_SLAB_OK);
    assert(kv_slab_init(&slot->global, 2, 1, 513) == KV_SLAB_OK);
    sliding_kv_view sliding;
    kv_slab_view global;
    const char *lazy = getenv("NATIVE_KV_LAZY_ALLOC");
    size_t first_cap = lazy && !strcmp(lazy, "1") ? 32 : 256;
    uint16_t input[4];
    for (size_t t = 0; t < first_cap; ++t) {
        append_sliding(&slot->sliding, t, 1, &sliding);
        for (size_t p = 0; p < 4; ++p)
            input[p] = (uint16_t)(p * 1000 + t);
        assert(kv_slab_append(&slot->global, input, sizeof(input), 1, 1, &global) == KV_SLAB_OK);
    }
    assert(sliding.capacity == first_cap && global.capacity == first_cap);
    inference_cache_undo *undo = inference_cache_undo_begin(&cache);
    assert(undo);
    append_sliding(&slot->sliding, first_cap, 1, &sliding);
    for (size_t p = 0; p < 4; ++p)
        input[p] = (uint16_t)(p * 1000 + first_cap);
    assert(kv_slab_append(&slot->global, input, sizeof(input), 1, 1, &global) == KV_SLAB_OK);
    assert(sliding.capacity == first_cap * 2 && global.capacity == first_cap * 2);
    inference_cache_undo_end(&cache, undo, 0);
    assert(slot->global.len == first_cap && slot->sliding.len == first_cap);
    assert(slot->sliding.start == 0);
    for (size_t p = 0; p < 4; ++p)
        for (size_t t = 0; t < first_cap; ++t) {
            assert(((uint16_t *)slot->sliding.data)[p * slot->sliding.capacity + t] == p * 1000 + t);
            assert(((uint16_t *)slot->global.data)[p * slot->global.capacity + t] == p * 1000 + t);
        }
    append_sliding(&slot->sliding, first_cap, 1, &sliding);
    assert(kv_slab_append(&slot->global, input, sizeof(input), 1, 1, &global) == KV_SLAB_OK);
    assert(global.len == first_cap + 1 && sliding.len == first_cap + 1);
    inference_cache_free(&cache);
}

static void chunk_undo_test(void)
{
    inference_cache cache = {0};
    assert(inference_cache_init(&cache, 1, 0, 0, 1, 0) == KV_SLAB_OK);
    inference_cache_slot *slot = cache.slots;
    assert(sliding_kv_init(&slot->sliding, 2, 1, 4, 4) == KV_SLAB_OK);
    assert(kv_slab_init(&slot->global, 1, 1, 600) == KV_SLAB_OK);
    assert(conv_history_init(&slot->conv[0], 1, 1, 3, 4) == KV_SLAB_OK);
    sliding_kv_view sliding;
    kv_slab_view global;
    conv_history_view conv;
    inference_cache_undo *empty = inference_cache_undo_begin_chunk(&cache, 4, SIZE_MAX);
    assert(empty);
    append_sliding(&slot->sliding, 0, 4, &sliding);
    inference_cache_undo_end(&cache, empty, 0);
    assert(!slot->sliding.data && !slot->sliding.capacity && !slot->sliding.len);
    for (size_t t = 0; t < 254; ++t)
        append_sliding(&slot->sliding, t, 1, &sliding);
    assert(slot->sliding.len == 254 && slot->sliding.capacity == 256);
    float prior[] = {1, 2};
    assert(conv_history_append(&slot->conv[0], prior, sizeof(prior), 2, 1, &conv) == KV_SLAB_OK);
    assert(!inference_cache_undo_begin_chunk(&cache, 4, 1));
    inference_cache_undo *undo = inference_cache_undo_begin_chunk(&cache, 4, SIZE_MAX);
    assert(undo);
    append_sliding(&slot->sliding, 254, 4, &sliding);
    assert(sliding.start == 250);
    uint16_t kv[8] = {0};
    assert(kv_slab_append(&slot->global, kv, sizeof(kv), 4, 1, &global) == KV_SLAB_OK);
    float next[] = {3, 4, 5, 6};
    assert(conv_history_append(&slot->conv[0], next, sizeof(next), 4, 1, &conv) == KV_SLAB_OK);
    inference_cache_undo_end(&cache, undo, 0);
    assert(slot->sliding.start == 0 && slot->sliding.len == 254);
    sliding = (sliding_kv_view){slot->sliding.data, slot->sliding.start,
        slot->sliding.len, slot->sliding.capacity};
    check_sliding(&sliding, 254, 4);
    assert(slot->global.len == 0);
    assert(!memcmp(slot->conv[0].history, prior, sizeof(prior)));
    assert(!slot->conv[0].full);
    append_sliding(&slot->sliding, 254, 1, &sliding);
    check_sliding(&sliding, 255, 4);
    inference_cache_free(&cache);
}

static void reusable_undo_test(void)
{
    inference_cache cache = {0};
    assert(inference_cache_init(&cache, 1, 0, 0, 1, 0) == KV_SLAB_OK);
    inference_cache_slot *slot = cache.slots;
    assert(sliding_kv_init(&slot->sliding, 2, 1, 4, 1) == KV_SLAB_OK);
    assert(conv_history_init(&slot->conv[0], 1, 1, 2, 1) == KV_SLAB_OK);
    sliding_kv_view sliding;
    conv_history_view conv;
    inference_cache_undo *scratch = NULL;
    for (size_t t = 0; t < 260; ++t) {
        float value = (float)t;
        assert(inference_cache_undo_refresh(&cache, &scratch, 16384));
        inference_cache_undo *same = scratch;
        append_sliding(&slot->sliding, t, 1, &sliding);
        assert(conv_history_append(&slot->conv[0], &value, sizeof(value), 1, 1, &conv) == KV_SLAB_OK);
        inference_cache_undo_finish(&cache, scratch, 0);
        assert(slot->sliding.start + slot->sliding.len == t);
        if (t) assert(*(float *)slot->conv[0].history == (float)(t - 1));
        else assert(!slot->conv[0].history);
        assert(inference_cache_undo_refresh(&cache, &scratch, 16384) && scratch == same);
        append_sliding(&slot->sliding, t, 1, &sliding);
        assert(conv_history_append(&slot->conv[0], &value, sizeof(value), 1, 1, &conv) == KV_SLAB_OK);
        inference_cache_undo_finish(&cache, scratch, 1);
        check_sliding(&sliding, t + 1, 4);
    }
    assert(!inference_cache_undo_refresh(&cache, &scratch, 1) && !scratch);
    assert(inference_cache_undo_refresh(&cache, &scratch, 16384));
    inference_cache_undo_finish(&cache, scratch, 1);
    inference_cache_undo_end(NULL, scratch, 1);
    inference_cache_free(&cache);
}

int main(void)
{
    sliding_test();
    sliding_fp32_test();
    convolution_test();
    mapping_test();
    undo_test();
    prefix_growth_undo_test();
    chunk_undo_test();
    reusable_undo_test();
    return 0;
}
