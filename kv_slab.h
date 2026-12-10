#ifndef KV_SLAB_H
#define KV_SLAB_H

#include <stddef.h>

typedef enum {
    KV_SLAB_OK,
    KV_SLAB_INVALID,
    KV_SLAB_LIMIT,
    KV_SLAB_NO_MEMORY
} kv_slab_status;

typedef enum {
    KV_STORAGE_I8 = 1, /* One signed byte per value plus FP32 max per head/token. */
    KV_STORAGE_F16 = 2,
    KV_STORAGE_F32 = 4
} kv_storage;

/* Packed bytes per head/token row, or zero for invalid/overflowing shapes.
 * I8 rows are [native float max_abs][head_dim signed bytes]. */
size_t kv_storage_row_bytes(kv_storage storage, size_t head_dim);

/* Owned CPU-only global slot. Initialize to zero before init;
 * do not copy the owning struct or modify its fields directly. */
typedef struct {
    unsigned char *data;
    size_t heads, head_dim, max_tokens;
    size_t len, capacity;
    kv_storage storage;
} kv_slab;

typedef struct {
    const unsigned char *data;
    size_t len, capacity;
} kv_slab_view;

/* Capacity rounding for growing host slabs. With NATIVE_KV_LAZY_ALLOC=1,
 * small prefixes grow through 32, 64 and 128 tokens before returning to
 * the normal 256-token granularity. Call with 0 < need <= limit. */
size_t kv_slab_growth_capacity(size_t need, size_t limit);

/* Configure an empty slot with a hard token limit. A valid configuration
 * guarantees that its maximum slab byte size fits in size_t. */
kv_slab_status kv_slab_init(kv_slab *slot, size_t heads, size_t head_dim,
                            size_t max_tokens);

/* Opt-in storage; kv_slab_init defaults to FP16. */
kv_slab_status kv_slab_init_storage(kv_slab *slot, size_t heads, size_t head_dim,
                                    size_t max_tokens, kv_storage storage);

/* Append packed native bytes in the configured storage format in C order [2, heads, tokens, packed row].
 * Capacity grows in 256-token increments by default, capped at max_tokens.
 * commit=0 writes a transient tail without advancing slot->len;
 * the next append overwrites it. The returned view includes the tail.
 *
 * Source must contain exactly src_bytes and not alias the slab, slot or
 * view. View must be separate writable storage; it remains unchanged on
 * failure, as do the slot and all its bytes. Views are borrowed until the
 * next successful append or free. Global absolute start is always zero.
 * Use from one thread at a time.
 */
kv_slab_status kv_slab_append(kv_slab *slot, const void *src,
                              size_t src_bytes, size_t tokens, int commit,
                              kv_slab_view *view);

/* Release owned storage and return to the zero-initialized state. */
void kv_slab_free(kv_slab *slot);

#endif
