#include "steering_overlay_view.h"
#include "steering_override.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void steering_overlay_view_free(steering_overlay_view *v) {
    if (!v) return;
    free(v->items.items);
    tensor_store_free(&v->override);
    *v = (steering_overlay_view){0};
}

/* Match the public overlay's input validation, including duplicate rejection. */
static int valid(const tensor_store *s) {
    if (!s || s->count > SIZE_MAX / sizeof(tensor) ||
        (s->count && !s->items)) return 0;
    for (size_t i = 0; i < s->count; ++i) {
        const tensor *t = &s->items[i];
        if (!t->name || t->rank > TENSOR_MAX_RANK ||
            !memchr(t->dtype, 0, sizeof(t->dtype)) ||
            (t->bytes && !t->data)) return 0;
        for (size_t j = 0; j < i; ++j)
            if (!strcmp(t->name, s->items[j].name)) return 0;
    }
    return 1;
}

/* Detect descriptor-array interior aliases, not only identical array starts.
 * The old view is required to be a valid, zero-initialized or loaded view. */
static int inside_items(const tensor *p, const tensor_store *s) {
    if (!p || !s->items || !s->count) return 0;
    if (s->count > SIZE_MAX / sizeof(tensor)) return 1;
    return (uintptr_t)p - (uintptr_t)s->items < s->count * sizeof(tensor);
}

/* A separate shallow descriptor copy can still borrow the old override's
 * names/data. Replacing dst would free those pointers under the new view. */
static int aliases_owned_override(const tensor_store *base,
                                  const steering_overlay_view *dst) {
    for (size_t i = 0; i < base->count; ++i)
        for (size_t j = 0; j < dst->override.count; ++j)
            if ((base->items[i].name &&
                 base->items[i].name == dst->override.items[j].name) ||
                (base->items[i].data &&
                 base->items[i].data == dst->override.items[j].data))
                return 1;
    return 0;
}

int steering_overlay_view_load(steering_overlay_view *dst,
                               const tensor_store *base, const char *path) {
    steering_overlay_view candidate = {0};
    tensor_store empty = {0};
    if (!dst || !valid(base) || base == &dst->items || base == &dst->override ||
        inside_items(base->items, &dst->items) ||
        inside_items(base->items, &dst->override) ||
        aliases_owned_override(base, dst)) return 0;
    /* Use the same public loader on an empty base: in particular, its NPZ
     * normalization must run before descriptors enter the borrowed view.
     * Only override tensors are deep-copied. */
    if (!steering_override_load(&candidate.override, &empty, path)) goto fail;
    if (!valid(&candidate.override) || base->count > SIZE_MAX - candidate.override.count ||
        base->count + candidate.override.count > SIZE_MAX / sizeof(tensor)) goto fail;
    size_t capacity = base->count + candidate.override.count;
    if (capacity) {
        candidate.items.items = calloc(capacity, sizeof(tensor));
        if (!candidate.items.items) goto fail;
    }
    for (size_t i = 0; i < base->count; ++i) {
        const tensor *t = tensor_store_find(&candidate.override, base->items[i].name);
        candidate.items.items[candidate.items.count++] = t ? *t : base->items[i];
    }
    for (size_t i = 0; i < candidate.override.count; ++i) {
        const tensor *t = &candidate.override.items[i];
        if (!tensor_store_find(base, t->name))
            candidate.items.items[candidate.items.count++] = *t;
    }
    steering_overlay_view_free(dst);
    *dst = candidate;
    return 1;
fail:
    steering_overlay_view_free(&candidate);
    return 0;
}
