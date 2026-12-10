#ifndef STEERING_OVERLAY_VIEW_H
#define STEERING_OVERLAY_VIEW_H
#include "tensor_store.h"

/* Read-only overlay view. `items` owns only its descriptor
 * array; its names/data borrow from base or from the owned override store.
 * Base must outlive the view and must not overlap storage owned by dst.
 * Common direct, descriptor-interior and exact payload/name aliases are
 * rejected; other overlapping pointers remain forbidden by the contract. Never
 * call tensor_store_free on items; use steering_overlay_view_free.
 * Initialize to zero. Failure preserves dst; success replaces it. */
typedef struct {
    tensor_store items;
    tensor_store override;
} steering_overlay_view;

int steering_overlay_view_load(steering_overlay_view *dst,
                               const tensor_store *base, const char *path);
void steering_overlay_view_free(steering_overlay_view *view);
#endif
