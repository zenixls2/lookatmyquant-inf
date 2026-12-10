#ifndef STEERING_OVERRIDE_H
#define STEERING_OVERRIDE_H

#include "tensor_store.h"

/* Clone base, then apply the optional on-disk SafeTensors or NPZ dictionary
 * with Python dict.update replacement/append semantics. No shape/dtype checks
 * or conversion are made here. Destination owns all names and data separately.
 * Zero-initialize dst. On failure dst is unchanged; dst may equal base.
 * Success invalidates old destination pointers. NULL path means no override.
 * This creates a candidate store, not a fully initialized model. */
int steering_override_load(tensor_store *dst, const tensor_store *base,
                           const char *path);

#endif
