#ifndef EMBED_FORWARD_H
#define EMBED_FORWARD_H
#include "embed_init.h"

/* CPU reference for PackedEmbed.__call__: output is contiguous [1,T,H] float32.
 * IDs must be nonnegative and less than vocab_size. Buffers must not overlap.
 * Fast mode uses only owned constructor arrays; fallback borrows packed codes.
 * Returns 1 on success, 0 on invalid inputs/unsupported layout/allocation failure.
 * Output may be partially written on failure. Zero tokens is a no-op. */
int embed_forward(const embed_init *state, const int32_t *ids, size_t tokens,
                  float *output);
#endif
