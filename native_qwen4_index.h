#ifndef NATIVE_QWEN4_INDEX_H
#define NATIVE_QWEN4_INDEX_H
#include "native_qwen4_cold.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct native_qwen4_index native_qwen4_index;
typedef struct {
    size_t offset, bytes; /* Relative to the packed cold view, in bytes. */
} native_qwen4_part;
typedef struct {
    uint32_t rtr_bits; /* RTR2/3 for GU, RTR2/3/4 for DN. */
    native_qwen4_part codes, scales, s_in_bits, s_out_bits;
} native_qwen4_packed_projection;
typedef struct {
    uint32_t key;
    native_qwen4_packed_projection gu, dn; /* GU has no s_in_bits (zero range). */
} native_qwen4_expert;
typedef struct {
    const int *fds;
    size_t files;
    const native_qwen4_cold_record *records;
    size_t count;
} native_qwen4_archive;

/* ARC + Foundation. Open layers [0, layers) of an immutable split archive
 * (40 for the complete model). Only metadata is read. NULL on failure.
 * The archive, its arrays and descriptors are borrowed until destroy;
 * cold_create / stage_create duplicate them. Lookup copies its result. */
native_qwen4_index *native_qwen4_index_open(const char *root, size_t layers);
const native_qwen4_archive *native_qwen4_index_archive(const native_qwen4_index *index);
int native_qwen4_index_lookup(const native_qwen4_index *index, uint32_t layer,
    uint32_t expert, native_qwen4_expert *out); /* 0 for absent/hot or invalid */
/* Output exclusions for native_qwen4_rotate_encode, indexed by packed kernel
 * format ID (RTR2/3/4 = 4/5/6). Returns 1 on success. Missing format tables
 * or invalid arguments return 0 and leave both outputs unchanged. */
int native_qwen4_index_rotation_masks(const native_qwen4_index *index, uint32_t layer,
    uint32_t *gu_disabled, uint32_t *dn_disabled);
void native_qwen4_index_destroy(native_qwen4_index *index);
#ifdef __cplusplus
}
#endif
#endif
