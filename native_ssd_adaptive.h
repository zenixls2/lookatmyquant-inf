#ifndef NATIVE_SSD_ADAPTIVE_H
#define NATIVE_SSD_ADAPTIVE_H
#include <stdint.h>
#include <stddef.h>

/* Per-query native control plane, not an attention implementation.
 * O(history pages) metadata, O(chunk pages) payload. No page-count cutoff.
 * All allocation occurs at create. Single owner; no hot-path allocations. */
typedef struct native_ssd_adaptive native_ssd_adaptive;
typedef struct {
    uint32_t pages_read, pages_unread;
    double log_unread_upper;
    double omitted_mass_upper;
    int finished;
} native_ssd_adaptive_stats;
native_ssd_adaptive *native_ssd_adaptive_create(uint32_t max_pages,
                                               uint32_t chunk_pages);
void native_ssd_adaptive_destroy(native_ssd_adaptive *);
uint64_t native_ssd_adaptive_allocated_bytes(const native_ssd_adaptive *);
/* Bounds are log(sum(exp(score))) UPPER bounds for each unread page,
 * including token count, attention scale, relative bias and numerical margin.
 * +INFINITY means unknown: it forces reading. -INFINITY means zero mass.
 * protected_pages may be NULL. Protected pages are always read before stopping.
 * epsilon in [0,1); zero disables omission and reads every page.
 * Copies input metadata. Fails ENOSPC rather than silently truncating.
 * Begin also resets/aborts an earlier query; caller must first drain its I/O. */
int native_ssd_adaptive_begin(native_ssd_adaptive *, const double *log_upper,
    const uint8_t *protected_pages, uint32_t pages, double epsilon);
/* log_kept_lower is a LOWER bound on the actual retained partition function
 * in log space, including any sink/tail. It must never decrease.
 * No stopping certificate may be inferred from a draft query or mean score.
 * Returned indices are page indices in begin's input and remain valid until
 * next/begin/destroy. Repeated next while pending fails EBUSY. */
int native_ssd_adaptive_next(native_ssd_adaptive *, double log_kept_lower,
    const uint32_t **indices, uint32_t *count, native_ssd_adaptive_stats *);
/* Complete only after every pending payload was successfully consumed by
 * attention. A failed read/dispatch must abort/reset, not call complete. */
int native_ssd_adaptive_complete(native_ssd_adaptive *);
#endif
