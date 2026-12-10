#ifndef NATIVE_ACCEPTANCE_H
#define NATIVE_ACCEPTANCE_H

/* Shared Metal/C ABI. Picks are checked I32 argmax IDs (-1 on invalid).
 * window[0] is the already-emitted pending token, picks[i] predicts the
 * token after window[i]. Position and context are absolute row counts. */
#ifdef __METAL_VERSION__
#define NA_DEVICE device
#define NA_UINT uint
#define NA_INT int
#else
#include <stdint.h>
#define NA_DEVICE
#define NA_UINT uint32_t
#define NA_INT int32_t
#endif

typedef struct {
    NA_UINT position, context, rows, vocab;
    NA_UINT remaining, proposal_cap, eos_count;
} native_acceptance_config;

enum {
    NATIVE_ACCEPTANCE_INVALID = 0,
    NATIVE_ACCEPTANCE_CONTINUE = 1,
    NATIVE_ACCEPTANCE_EOS = 2,
    NATIVE_ACCEPTANCE_LENGTH = 3,
    NATIVE_ACCEPTANCE_CONTEXT = 4
};

typedef struct {
    NA_UINT status, keep, emitted, next_position, proposal_rows;
    NA_INT anchor;
} native_acceptance_plan;

static inline int native_acceptance_config_valid(native_acceptance_config c) {
    return c.rows && c.vocab && c.vocab <= 0x80000000u && c.remaining &&
        c.position < c.context && c.rows <= c.context - c.position;
}

/* Pure scheduler; never publishes cache changes. Emitted tokens are the
 * first emitted picks, including the last (pending) token. keep is the
 * number of input rows consumed, excluding that last token even on EOS.
 * On invalid input the entire plan is unusable and the caller rolls back.
 * Unreachable picks are deliberately not examined. */
static inline native_acceptance_plan native_acceptance_schedule(
    native_acceptance_config c, NA_DEVICE const NA_INT *window,
    NA_DEVICE const NA_INT *picks, NA_DEVICE const NA_INT *eos) {
    native_acceptance_plan invalid = {0, 0, 0, c.position, 0, -1};
    if (!native_acceptance_config_valid(c)) return invalid;
    if (window[0] < 0 || (NA_UINT)window[0] >= c.vocab) return invalid;
    for (NA_UINT i=0; i<c.rows; ++i) {
        NA_INT anchor = picks[i];
        if (anchor < 0 || (NA_UINT)anchor >= c.vocab) return invalid;
        native_acceptance_plan plan = {NATIVE_ACCEPTANCE_CONTINUE, i+1, i+1,
            c.position+i+1, 0, anchor};
        for (NA_UINT j=0; j<c.eos_count; ++j) {
            if (anchor == eos[j]) {
                plan.status = NATIVE_ACCEPTANCE_EOS;
                return plan;
            }
        }
        if (plan.emitted == c.remaining) {
            plan.status = NATIVE_ACCEPTANCE_LENGTH;
            return plan;
        }
        if (plan.next_position == c.context) {
            plan.status = NATIVE_ACCEPTANCE_CONTEXT;
            return plan;
        }
        if (i+1 < c.rows && anchor == window[i+1]) continue;
        NA_UINT width = c.context - plan.next_position;
        if (width > c.remaining - plan.emitted) width = c.remaining - plan.emitted;
        if (width > c.proposal_cap) width = c.proposal_cap;
        if (width >= 2) plan.proposal_rows = width;
        return plan;
    }
    return invalid;
}

#undef NA_DEVICE
#undef NA_UINT
#undef NA_INT

#ifdef __OBJC__
#import <Metal/Metal.h>
/* All buffers are distinct and contain tightly packed ABI arrays at offset
 * zero. EOS buffer has at least one I32 even when eos_count is zero. */
int native_acceptance_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_acceptance_config config,
    id<MTLBuffer> window, id<MTLBuffer> picks, id<MTLBuffer> eos,
    id<MTLBuffer> output);
#endif
#endif
