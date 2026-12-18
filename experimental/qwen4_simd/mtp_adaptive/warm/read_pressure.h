#ifndef LAMQ_Q4_READ_PRESSURE_H
#define LAMQ_Q4_READ_PRESSURE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// One zero-initialized instance per request, owned by the decode thread.
// The 40 layers share a flattened index of 256 experts per layer.
typedef struct {
    uint64_t seen[40 * 256 / 64];
    uint8_t slow;
} q4_read_pressure;

// Observe validated route keys during both prompt and decode. All visits
// count even when a key has already been evicted from the resident bank.
static inline unsigned q4_first_visits(q4_read_pressure *state,
                                       const uint32_t *keys, size_t count) {
    unsigned fresh = 0;
    for (size_t j = 0; j < count; ++j) {
        uint32_t key = keys[j];
        if (key >= 40u * 256u) continue;
        uint64_t bit = UINT64_C(1) << (key & 63u);
        uint64_t *word = &state->seen[key >> 6];
        fresh += (*word & bit) == 0;
        *word |= bit;
    }
    return fresh;
}

// Only event-driven layers have comparable time between submit and preview.
static inline bool q4_sample_read(unsigned layer, unsigned fresh, size_t issued) {
    return layer >= 3 && layer < 40 && fresh && issued >= 1 && issued <= 3;
}

// This decision only requests a resident grant. The cold reader still
// validates pinned slots and excludes every job submitted in this batch.
static inline bool q4_advance_resident(const q4_read_pressure *state,
                                       bool sample, size_t pending) {
    return sample && pending && __builtin_popcount(state->slow) >= 3;
}

// Update after joining a sampled batch. Use the last eight observations.
static inline void q4_observe_join(q4_read_pressure *state, uint64_t wait_ns) {
    state->slow = (uint8_t)((state->slow << 1) | (wait_ns > 250000));
}
#endif
