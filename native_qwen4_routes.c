#include "native_qwen4_routes.h"
#include <errno.h>

int native_qwen4_plan_routes(const uint32_t *keys, size_t count, size_t rows,
    size_t records, size_t slots, native_qwen4_route_plan *out) {
    if (!keys || !out || !rows || rows > NATIVE_QWEN4_ROWS ||
        count != rows * NATIVE_QWEN4_TOPK || records > UINT32_MAX || !slots) {
        errno = EINVAL;
        return 0;
    }
    native_qwen4_route_plan p = {0};
    p.width = slots < NATIVE_QWEN4_TOPK ? slots : NATIVE_QWEN4_TOPK;
    uint8_t index[NATIVE_QWEN4_ROUTES];
    for (size_t i = 0; i < count; ++i) {
        if (keys[i] == UINT32_MAX) continue;
        if (keys[i] >= records) {
            errno = EINVAL;
            return 0;
        }
        size_t k = 0;
        while (k < p.unique && p.keys[k] != keys[i]) ++k;
        if (k == p.unique) p.keys[p.unique++] = keys[i];
        index[i] = k;
        ++p.job_offset[k / p.width + 1];
    }
    p.batches = (p.unique + p.width - 1) / p.width;
    uint8_t cursor[NATIVE_QWEN4_ROUTES];
    for (size_t b = 0; b < p.batches; ++b) {
        cursor[b] = p.job_offset[b];
        p.job_offset[b + 1] += p.job_offset[b];
    }
    /* Stable bucket scatter: repeated keys still get separate projection jobs. */
    for (size_t i = 0; i < count; ++i) {
        if (keys[i] == UINT32_MAX) continue;
        size_t b = index[i] / p.width;
        p.jobs[cursor[b]++] = (native_qwen4_projection){index[i] % p.width, i};
    }
    *out = p;
    return 1;
}
