#ifndef HEAD_EMBED_CPU_OPT_H
#define HEAD_EMBED_CPU_OPT_H

#include <stdlib.h>
#include <string.h>
#include <stddef.h>

static inline int head_embed_cpu_opt(void) {
    const char *value = getenv("NATIVE_HEAD_EMBED_CPU_OPT");
    return value && !strcmp(value, "1");
}

/* Two copies of the residue cycle allow each Paley dot product to walk
 * contiguous coefficients. Skip the diagonal exactly as the reference does. */
static inline void paley_cycle(signed char *chi, size_t q, int optimized) {
    memset(chi, -1, q);
    chi[0] = 0;
    size_t square = 0;
    for (size_t x = 1; x < q; ++x) {
        square = (square + 2*x-1) % q;
        chi[square] = 1;
    }
    if (optimized) memcpy(chi+q, chi, q);
}

#endif
