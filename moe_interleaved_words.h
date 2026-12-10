#ifndef MOE_INTERLEAVED_WORDS_H
#define MOE_INTERLEAVED_WORDS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Destination is a separate, equally sized buffer. Rows are a multiple of
 * four; locations are 128 rows so blocks never cross location boundaries. */
static inline void moe_interleave_words(uint32_t *dst, const void *data,
                                        size_t rows, size_t words) {
    const unsigned char *src=(const unsigned char *)data;
    for (size_t base=0;base<rows*words;base+=4*words)
        for (size_t w=0;w<words;w++)
            for (unsigned r=0;r<4;r++)
                memcpy(dst+base+4*w+r,src+4*(base+r*words+w),4);
}

#endif
