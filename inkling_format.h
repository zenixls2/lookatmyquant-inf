#ifndef INKLING_FORMAT_H
#define INKLING_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Inkling runtime_cuda/format_metadata.py. Slot 14 (LM4) is unsupported.
 * Scalar trellis widths are in column order; last column occupies low bits. */
enum {
    INKLING_EXPERT_COUNT=14, INKLING_FORMAT_COUNT=18,
    INKLING_RTR_COUNT=10, INKLING_RTR_ENTRIES=4096,
    INKLING_NVFP4=7, INKLING_LM5=15, INKLING_LM6=16, INKLING_LM8=17
};
typedef struct {
    const char *name;
    int fid, rtr_slot;  /* -1 for non-RTR */
    unsigned period, bits, widths[4]; /* bits per complete period */
} inkling_format;

static inline const inkling_format *inkling_format_get(int fid) {
    static const inkling_format formats[INKLING_FORMAT_COUNT]={
        {"ht1",0,-1,1,1,{1}}, {"ht2",1,-1,1,2,{2}}, {"ht3",2,-1,1,3,{3}},
        {"rtr1",3,0,1,1,{1}}, {"rtr2",4,1,1,2,{2}},
        {"rtr3",5,2,1,3,{3}}, {"rtr4",6,3,1,4,{4}},
        {"nvfp4",7,-1,1,4,{4}}, {"rtr1p5",8,4,2,3,{1,2}},
        {"rtr2p25",9,5,4,9,{2,2,2,3}}, {"rtr2p5",10,6,2,5,{2,3}},
        {"rtr2p75",11,7,4,11,{2,3,3,3}}, {"rtr3p5",12,8,2,7,{3,4}},
        {"rtr5",13,9,1,5,{5}}, {NULL,14,-1,0,0,{0}},
        {"lm5",15,-1,1,5,{5}}, {"lm6",16,-1,1,6,{6}}, {"lm8",17,-1,1,8,{8}}
    };
    return fid>=0 && fid<INKLING_FORMAT_COUNT && formats[fid].name ? &formats[fid] : NULL;
}

static inline int inkling_format_id(const char *name) {
    if (name) for (int i=0;i<INKLING_FORMAT_COUNT;++i) {
        const inkling_format *f=inkling_format_get(i);
        if (f && !strcmp(name,f->name)) return i;
    }
    return -1;
}

static inline int inkling_is_lm(int fid) {
    return fid>=INKLING_LM5 && fid<=INKLING_LM8;
}

static inline size_t inkling_words_per_row(int fid,size_t n) {
    const inkling_format *f=inkling_format_get(fid);
    if (!f || n%f->period || n/f->period>SIZE_MAX/f->bits) return 0;
    size_t bits=n/f->period*f->bits;
    return bits%32 ? 0 : bits/32;
}

static inline int inkling_rate_matches(int fid,double k) {
    const inkling_format *f=inkling_format_get(fid);
    return f && k==(double)f->bits/f->period;
}
#endif
