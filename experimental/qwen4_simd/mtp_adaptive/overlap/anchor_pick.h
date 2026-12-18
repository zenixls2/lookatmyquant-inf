#pragma once
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Provisional selection only. A nonfinite logit invalidates the candidate.
// Resolve ties by original token ID, independent of weight packing order.
static inline uint32_t anchor_pick(const float *scores,const uint32_t *ids,size_t n){
    if(!scores || !ids || !n)return UINT32_MAX;
    float best=-INFINITY;
    uint32_t winner=UINT32_MAX;
    size_t i=0;
#if defined(__aarch64__)
    // Reduce independent stripes before gathering IDs. This avoids loading
    // the token permutation into L1 on every scan.
    if(n>=16){
        float32x4_t a=vdupq_n_f32(-INFINITY),b=a,c=a,d=a;
        uint32x4_t mag=vdupq_n_u32(0);
        for(;i<=n-16;i+=16){
            float32x4x4_t x=vld1q_f32_x4(scores+i);
            a=vmaxq_f32(a,x.val[0]);b=vmaxq_f32(b,x.val[1]);
            c=vmaxq_f32(c,x.val[2]);d=vmaxq_f32(d,x.val[3]);
            uint32x4_t m=vmaxq_u32(vreinterpretq_u32_f32(vabsq_f32(x.val[0])),
                                   vreinterpretq_u32_f32(vabsq_f32(x.val[1])));
            uint32x4_t k=vmaxq_u32(vreinterpretq_u32_f32(vabsq_f32(x.val[2])),
                                   vreinterpretq_u32_f32(vabsq_f32(x.val[3])));
            mag=vmaxq_u32(mag,vmaxq_u32(m,k));
        }
        if(vmaxvq_u32(mag)>=0x7f800000u)return UINT32_MAX;
        best=vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d)));
        const float32x4_t peak=vdupq_n_f32(best);
        for(size_t j=0;j<i;j+=16){
            float32x4x4_t x=vld1q_f32_x4(scores+j);
            float32x4_t m=vmaxq_f32(vmaxq_f32(x.val[0],x.val[1]),vmaxq_f32(x.val[2],x.val[3]));
            if(vmaxvq_u32(vceqq_f32(m,peak))){
                for(unsigned k=0;k<16;k++)
                    if(scores[j+k]==best && ids[j+k]<winner)winner=ids[j+k];
            }
        }
    }
#endif
    for(;i<n;i++){
        if(!isfinite(scores[i]))return UINT32_MAX;
        if(scores[i]>best || (scores[i]==best && ids[i]<winner)){
            best=scores[i];
            winner=ids[i];
        }
    }
    return winner;
}
