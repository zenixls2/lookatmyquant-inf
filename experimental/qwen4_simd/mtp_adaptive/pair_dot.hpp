#pragma once
#include "draft_i8.hpp"
#include <cstring>

// RTR3 pairs share 9 bits. Each 15-bit key maps directly to two signed
// bytes in SDOT order. No per-expert conversion or expanded weight bank.
struct PairDot {
    alignas(64) uint16_t pairs[32768];
    float unit;
    void init(const float *lut){
        assert(draft_i8::supported());
        float hi=0;
        for(int i=0;i<4096;++i)hi=std::max(hi,std::abs(lut[i]));
        assert(hi>0 && std::isfinite(hi));
        unit=hi/127.f;
        int8_t map[4096];
        for(int i=0;i<4096;++i)map[i]=int8_t(std::nearbyint(lut[i]*(127.f/hi)));
        for(unsigned i=0;i<32768;++i){
            const int8_t v[2]={map[i>>3],map[i&4095]};
            std::memcpy(pairs+i,v,2);
        }
    }
    inline uint64_t eight(uint64_t b)const{
        return uint64_t(pairs[(b>>18)&32767]) |
              (uint64_t(pairs[(b>>12)&32767])<<16) |
              (uint64_t(pairs[(b>>6)&32767])<<32) |
              (uint64_t(pairs[b&32767])<<48);
    }
    __attribute__((target("dotprod"),noinline))
    void mul(const uint32_t *codes,const __fp16 *scales,const float *x,float *y,int m,int n)const{
        assert(n==512 || n==2048);
        alignas(64) int8_t a[2048];
        const float xs=draft_i8::quantize(x,a,n);
        for(int i=0;i<m;++i){
            auto p=reinterpret_cast<const uint8_t*>(codes)+(i+1)*(3*n/8);
            int32x4_t acc[4]={};
            for(int j=0;j<n;j+=64){
                #pragma clang loop unroll(full)
                for(int k=0;k<4;++k){
                    uint64_t b=0;
                    p-=6;
                    if(k==0 && j==0)std::memcpy(&b,p,6);
                    else std::memcpy(&b,p,8);
                    uint64x2_t w={eight(b>>24),eight(b)};
                    acc[k]=vdotq_s32(acc[k],vreinterpretq_s8_u64(w),vld1q_s8(a+j+k*16));
                }
            }
            auto s=vaddq_s32(vaddq_s32(acc[0],acc[1]),vaddq_s32(acc[2],acc[3]));
            y[i]=float(vaddvq_s32(s))*((float(scales[i])*unit)*xs);
        }
    }
};
