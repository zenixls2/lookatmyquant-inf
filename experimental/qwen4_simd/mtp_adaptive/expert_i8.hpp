#pragma once
#include "draft_i8.hpp"
#include <chrono>
#include <cstring>
#include <cstdio>

// For the draft only. Decode a reverse RTR3 row once, preserving the
// 12-bit context across each six-byte fragment, zero extending at its end.
namespace expert_i8 {
struct Bank {
    std::vector<int8_t> weights;
    std::vector<float> scales;
    int rows=0,cols=0;

    static void unpack(const uint32_t *src,int8_t *dst,int n,const int8_t *map){
        const uint8_t *p=reinterpret_cast<const uint8_t *>(src)+3*n/8;
        for(int j=0;j<n;j+=16) {
            p-=6;
            uint64_t bits=0;
            if(j)std::memcpy(&bits,p,8);
            else std::memcpy(&bits,p,6);
            #pragma clang loop unroll(full)
            for(int i=0;i<16;i++)dst[j+i]=map[(bits>>(45-3*i))&4095];
        }
    }

    void init(const uint32_t *codes,const __fp16 *half_scales,const float *lut,int m,int n){
        assert(draft_i8::supported() && ((m==1024 && n==2048)||(m==2048 && n==512)));
        rows=m;cols=n;
        weights.resize(256*m*n);
        scales.resize(256*m);
        float peak=0;
        for(int i=0;i<4096;i++)peak=std::max(peak,std::abs(lut[i]));
        assert(peak>0 && std::isfinite(peak));
        int8_t lookup[4096];
        for(int i=0;i<4096;i++)lookup[i]=int8_t(std::nearbyint(lut[i]*(127.f/peak)));
        const int8_t *map=lookup;
        dispatch_apply(256,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t e){
            for(int i=0;i<m;i++){
                size_t k=e*m+i;
                unpack(codes+k*(3*n/32),weights.data()+k*n,n,map);
                scales[k]=float(half_scales[k])*(peak/127.f);
            }
        });
    }

    void mul(unsigned expert,const float *x,float *y)const{
        assert(expert<256 && cols && rows);
        alignas(64) int8_t buf[2048];
        float scale=draft_i8::quantize(x,buf,cols);
        draft_i8::stripe(weights.data()+expert*rows*cols,scales.data()+expert*rows,
                         buf,scale,y,cols,0,rows);
    }
};
}
