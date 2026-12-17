#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <cassert>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <sys/sysctl.h>

namespace draft_i8 {
inline bool supported() {
    static const bool ok=[]{
        int yes=0; size_t len=sizeof(yes);
        return sysctlbyname("hw.optional.arm.FEAT_DotProd",&yes,&len,nullptr,0)==0 && yes;
    }();
    return ok;
}

// A single rotated activation scale per projection. All reductions fit
// signed 32-bit, including the worst case of 8192 products of 127^2.
inline float quantize(const float *x, int8_t *dst, int n){
    assert(n>0 && n%64==0 && n<=8192);
    float32x4_t peak={};
    for(int j=0;j<n;j+=4)peak=vmaxq_f32(peak,vabsq_f32(vld1q_f32(x+j)));
    const float hi=vmaxvq_f32(peak);
    assert(std::isfinite(hi));
    if(hi==0){std::fill_n(dst,n,0);return 0;}
    const float inv=127.f/hi;
    assert(std::isfinite(inv));
    for(int j=0;j<n;j+=16){
        int16x4_t a[4];
        #pragma clang loop unroll(full)
        for(int k=0;k<4;k++)a[k]=vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+j+4*k),inv)));
        vst1q_s8(dst+j,vcombine_s8(vqmovn_s16(vcombine_s16(a[0],a[1])),
                                   vqmovn_s16(vcombine_s16(a[2],a[3]))));
    }
    return hi/127.f;
}

__attribute__((target("dotprod"),noinline))
inline void stripe(const int8_t *w,const float *scale,const int8_t *x,float xs,
                   float *y,int n,int start,int end){
    for(int i=start;i<end;i+=4){
        int32x4_t acc[4][4]={};
        for(int j=0;j<n;j+=64){
            #pragma clang loop unroll(full)
            for(int t=0;t<4;t++){
                auto a=vld1q_s8(x+j+16*t);
                #pragma clang loop unroll(full)
                for(int k=0;k<4;k++){
                    auto b=vld1q_s8(w+(i+k)*n+j+16*t);
                    acc[k][t]=vdotq_s32(acc[k][t],a,b);
                }
            }
        }
        for(int k=0;k<4;k++){
            auto z=vaddq_s32(vaddq_s32(acc[k][0],acc[k][1]),vaddq_s32(acc[k][2],acc[k][3]));
            y[i+k]=float(vaddvq_s32(z))*(scale[i+k]*xs);
        }
    }
}

struct Matrix {
    std::vector<int8_t> weights;
    std::vector<float> scales;
    void init(const uint8_t *codes,const float *levels,const __fp16 *scale,int m,int n){
        assert(m>0 && m%4==0 && n>0 && n%64==0 && n<=8192 && supported());
        float hi=0;
        for(int i=0;i<256;i++) hi=std::max(hi,std::abs(levels[i]));
        assert(std::isfinite(hi)&&hi>0);
        int8_t map[256];
        for(int i=0;i<256;i++)map[i]=int8_t(std::nearbyint(levels[i]*(127.f/hi)));
        weights.resize(m*n); scales.resize(m);
        for(int i=0;i<m;i++){
            scales[i]=float(scale[i])*(hi/127.f);
            for(int j=0;j<n;j++)weights[i*n+j]=map[codes[i*n+j]];
        }
    }
    void mul(const float *x,float *y,int m,int n,unsigned jobs)const{
        assert(weights.size()==size_t(m)*n && scales.size()==size_t(m) && jobs>0);
        alignas(64) int8_t buf[8192];
        const float xs=quantize(x,buf,n);
        const int8_t *input=buf,*w=weights.data();
        const float *s=scales.data();
        auto work=^(size_t task){
            stripe(w,s,input,xs,y,n,int((m/4)*task/jobs)*4,int((m/4)*(task+1)/jobs)*4);
        };
        if(jobs==1)work(0);
        else dispatch_apply(jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),work);
    }
};
}
