#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <cstdint>
#include <cassert>
#include <vector>

// Four output rows share each input load. Two independent streams
// per row hide the dependency chain in both formats.
namespace lamq_compact {
inline uint16_t pack(float x,bool bf) {
    uint16_t bits;
    if(bf) {
        uint32_t u;
        __builtin_memcpy(&u,&x,4);
        bits=uint16_t((u+0x7fffu+((u>>16)&1))>>16);
    } else {
        __fp16 h=(__fp16)x;
        __builtin_memcpy(&bits,&h,2);
    }
    return bits;
}

template<bool BF>
__attribute__((target("bf16,fp16fml"),noinline))
inline void stripe(const uint16_t *w,const uint16_t *x,float *y,int n,int begin,int end) {
    for(int i=begin;i<end;i+=4) {
        float32x4_t lo[4][2]={},hi[4][2]={};
        for(int j=0;j<n;j+=16) {
#pragma clang loop unroll(full)
            for(int t=0;t<2;t++) {
                auto b=vld1q_u16(x+j+8*t);
#pragma clang loop unroll(full)
                for(int r=0;r<4;r++) {
                    auto a=vld1q_u16(w+(i+r)*n+j+8*t);
                    if constexpr(BF) {
                        lo[r][t]=vbfdotq_f32(lo[r][t],vreinterpretq_bf16_u16(a),vreinterpretq_bf16_u16(b));
                    } else {
                        auto u=vreinterpretq_f16_u16(a),v=vreinterpretq_f16_u16(b);
                        lo[r][t]=vfmlalq_low_f16(lo[r][t],u,v);
                        hi[r][t]=vfmlalq_high_f16(hi[r][t],u,v);
                    }
                }
            }
        }
        for(int r=0;r<4;r++) {
            auto total=vaddq_f32(lo[r][0],lo[r][1]);
            if constexpr(!BF) total=vaddq_f32(total,vaddq_f32(hi[r][0],hi[r][1]));
            y[i+r]=vaddvq_f32(total);
        }
    }
}
inline void gemv(const uint16_t *w,const float *input,float *y,int m,int n,bool bf,unsigned jobs) {
    assert(m>0 && m%4==0 && n>0 && n%16==0 && n<=8192 && jobs>0);
    alignas(64) uint16_t buf[8192];
    for(int i=0;i<n;i++) buf[i]=pack(input[i],bf);
    const uint16_t *x=buf;
    auto work=^(size_t task){
        int begin=int((m/4)*task/jobs)*4,end=int((m/4)*(task+1)/jobs)*4;
        if(bf) stripe<true>(w,x,y,n,begin,end);
        else stripe<false>(w,x,y,n,begin,end);
    };
    if(jobs==1) work(0);
    else dispatch_apply(jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),work);
}
// Preserve the split-K accumulation order of stripe<true> in each
// stream. Two rows by four input vectors require sixteen accumulators.
__attribute__((target("bf16"),noinline))
inline void four_stripe(const uint16_t *w,const uint16_t *x,float *outputs,int m,int n,int begin,int end) {
    for(int i=begin;i<end;i+=2){
        float32x4_t sum[2][4][2]={};
        for(int j=0;j<n;j+=16){
#pragma clang loop unroll(full)
            for(int t=0;t<2;t++){
                auto a=vreinterpretq_bf16_u16(vld1q_u16(w+i*n+j+t*8));
                auto b=vreinterpretq_bf16_u16(vld1q_u16(w+(i+1)*n+j+t*8));
#pragma clang loop unroll(full)
                for(int s=0;s<4;s++){
                    auto v=vreinterpretq_bf16_u16(vld1q_u16(x+s*n+j+t*8));
                    sum[0][s][t]=vbfdotq_f32(sum[0][s][t],a,v);
                    sum[1][s][t]=vbfdotq_f32(sum[1][s][t],b,v);
                }
            }
        }
        for(int r=0;r<2;r++) for(int s=0;s<4;s++)
            outputs[s*m+i+r]=vaddvq_f32(vaddq_f32(sum[r][s][0],sum[r][s][1]));
    }
}
inline void four(const uint16_t *w,const float *inputs,float *outputs,int m,int n,unsigned jobs){
    assert(m>0 && m%2==0 && n>0 && n<=2048 && n%16==0 && jobs);
    alignas(64) uint16_t buf[4*2048];
    for(int j=0;j<4*n;j++) buf[j]=pack(inputs[j],true);
    const uint16_t *x=buf;
    dispatch_apply(jobs,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t task){
        int begin=int((m/2)*task/jobs)*2,end=int((m/2)*(task+1)/jobs)*2;
        four_stripe(w,x,outputs,m,n,begin,end);
    });
}
}
