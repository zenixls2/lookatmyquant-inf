#include <metal_stdlib>
using namespace metal;
struct Batch { uint start, rows, capacity; };
inline float bf(ushort x){return as_type<float>(uint(x)<<16);}
inline ushort store_bf(float x){
    uint u=as_type<uint>(x);
    return ushort((u+0x7fffu+((u>>16)&1u))>>16);
}

// Paley-20 followed by a length-512 Walsh transform, one group per
// output residue class. Only committed target rows may enter the cache.
kernel void taps_rotate(device const ushort *src [[buffer(0)]],
                        device const char *sign [[buffer(1)]],
                        constant float *h [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        constant Batch &b [[buffer(4)]],
                        uint2 g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]){
    threadgroup float v[512];
    for(uint i=tid;i<512;i+=256){
        uint base=i*20;
        float x=0;
        #pragma unroll
        for(uint j=0;j<20;j++)
            x+=bf(src[(b.start+g.y)*10240+base+j])*float(sign[base+j])*h[20*g.x+j];
        v[i]=x;
    }
    #pragma unroll
    for(uint stride=1;stride<512;stride*=2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint a=tid+(tid&~(stride-1));
        float x=v[a], y=v[a+stride];
        v[a]=x+y; v[a+stride]=x-y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<512;i+=256)
        out[g.y*10240+20*i+g.x]=v[i]*rsqrt(10240.f);
}

// One dispatch covers either fc or all ten layer-specific KV projections.
// Each SIMD group streams a weight row once for up to eight positions.
kernel void project(device const float4 *x [[buffer(0)]],
                    device const uchar4 *codes [[buffer(1)]],
                    device const float *scales [[buffer(2)]],
                    constant float *lut [[buffer(3)]],
                    device float *out [[buffer(4)]],
                    constant Batch &b [[buffer(5)]],
                    constant uint &kv [[buffer(6)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]){
    uint col=4*group+sg, stride=kv?512:2560, m=kv?2560:2048;
    uint base=kv?(col/256)*b.rows*stride:0;
    float sums[8]={};
    for(uint j=lane;j<stride;j+=32){
        uchar4 c=codes[col*stride+j];
        float4 w=float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]);
        #pragma unroll
        for(uint i=0;i<8;i++)if(i<b.rows)sums[i]+=dot(w,x[base+i*stride+j]);
    }
    for(uint i=0;i<b.rows;i++){
        float a=simd_sum(sums[i]);
        if(!lane)out[i*m+col]=a*scales[col];
    }
}

// Fuse the context RMS normalization and signed Walsh transform. Each
// K/V matrix has an independent input sign pattern in the LAMQ export.
kernel void context_rotate(device const float *x [[buffer(0)]],
                            device const ushort *weight [[buffer(1)]],
                            device const char *sign [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant Batch &b [[buffer(4)]],
                            uint2 g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float v[2048], partial[8];
    float ss=0;
    for(uint i=tid;i<2048;i+=256){
        float a=x[g.y*2048+i];
        ss+=a*a;
        v[i]=a*bf(weight[i])*float(sign[g.x*2048+i]);
    }
    float part=simd_sum(ss);
    if(!lane)partial[sg]=part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm=rsqrt(simd_sum(lane<8?partial[lane]:0.f)+2048.f*1e-6f);
    for(uint stride=1;stride<2048;stride*=2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<1024;i+=256){
            uint a=i+(i&~(stride-1));
            float lo=v[a],hi=v[a+stride];
            v[a]=lo+hi;v[a+stride]=lo-hi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<2048;i+=256)out[(g.x*b.rows+g.y)*2048+i]=v[i]*norm;
}

// Two KV heads per layer. One SIMD group normalizes one 128-wide key,
// rotates its two halves at the absolute token position and stores K/V.
kernel void kv_store(device const float *raw [[buffer(0)]],
                     device const ushort *norm [[buffer(1)]],
                     device ushort *cache [[buffer(2)]],
                     constant Batch &b [[buffer(3)]],
                     uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]){
    uint l=g.x/2, head=g.x%2, pos=b.start+g.y;
    uint offset=g.y*2560+l*512+head*128;
    uint dst=(l*b.capacity+pos)*512+head*128;
    float ss=0;
    for(uint j=lane;j<128;j+=32){
        float a=raw[offset+j];
        ss+=a*a;
        cache[dst+256+j]=store_bf(raw[offset+256+j]);
    }
    float inv=rsqrt(simd_sum(ss)/128.f+1e-6f);
    for(uint j=lane;j<64;j+=32){
        float a=raw[offset+j]*inv*bf(norm[l*128+j]);
        float c=raw[offset+j+64]*inv*bf(norm[l*128+j+64]);
        float theta=float(pos)*pow(10000000.f,-float(j)/64.f);
        float co=cos(theta),si=sin(theta);
        cache[dst+j]=store_bf(a*co-c*si);
        cache[dst+j+64]=store_bf(a*si+c*co);
    }
}
