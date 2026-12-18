#include <metal_stdlib>
using namespace metal;
inline float bf16_to_float(ushort x){return as_type<float>(uint(x)<<16);}

// Two causal taps inside one eight-token block. Each dynamic coefficient
// modulates sixteen channels, independently before and after the sublayer.
kernel void df_convolve(device const float *x [[buffer(0)]],
                         device const float *delta [[buffer(1)]],
                         device const ushort *base [[buffer(2)]],
                         device float *out [[buffer(3)]],
                         constant uint &side [[buffer(4)]],
                         uint i [[thread_position_in_grid]]){
    uint r=i/2048,j=i%2048;
    uint d=r*512+side*256+j/16,k=side*4096+j;
    float y=(bf16_to_float(base[k])+delta[d])*x[i];
    if(r)y+=(bf16_to_float(base[k+2048])+delta[d+128])*x[i-2048];
    if(side)out[i]+=y;
    else out[i]=y;
}

// Query and key RMSNorm and NeoX rotation. One SIMD group per head.
kernel void df_qk(device float *x [[buffer(0)]],
                  device const ushort *w [[buffer(1)]],
                  constant uint2 &params [[buffer(2)]],
                  uint head [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]]){
    uint offset=head*128,position=params.x+head/params.y;
    float sum=0;
    for(uint i=lane;i<128;i+=32){
        float v=x[offset+i];
        sum+=v*v;
    }
    float inv=rsqrt(simd_sum(sum)/128.f+1e-6f);
    for(uint i=lane;i<64;i+=32){
        float a=x[offset+i]*inv*bf16_to_float(w[i]);
        float b=x[offset+i+64]*inv*bf16_to_float(w[i+64]);
        float theta=float(position)*pow(1e7f,-float(i)/64.f);
        float c=cos(theta),s=sin(theta);
        x[offset+i]=a*c-b*s;
        x[offset+i+64]=a*s+b*c;
    }
}

// Short-context path for the 64+128 verifier. Cache is a single layer
// slice [191,2,2,128]. Proposal KV never mutates the committed cache.
// Four SIMD groups compute disjoint token scores, then combine weighted
// values. Stable softmax is shared by all channels of a query head.
kernel void df_gqa(device const float *q [[buffer(0)]],
                   device const float *k [[buffer(1)]],
                   device const float *v [[buffer(2)]],
                   device const ushort *cache [[buffer(3)]],
                   device float *out [[buffer(4)]],
                   constant uint &prefix [[buffer(5)]],
                   uint head [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float scores[200],partial[4];
    // The checkpoint uses causal GQA. One threadgroup owns one row and head.
    const uint visible=head/16+1;
    const uint h=(head%16)/8*128,total=prefix+visible;
    float high=-INFINITY;
    float query[4];
    for(uint i=0;i<4;i++)query[i]=q[head*128+lane+i*32];
    for(uint t=sg;t<total;t+=4){
        float dotp=0;
        for(uint i=0;i<4;i++){
            uint j=h+lane+i*32;
            float a=t<prefix?bf16_to_float(cache[t*512+j]):k[(t-prefix)*256+j];
            dotp+=query[i]*a;
        }
        float score=simd_sum(dotp)*0.08838834764831845f;
        if(!lane)scores[t]=score;
        high=max(high,score);
    }
    if(!lane)partial[sg]=high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx=simd_max(lane<4?partial[lane]:-INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    for(uint t=tid;t<total;t+=128){
        float y=exp(scores[t]-mx);
        scores[t]=y;
        sum+=y;
    }
    sum=simd_sum(sum);
    if(!lane)partial[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denom=simd_sum(lane<4?partial[lane]:0.f);
    float a=0;
    for(uint t=0;t<prefix;t++)
        a+=scores[t]*bf16_to_float(cache[t*512+256+h+tid]);
    #pragma unroll
    for(uint t=0;t<visible;t++)a+=scores[prefix+t]*v[t*256+h+tid];
    out[head*128+tid]=a/denom;
}

kernel void df_norm(device const float *x [[buffer(0)]],
                    device const ushort *w [[buffer(1)]],
                    device float *y [[buffer(2)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float parts[8];
    float ss=0;
    for(uint j=tid;j<2048;j+=256){
        float a=x[row*2048+j];
        ss+=a*a;
    }
    float s=simd_sum(ss);
    if(!lane)parts[sg]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=rsqrt(simd_sum(lane<8?parts[lane]:0.f)/2048.f+1e-6f);
    for(uint j=tid;j<2048;j+=256)
        y[row*2048+j]=x[row*2048+j]*inv*bf16_to_float(w[j]);
}
kernel void df_swiglu(device float *gate [[buffer(0)]],
                      device const float *up [[buffer(1)]],
                      uint i [[thread_position_in_grid]]){
    float v=gate[i];
    gate[i]=(v/(1.f+exp(-v)))*up[i];
}
