#include <metal_stdlib>
using namespace metal;
struct Config {
    uint tokens, heads, kv_heads, dim, rel_dim, hidden;
    uint position0, log_floor;
    float qk_clip, rel_clip, eps, log_alpha;
};

// Q and relative features share a scaled L2 clip followed by absolute-position
// log scaling. Reduce over the actual row width, including non-multiples of 32.
inline void scaled_clip(device const float *x, device const float *w,
    device float *y, uint width, uint lane, float threshold, float tau) {
    #pragma clang fp contract(off)
    float sum=0;
    for (uint i=lane; i<width; i+=32) {
        float v=x[i]*w[i];
        sum+=v*v;
    }
    float scale=min(threshold/(sqrt(simd_sum(sum))+1e-6f),1.0f);
    for (uint i=lane; i<width; i+=32) y[i]=((x[i]*w[i])*scale)*tau;
}

// Four coalesced 32-element stripes cover the supported Q/K/V widths.
// Keep the lane's scaled values live across the reduction, preserving both
// the lane-local accumulation order and the original SIMD reduction.
inline void scaled_clip_cached(device const float *x, device const float *w,
    device float *y, uint width, uint lane, float threshold, float tau) {
    #pragma clang fp contract(off)
    float scaled_values[4];
    float sum=0;
    #pragma unroll
    for (uint j=0; j<4; ++j) {
        uint i=lane+32*j;
        if (i<width) {
            float v=x[i]*w[i];
            scaled_values[j]=v;
            sum+=v*v;
        }
    }
    float scale=min(threshold/(sqrt(simd_sum(sum))+1e-6f),1.0f);
    #pragma unroll
    for (uint j=0; j<4; ++j) {
        uint i=lane+32*j;
        if (i<width) y[i]=(scaled_values[j]*scale)*tau;
    }
}

inline void normalize_kv_cached(device const float *k, device const float *v,
    device half *out_k, device half *out_v, uint width, uint lane,
    float threshold, float eps) {
    #pragma clang fp contract(off)
    float keys[4], values[4];
    float ks=0, vs=0;
    #pragma unroll
    for (uint j=0; j<4; ++j) {
        uint i=lane+32*j;
        if (i<width) {
            float a=k[i], b=v[i];
            keys[j]=a;
            values[j]=b;
            ks+=a*a;
            vs+=b*b;
        }
    }
    float clip=min(threshold/(sqrt(simd_sum(ks))+1e-6f),1.0f);
    float inv=1.0f/sqrt(simd_sum(vs)/float(width)+eps);
    #pragma unroll
    for (uint j=0; j<4; ++j) {
        uint i=lane+32*j;
        if (i<width) {
            out_k[i]=half(keys[j]*clip);
            out_v[i]=half(values[j]*inv);
        }
    }
}

kernel void native_attention_prep(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device const float *rel [[buffer(3)]],
    device const float *input [[buffer(4)]], device const float *qscale [[buffer(5)]],
    device const float *rscale [[buffer(6)]], device const float *sink_w [[buffer(7)]],
    device float *out_q [[buffer(8)]], device half *out_k [[buffer(9)]],
    device half *out_v [[buffer(10)]], device float *out_rel [[buffer(11)]],
    device float *out_sink [[buffer(12)]], constant Config &c [[buffer(13)]],
    constant uint &register_cache [[buffer(14)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint h=group.x, t=group.y;
    uint row=t*c.heads+h;
    float tau=1.0f;
    if (c.log_floor) {
        float ratio=(float(c.position0+t)+1.0f)/float(c.log_floor);
        tau+=c.log_alpha*precise::log(max(ratio,1.0f));
    }
    if (register_cache)
        scaled_clip_cached(q+row*c.dim,qscale+h*c.dim,out_q+row*c.dim,c.dim,lane,c.qk_clip,tau);
    else
        scaled_clip(q+row*c.dim,qscale+h*c.dim,out_q+row*c.dim,c.dim,lane,c.qk_clip,tau);
    if (register_cache && c.rel_dim<=128)
        scaled_clip_cached(rel+row*c.rel_dim,rscale+h*c.rel_dim,out_rel+row*c.rel_dim,
                           c.rel_dim,lane,c.rel_clip,tau);
    else
        scaled_clip(rel+row*c.rel_dim,rscale+h*c.rel_dim,out_rel+row*c.rel_dim,
                c.rel_dim,lane,c.rel_clip,tau);
    float sink=0;
    for (uint i=lane; i<c.hidden; i+=32) sink+=input[t*c.hidden+i]*sink_w[h*c.hidden+i];
    sink=simd_sum(sink);
    if (lane==0) out_sink[row]=sink;
    if (h<c.kv_heads) {
        uint base=(t*c.kv_heads+h)*c.dim;
        if (register_cache) {
            normalize_kv_cached(k+base,v+base,out_k+base,out_v+base,
                                c.dim,lane,c.qk_clip,c.eps);
            return;
        }
        float ks=0, vs=0;
        for (uint i=lane; i<c.dim; i+=32) {
            float a=k[base+i], b=v[base+i];
            ks+=a*a;
            vs+=b*b;
        }
        float clip=min(c.qk_clip/(sqrt(simd_sum(ks))+1e-6f),1.0f);
        float inv=1.0f/sqrt(simd_sum(vs)/float(c.dim)+c.eps);
        for (uint i=lane; i<c.dim; i+=32) {
            out_k[base+i]=half(k[base+i]*clip);
            out_v[base+i]=half(v[base+i]*inv);
        }
    }
}

kernel void native_attention_gate(device const float *attention [[buffer(0)]],
    device const float *gate [[buffer(1)]], device float *output [[buffer(2)]],
    constant uint &count [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i<count) output[i]=attention[i]/(1.0f+precise::exp(-gate[i]));
}
