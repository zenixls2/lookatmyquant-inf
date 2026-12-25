#include <metal_stdlib>
using namespace metal;

// One SIMD group per Q or K head. Only the first 64 channels rotate.
kernel void q4_append(device const bfloat *qg, device const bfloat *k,
    device const bfloat *v, device const bfloat *qn, device const bfloat *kn,
    device const bfloat *cosine, device const bfloat *sine,
    device bfloat *keys, device bfloat *values, device bfloat *query,
    constant uint &pos, uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const bool key=h>=16;
    const uint row=key ? 256*(h-16) : 512*h;
    const uint dst=key ? 512*pos+row : 256*h;
    device const bfloat *input=key ? k : qg;
    device const bfloat *norm=key ? kn : qn;
    device bfloat *out=key ? keys : query;
    float x[8], ss=0;
    for (uint j=0;j<8;j++) {
        x[j]=float(input[row+lane+j*32]);
        ss+=x[j]*x[j];
    }
    float inv=rsqrt(simd_sum(ss)*(1.f/256.f)+1.e-6f);
    bfloat y[8];
    for (uint j=0;j<8;j++) {
        uint d=lane+j*32;
        y[j]=bfloat((x[j]*inv)*(1.f+float(norm[d])));
        if (key) values[dst+d]=v[row+d];
    }
    for (uint j=0;j<8;j++) {
        uint d=lane+j*32;
        bfloat val=y[j];
        if (j<2) {
            uint r=64*pos+d;
            bfloat rot=j ? y[0] : -y[1];
            val=bfloat(y[j]*cosine[r])+bfloat(rot*sine[r]);
        }
        out[dst+d]=val;
    }
}

// Grouped-query, single-token online softmax. Keep 32 interleaved
// streams per head and merge in FP32 before BF16 output and gating.
kernel void q4_attend(device const bfloat *query, device const bfloat *keys,
    device const bfloat *values, device const bfloat *qg, device bfloat *output,
    constant uint &pos, uint h [[threadgroup_position_in_grid]],
    uint stream [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 stats[32];
    threadgroup float tile[32][32];
    float acc[8]={0}, q[8];
    for (uint j=0;j<8;j++) q[j]=float(query[256*h+8*lane+j])*0.0625f;
    float peak=-FLT_MAX, mass=0;
    for (uint t=stream;t<=pos;t+=32) {
        uint base=512*t+256*(h/8)+8*lane;
        float dotp=0;
        for (uint j=0;j<8;j++) dotp+=q[j]*float(keys[base+j]);
        float score=simd_sum(dotp);
        float next=max(peak,score);
        float keep=fast::exp(peak-next), add=fast::exp(score-next);
        mass=mass*keep+add;
        peak=next;
        for (uint j=0;j<8;j++) acc[j]=acc[j]*keep+add*float(values[base+j]);
    }
    if (!lane) stats[stream]=float2(peak,mass);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 part=stats[lane];
    float factor=fast::exp(part.x-simd_max(part.x));
    float denom=simd_sum(part.y*factor);
    for (uint j=0;j<8;j++) {
        tile[lane][stream]=acc[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total=simd_sum(tile[stream][lane]*factor);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!lane) {
            uint d=stream*8+j;
            float gate=float(qg[h*512+256+d]);
            bfloat sigmoid=bfloat(1.f/(1.f+exp(-gate)));
            output[h*256+d]=bfloat(total/denom)*sigmoid;
        }
    }
}

// MLX sdpa_vector.h approach: a SIMD group owns a query and keeps eight
// FP32 numerator channels per lane. K/V can reside in a shared tile or cache.
template<typename Ptr>
inline void q4_online(thread const float *q, Ptr k, Ptr v,
    thread float *acc, thread float &peak, thread float &mass) {
    float dotp=0;
    for (uint j=0;j<8;j++) dotp+=q[j]*float(k[j]);
    float score=simd_sum(dotp);
    float next=max(peak,score);
    float keep=fast::exp(peak-next), add=fast::exp(score-next);
    mass=mass*keep+add;
    peak=next;
    for (uint j=0;j<8;j++) acc[j]=acc[j]*keep+add*float(v[j]);
}

inline bfloat q4_gated(float total, float denom, bfloat gate) {
    bfloat sigmoid=bfloat(1.f/(1.f+exp(-float(gate))));
    return bfloat(total/denom)*sigmoid;
}

struct Q4Partial {
    float numerator[256];
    float peak, mass;
};

// Stage one shared BF16 KV row per stream for all eight query heads.
// Keep the same 32 interleaved accumulators and merge order as q4_attend.
kernel void q4_gqa_tiled(device const bfloat *query, device const bfloat *keys,
    device const bfloat *values, device Q4Partial *partials, constant uint &pos,
    uint2 grid [[threadgroup_position_in_grid]],
    uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat kt[256], vt[256];
    uint h=8*grid.y+group, d=8*lane, index=group*32+lane;
    float acc[8]={0}, q[8], peak=-FLT_MAX, mass=0;
    for (uint j=0;j<8;j++) q[j]=float(query[256*h+d+j])*0.0625f;
    for (uint t=grid.x;t<=pos;t+=32) {
        uint base=512*t+256*grid.y+index;
        kt[index]=keys[base];
        vt[index]=values[base];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q4_online(q,kt+d,vt+d,acc,peak,mass);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device Q4Partial &p=partials[h*32+grid.x];
    for (uint j=0;j<8;j++) p.numerator[d+j]=acc[j];
    if (!lane) { p.peak=peak; p.mass=mass; }
}

// MLX-style two-pass vector SDPA. Preserve the baseline's 32 interleaved
// streams, including empty streams for short prefixes, in FP32 throughout.
kernel void q4_sdpa_split(device const bfloat *query, device const bfloat *keys,
    device const bfloat *values, device Q4Partial *partials, constant uint &pos,
    uint2 grid [[threadgroup_position_in_grid]],
    uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint h=grid.y*8+group, split=grid.x, d=8*lane;
    float acc[8]={0}, q[8], peak=-FLT_MAX, mass=0;
    for (uint j=0;j<8;j++) q[j]=float(query[256*h+d+j])*0.0625f;
    for (uint t=split;t<=pos;t+=32) {
        uint base=512*t+256*grid.y+d;
        q4_online(q,keys+base,values+base,acc,peak,mass);
    }
    device Q4Partial &p=partials[h*32+split];
    for (uint j=0;j<8;j++) p.numerator[d+j]=acc[j];
    if (!lane) { p.peak=peak; p.mass=mass; }
}

kernel void q4_sdpa_merge(device const Q4Partial *partials, device const bfloat *qg,
    device bfloat *output, uint h [[threadgroup_position_in_grid]],
    uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const Q4Partial &p=partials[32*h+lane];
    float factor=fast::exp(p.peak-simd_max(p.peak));
    float denom=simd_sum(p.mass*factor);
    for (uint j=0;j<8;j++) {
        uint d=8*group+j;
        float total=simd_sum(p.numerator[d]*factor);
        if (!lane) output[h*256+d]=q4_gated(total,denom,qg[512*h+256+d]);
    }
}
