#ifndef QWEN4_ROUTER_HOST_TEST
#include <metal_stdlib>
using namespace metal;
#include "lamq_router.metalh"

// One SIMD group per expert. Widen before multiplication; match the
// four adjacent columns per lane and reduction tree of MLX decode GEMV.
kernel void qwen4_router_dot(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device float *logits [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint expert = group * 4 + simd;
    lamq_gate_dot<2048,1,4,false,bfloat>(x,gate+expert*2048,logits+expert,lane);
}
#endif

#if defined(QWEN4_ROUTER_HOST_TEST) || defined(LAMQ_ROUTER_SERIAL)
// Scan in expert order; equal rounded probabilities never displace earlier
// experts. MLX Metal argpartition(-probs, 8) uses a full stable merge sort.
static inline void qwen4_router_select(threadgroup const float *p,
    device uint *ids, device float *weights, uint normalize) {
    uint best[8];
    for (uint e = 0; e < 256; ++e) {
        uint pos = e < 8 ? e : 8;
        while (pos) {
            float prev = p[best[pos - 1]];
            if (!(p[e] > prev || (isnan(prev) && !isnan(p[e])))) break;
            if (pos < 8) best[pos] = best[pos - 1];
            --pos;
        }
        if (pos < 8) best[pos] = e;
    }
    float sum = 0;
    for (uint i = 0; i < 8; ++i) sum += p[best[i]];
    for (uint i = 0; i < 8; ++i) {
        ids[i] = best[i];
        float value = p[best[i]];
        weights[i] = normalize ? value / sum : value;
    }
}

#endif

#ifndef QWEN4_ROUTER_HOST_TEST
kernel void qwen4_router_softmax(
    device const float *logits [[buffer(2)]],
    device float *probs [[buffer(3)]],
    device uint *ids [[buffer(4)]],
    device float *weights [[buffer(5)]],
    constant uint &normalize [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[2], sums[2], rounded[256];
    float v[4];
    float peak = -FLT_MAX;
    for (uint j = 0; j < 4; ++j) {
        v[j] = logits[4 * tid + j];
        if (v[j] > peak) peak = v[j];
    }
    peak = simd_max(peak);
    if (!lane) maxima[simd] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = simd_max(lane < 2 ? maxima[lane] : -INFINITY);
    float subtotal = 0;
    for (uint j = 0; j < 4; ++j) {
        v[j] = fast::exp(v[j] - peak);
        subtotal += v[j];
    }
    subtotal = simd_sum(subtotal);
    if (!lane) sums[simd] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = 1.0f / simd_sum(lane < 2 ? sums[lane] : 0.0f);
    for (uint j = 0; j < 4; ++j) {
        uint e = tid * 4 + j;
        rounded[e] = v[j] * scale;
        probs[e] = rounded[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef LAMQ_ROUTER_SERIAL
    if (!tid) qwen4_router_select(rounded, ids, weights, normalize);
#else
    if (!simd) {
        uint keys[8];
        float scores[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            scores[j] = rounded[32*j+lane];
            keys[j] = lamq_rank_key(scores[j]);
        }
        lamq_route_topk<256,8>(keys,scores,ids,weights,lane,normalize!=0,0.0f,1.0f);
    }
#endif
}
#endif
