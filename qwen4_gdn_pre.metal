#include <metal_stdlib>
using namespace metal;

kernel void qwen4_gdn_pre(
    device const float *qkv [[buffer(0)]],
    device const float *cs [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    device float *cs_out [[buffer(4)]],
    uint c [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint CD = 8192, HK = 16, DK = 128;
    const uint head = c / DK;
    const float s0 = cs[c], s1 = cs[CD + c], s2 = cs[2 * CD + c], s3 = qkv[c];
    float v = s0 * w[c] + s1 * w[CD + c] + s2 * w[2 * CD + c] + s3 * w[3 * CD + c];
    v = float(bfloat(v / (1.0f + metal::precise::exp(-v))));
    cs_out[c] = s1;
    cs_out[CD + c] = s2;
    cs_out[2 * CD + c] = s3;

    threadgroup float red[DK / 32];
    float ss = simd_sum(v * v);
    if (lane == 0) red[group] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < DK / 32; i++) ss += red[i];
    if (head < 2 * HK) {
        v *= metal::precise::rsqrt(ss + 1e-6f) *
             (head < HK ? metal::precise::rsqrt(float(DK)) : 1.0f);
    }
    out[c] = v;
}
