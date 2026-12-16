#include <metal_stdlib>
using namespace metal;

// _get_q4_gdn_post_k(1e-6, true), ACT=bfloat, DV=128. One head per group.
template <typename Out>
kernel void gdn_post(
    device const float *y [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device Out *out [[buffer(3)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint DV = 128;
    const float v = float(bfloat(y[i]));
    threadgroup float red[DV / 32];
    float ss = simd_sum(v * v);
    if (lane == 0) red[group] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint j = 0; j < DV / 32; j++) ss += red[j];
    const float zz = z[i];
    const float g = 1.0f / (1.0f + metal::precise::exp(-zz));
    const bfloat norm = bfloat(v * metal::precise::rsqrt(ss / float(DV) + 1e-6f));
    const float core_f = float(bfloat(float(norm) * w[i % DV])) * g;
    out[i] = Out(core_f);
}

template [[host_name("qwen4_gdn_post")]] kernel void gdn_post<float>(
    device const float *, device const float *, device const float *,
    device float *, uint, uint, uint);
template [[host_name("qwen4_gdn_post_bf16")]] kernel void gdn_post<bfloat>(
    device const float *, device const float *, device const float *,
    device bfloat *, uint, uint, uint);
