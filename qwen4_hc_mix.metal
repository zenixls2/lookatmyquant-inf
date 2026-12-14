#include <metal_stdlib>
using namespace metal;

// Qwen4 0abf32d8 _rms_norm_group_c. MLX 0.32.5 row_reduce_looped
// reads four consecutive FP32 squares per thread, 512 threads per row.
kernel void qwen4_hc_mix_norm(
    device const bfloat *hyper [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *norm [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint i [[thread_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[16];
    threadgroup float scale;
    float sum = 0;
    for (uint k = 0; k < 4; ++k) {
        float x = float(hyper[4*i+k]);
        sum += x*x;
    }
    sum = simd_sum(sum);
    if (!lane) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        sum = simd_sum(lane < 16 ? partial[lane] : 0.0f);
        if (!tid) scale = metal::precise::rsqrt(sum * (1.0f/2048) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 4; ++k) {
        uint j = 4*i+k;
        norm[j] = bfloat((float(hyper[j]) * scale) * (1.0f + float(weight[j])));
    }
}

// MLX unary_ops.h Sigmoid, including BF16 exp and addition.
inline bfloat hc_sigmoid(bfloat x) {
    const bfloat e = bfloat(metal::precise::exp(metal::abs(float(x))));
    const bfloat denom = bfloat(1.0f + float(e));
    const bfloat y = bfloat(1.0f / float(denom));
    return float(x) < 0 ? y : bfloat(1.0f - float(y));
}

kernel void qwen4_hc_mix_activate(
    device const bfloat *down [[buffer(0)]],
    device bfloat *mix_w [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    const bfloat x = bfloat(float(down[i]) * 0.25f);
    mix_w[i] = bfloat(float(x) * float(hc_sigmoid(x)));
}

kernel void qwen4_hc_mix_inject(
    device const bfloat *raw [[buffer(0)]],
    device bfloat *inj [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    const bfloat x = bfloat(float(raw[i]) * 0.25f);
    inj[i] = bfloat(2.0f * float(hc_sigmoid(x)));
}

kernel void qwen4_hc_mix_finish(
    device const bfloat *norm [[buffer(0)]],
    device const bfloat *up [[buffer(1)]],
    device bfloat *mixed [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    // MLX col_reduce_small: four rows summed in order with BF16 totals.
    bfloat sum = bfloat(0.0f);
    for (uint j = i; j < 8192; j += 2048) {
        const bfloat term = bfloat(float(hc_sigmoid(up[j])) * float(norm[j]));
        sum = bfloat(float(term) + float(sum));
    }
    mixed[i] = bfloat(float(sum) * 0.25f);
}

// MLX gemv.h non-transposed GEMV, TM=TN=4. For K=8192 split
// columns over eight SIMD groups; for K=256 each handles four rows.
kernel void qwen4_hc_mix_dense(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8][4];
    const bool split = n == 8192;
    const uint row = 4 * (split ? group : group * 8 + sg);
    const uint start = 4 * (split ? sg * 32 + lane : lane);
    float acc[4] = {};
    for (uint k = start; k < n; k += split ? 1024 : 128) {
        for (uint r = 0; r < 4; ++r)
            for (uint j = 0; j < 4; ++j)
                acc[r] += float(weight[(row+r)*n+k+j]) * float(x[k+j]);
    }
    for (uint r = 0; r < 4; ++r)
        for (ushort d = 16; d; d >>= 1)
            acc[r] += simd_shuffle_down(acc[r], d);
    if (split) {
        if (!lane) for (uint r = 0; r < 4; ++r) partial[sg][r] = acc[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        if (!lane) for (uint s = 1; s < 8; ++s)
            for (uint r = 0; r < 4; ++r) acc[r] += partial[s][r];
    }
    if (!lane) for (uint r = 0; r < 4; ++r) out[row+r] = bfloat(acc[r]);
}
