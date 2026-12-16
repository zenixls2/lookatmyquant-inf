#include <metal_stdlib>
using namespace metal;

// model.py _dense_linear pads M to 16. Reproduce only row zero of MLX
// v0.32.5 matmul.cpp steel_gemm_splitk_axpby, FP32 (TF32 disabled).
// M=N=16, BK=16, K=512/2048/4096, 32 contiguous partitions.
kernel void qwen4_shared_post_a(
    device const bfloat *x [[buffer(0)]],
    device const half *a [[buffer(1)]],
    device float *dx [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[8][64], ws[8][64], partial[32][8];
    const uint row = group.x * 8;
    const uint span = n / 32;
    for (uint i = lane; i < 64; i += 32) xs[sg][i] = 0.0f;
    for (uint part = sg; part < 32; part += 8) {
        simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
        for (uint k = part * span; k < (part + 1) * span; k += 8) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8) xs[sg][lane] = float(x[k + lane]);
            for (uint i = lane; i < 64; i += 32)
                ws[sg][i] = float(a[(row + i / 8) * n + k + i % 8]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 lhs, rhs;
            simdgroup_load(lhs, xs[sg], 8);
            simdgroup_load(rhs, ws[sg], 8, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, lhs, rhs, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc, ws[sg], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8) partial[part][lane] = ws[sg][lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        // steel_gemm_splitk.h gemm_splitk_accum: linear, not tree reduction.
        float sum = 0.0f;
        for (uint i = 0; i < 32; ++i) sum += partial[i][tid];
        dx[row + tid] = sum;
    }
}

// Second padded GEMM has K=16, no split. Preserve _post's BF16 casts
// before scaling, after scaling and before adding the LoRA correction.
kernel void qwen4_shared_post_b(
    device const float *dx [[buffer(0)]],
    device const half *b [[buffer(1)]],
    device const float *base [[buffer(2)]],
    device const half *scale [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant uint &scaled [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[128], ws[128];
    const uint row = group.x * 8;
    for (uint i = lane; i < 128; i += 32) {
        xs[i] = i < 16 ? dx[i] : 0.0f;
        ws[i] = float(b[row * 16 + i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
    for (uint k = 0; k < 16; k += 8) {
        simdgroup_float8x8 lhs, rhs;
        simdgroup_load(lhs, xs + k, 16);
        simdgroup_load(rhs, ws + k, 16, ulong2(0), true);
        simdgroup_multiply_accumulate(acc, lhs, rhs, acc);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, xs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8) {
        const uint i = row + lane;
        bfloat y = bfloat(base[i]);
        if (scaled) y = bfloat(float(y) * float(scale[i]));
        out[i] = y + bfloat(xs[lane]);
    }
}
