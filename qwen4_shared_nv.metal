#include <metal_stdlib>
using namespace metal;

// runtime_mlx/qwen4/model.py _block16_rht_in_mx: (x * signs) @ H16.T.
// H16 is the normalized Sylvester matrix from runtime_cuda/qwen4/codec.py.
kernel void qwen4_shared_nv_rotate(
    device const bfloat *x [[buffer(0)]],
    device const char *signs [[buffer(1)]],
    device float *rotated [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[128], h[256];
    const uint start = group.x * 128;
    for (uint i = lane; i < 128; i += 32)
        xs[i] = float(x[start + i]) * float(signs[i % 16]);
    for (uint i = lane; i < 256; i += 32)
        h[i] = (popcount((i / 16) & (i % 16)) & 1) ? -0.25f : 0.25f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = 0; col < 16; col += 8) {
        simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
        for (uint k = 0; k < 16; k += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, xs + k, 16);
            simdgroup_load(b, h + col * 16 + k, 16, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        simdgroup_store(acc, rotated + start + col, 16);
    }
}

constant float nv_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// runtime_cuda/format_metadata.py e4m3_table_np: both NaN codes map to +0.
inline float nv_e4m3(uint byte) {
    if ((byte & 127u) == 127u) return 0.0f;
    const uint e = (byte >> 3) & 15u, m = byte & 7u;
    const float value = e ? as_type<float>(((e + 120u) << 23) | (m << 20))
                          : float(m) * 0x1p-9f;
    return (byte & 128u) ? -value : value;
}

// _packed_matvec_mx -> _dense_linear pads to M=16. MLX v0.32.5
// steel_gemm_splitk_axpby: N=512, K=2048, BK=16, 128/(1*16)=8 splits.
// Keep row zero only. Decode one block per weight row directly into FP32.
kernel void qwen4_shared_nv_project(
    device const float *rotated [[buffer(0)]],
    device const uchar *codes [[buffer(1)]],
    device const uchar *scales [[buffer(2)]],
    device const float *outer [[buffer(3)]],
    device float *base [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[8][128], ws[8][128];
    const uint row = group.x * 8;
    const uint r = row + lane / 4, col = (lane % 4) * 4;
    simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
    for (uint i = lane; i < 128; i += 32) xs[sg][i] = 0.0f;
    for (uint block = sg * 16; block < (sg + 1) * 16; ++block) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16) xs[sg][lane] = rotated[block * 16 + lane];
        const uint idx = r * 128 + block;
        const float scale = nv_e4m3(scales[idx]);
        for (uint j = 0; j < 2; ++j) {
            const uint packed = codes[idx * 8 + col / 2 + j];
            const uint i = (lane / 4) * 16 + col + j * 2;
            ws[sg][i] = (nv_e2m1[packed & 15] * scale) * outer[0];
            ws[sg][i + 1] = (nv_e2m1[packed >> 4] * scale) * outer[0];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, xs[sg] + k, 16);
            simdgroup_load(b, ws[sg] + k, 16, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc, xs[sg], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        float sum = 0.0f;
        for (uint i = 0; i < 8; ++i) sum += xs[i][tid];
        base[row + tid] = sum;
    }
}
