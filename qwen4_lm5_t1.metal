// Experimental Qwen4 LM5: 2048 columns, 8192 rows, one token.
// Dispatch 1024 groups of 32. Keep the original 8x8 float MMA sequence;
// only stage the live activation row and only export its eight results.
#include <metal_stdlib>
using namespace metal;
kernel void qwen4_lm5_t1(device const half *x [[buffer(0)]],
                         device const uint *codes [[buffer(1)]],
                         device const float *levels [[buffer(2)]],
                         device const half *scales [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint3 group [[threadgroup_position_in_grid]]) {
    // BEGIN BODY
    threadgroup float activations[256];
    threadgroup float weights[256];
    const uint base = group.x * 8;
    const uint row = base + lane / 4;
    const uint col = (lane % 4) * 8;
    const float scale = float(scales[row]);
    for (uint i = 32 + lane; i < 256; i += 32) activations[i] = 0;
    simdgroup_float8x8 sum = simdgroup_float8x8(0.0f);
    for (uint tile = 0; tile < 64; ++tile) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        activations[lane] = float(x[tile * 32 + lane]);
        // Eight consecutive 5-bit indices occupy 40 bits. Each lane
        // reads two words, including the last lane (words 3 and 4).
        const uint pos = row * 320 + tile * 5 + (lane % 4);
        const uint lo = codes[pos], hi = codes[pos + 1];
        const uint shift = (lane % 4) * 8;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint bit = shift + j * 5;
            uint idx = bit >= 32 ? hi >> (bit - 32) : lo >> bit;
            if (bit > 27 && bit < 32) idx |= hi << (32 - bit);
            weights[(lane / 4) * 32 + col + j] = float(levels[idx & 31]) * scale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, activations + k, 32);
            simdgroup_load(b, weights + k, 32, ulong2(0), true);
            simdgroup_multiply_accumulate(sum, a, b, sum);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(sum, activations, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8) y[base + lane] = activations[lane];
    // END BODY
}
