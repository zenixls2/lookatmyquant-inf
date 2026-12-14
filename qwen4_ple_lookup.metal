#include <metal_stdlib>
using namespace metal;

struct PleRow {
    uint codes[24];
    half scale;
    ushort bits;
    uint sign;
};

kernel void qwen4_ple_lookup(constant PleRow *rows [[buffer(0)]],
                             device const uchar *tables [[buffer(1)]],
                             device bfloat *output [[buffer(2)]],
                             uint head [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    constant PleRow &row = rows[head];
    uint bits = row.bits;
    // Verified safetensors offsets: rtr2, rtr3, lm4 and lm6.
    uint offset = bits == 2 ? 17856 : bits == 3 ? 34240 : bits == 4 ? 0 : 192;
    device const float *lut = (device const float *)(tables + 520 + offset);
    device const char *signs = (device const char *)(tables + 67528 + 1392 + row.sign * 128);
    threadgroup float y[128];
    for (uint i = tid; i < 128; i += 64) {
        uint pos = (bits < 4 ? 127 - i : i) * bits;
        uint w = pos >> 5, shift = pos & 31;
        uint state = row.codes[w] >> shift;
        // Trellis bits past the row end are implicitly zero.
        if (shift && w + 1 < 4 * bits) state |= row.codes[w + 1] << (32 - shift);
        uint mask = bits < 4 ? 4095u : (1u << bits) - 1;
        y[i] = lut[state & mask] * float(row.scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < 128; h <<= 1) {
        uint i = tid + (tid & ~(h - 1));
        float a = y[i], b = y[i + h];
        y[i] = a + b;
        y[i + h] = a - b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < 128; i += 64)
        output[head * 128 + i] = bfloat((y[i] * 0x1.6a09e6p-4f) * float(signs[i]));
}
