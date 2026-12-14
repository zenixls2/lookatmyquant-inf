#include <metal_stdlib>
using namespace metal;

// Offsets relative to the verified safetensors payloads. Bits = 0: dense
// BF16, 8: byte LM, 5: packed LM, 2..4: reverse trellis with 12-bit states.
struct EmbedBucket { uint codes, scales, signs, lut, bits; };
constant EmbedBucket buckets[] = {
    {173149696,         0,         0,     0, 0},
    {173803966, 173284864, 173781438,   448, 8},
    {174328254, 173650878, 173787582,   448, 8},
    {174852542, 173651390, 173789630,   448, 8},
    {175901118, 173652414, 173791678,   448, 8},
    {177998270, 173654462, 173793726,   448, 8},
    {182192574, 173658558, 173795774,   448, 8},
    {111109632, 173666750, 173797822,    64, 5},
    {121628160, 173683134, 173799870, 50624, 4},
    {138470912, 173715902, 173801918, 50624, 4},
    {     1156, 173285376, 173783486, 34240, 3},
    { 50594948, 173416448, 173785534, 17856, 2}
};

inline uint embed_index(device const uchar *codes, uint bits, uint i) {
    if (bits == 8) return codes[i];
    uint pos = (bits == 5 ? i : 2047 - i) * bits;
    uint w = pos >> 5, shift = pos & 31;
    device const uint *words = (device const uint *)codes;
    uint state = words[w] >> shift;
    // The final word is followed by implicit zeros, never the next row.
    if (shift && w + 1 < bits * 64) state |= words[w + 1] << (32 - shift);
    return state & (bits == 5 ? 31u : 4095u);
}

kernel void qwen4_embed(device const uchar *packed [[buffer(0)]],
                        device const uchar *tables [[buffer(1)]],
                        device const uint *token [[buffer(2)]],
                        device ushort *hidden [[buffer(3)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float y[2048];
    uint t = token[0];
    device const uchar *data = packed + 3816;
    uint b = t < 248320 ? data[190581182 + t] : 0;
    uint row = t < 248320 ? ((device const uint *)(data + 172156416))[t] : 0;
    EmbedBucket desc = buckets[b];
    if (b != 0) {
        device const uchar *codes = data + desc.codes + row * desc.bits * 256;
        device const float *lut = (device const float *)(tables + 520 + desc.lut);
        float scale = float(((device const half *)(data + desc.scales))[row]);
        for (uint i = tid; i < 2048; i += 256)
            y[i] = lut[embed_index(codes, desc.bits, i)] * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Match fwht_pow2_np: ascending strides, FP32, normalize only once.
        for (uint h = 1; h < 2048; h <<= 1) {
            for (uint j = tid; j < 1024; j += 256) {
                uint i = j + (j & ~(h - 1));
                float a = y[i], c = y[i + h];
                y[i] = a + c;
                y[i + h] = a - c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < 2048; i += 256) {
        ushort value = 0;
        if (b != 0) {
            float sign = float(((device const char *)(data + desc.signs))[i]);
            value = as_type<ushort>(bfloat((y[i] * 0x1.6a09e6p-6f) * sign));
        } else if (t < 248320) {
            value = ((device const ushort *)(data + desc.codes))[row * 2048 + i];
        }
        for (uint k = 0; k < 4; ++k) hidden[k * 2048 + i] = value;
    }
}
