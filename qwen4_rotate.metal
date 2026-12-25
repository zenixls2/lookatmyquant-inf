#include <metal_stdlib>
using namespace metal;

// 0abf32d8cfdf runtime_cuda/qwen4/codec.py:unpack_signs_np.
inline float packed_sign(device const uchar *bits, uint i) {
    return (bits[i >> 3] & (1u << (i & 7))) ? 1.0f : -1.0f;
}

// runtime_mlx/lamq.py:_ROT_SRC, specialized to A=n, p=1, Pm=[1].
// The two narrow casts are the adjacent NativeCold.forward boundaries.
#ifdef Q4_DEVICE_ROTATE
#define qwen4_rotate qwen4_rotate_device
#endif
kernel void qwen4_rotate(device const uchar *src [[buffer(0)]],
                         device const uchar *slab [[buffer(1)]],
                         device uchar *dst [[buffer(2)]],
#ifdef Q4_DEVICE_ROTATE
                         device const uint *ids [[buffer(3)]],
                         device const uint *map [[buffer(4)]],
                         constant uint &mode [[buffer(5)]],
#else
                         constant ulong *offsets [[buffer(3)]],
                         constant uint &mode [[buffer(4)]],
#endif
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup float buf[2048];
    const uint n = mode == 0 ? 1024 : mode == 1 ? 512 : 2048;
    const uint base = row * n;
#ifdef Q4_DEVICE_ROTATE
    const uint expert = ids[row];
    const uint cold = ~0u - 1u;
    const uint entry = expert < 256 ? map[expert] : cold;
    if (entry == cold) {
        // SwiGLU consumes every GU row; leave cold route destinations alone.
        if (mode == 0)
            for (uint i = lane; i < n; i += 256)
                ((device bfloat *)dst)[base+i] = bfloat(0.0f);
        return;
    }
    const ulong offset = entry == ~0u ? ~0ul : ulong(entry);
#else
    const ulong offset = offsets[row];
#endif
    if (offset == ~0ul) {
        for (uint i = base + lane; i < base + n; i += 256) {
            if (mode == 0)
                ((device bfloat *)dst)[i] = bfloat(((device const float *)src)[i]);
            else
                ((device uint *)dst)[i] = ((device const uint *)src)[i];
        }
        return;
    }
    device const uchar *bits = slab + offset;
    for (uint i = lane; i < n; i += 256) {
        if (mode == 1)
            buf[i] = float(((device const bfloat *)src)[base+i]) * packed_sign(bits, i);
        else
            buf[i] = ((device const float *)src)[base+i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < n; h <<= 1) {
        for (uint j = lane; j < n/2; j += 256) {
            const uint lo = (j/h)*2*h + j%h;
            const float a = buf[lo], b = buf[lo+h];
            buf[lo] = a + b;
            buf[lo+h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float norm = rsqrt(float(n));
    for (uint i = lane; i < n; i += 256) {
        float acc = 0.0f;
        acc += buf[i] * 1.0f;
        acc *= norm;
        if (mode == 1) {
            ((device half *)dst)[base+i] = half(acc);
        } else {
            acc *= packed_sign(bits, i);
            if (mode == 0) ((device bfloat *)dst)[base+i] = bfloat(acc);
            else ((device float *)dst)[base+i] = acc;
        }
    }
}
