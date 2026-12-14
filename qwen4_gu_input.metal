#include <metal_stdlib>
using namespace metal;

// 0abf32d8cfdf runtime_mlx/qwen4/model.py:813,994; lamq.py:_ROT_SRC, p=1.
// One group per referenced token. Low byte = token, upper bits = job mask.
#if defined(QWEN4_ATTN_OUT_INPUT)
#define Q4_WIDTH 4096
#define qwen4_gu_input qwen4_attn_out_input
#elif defined(QWEN4_SHARED_DOWN_INPUT)
#define Q4_WIDTH 512
#define qwen4_gu_input qwen4_shared_down_input
#else
#define Q4_WIDTH 2048
#endif
kernel void qwen4_gu_input(device const bfloat *x [[buffer(0)]],
                           device const char *signs [[buffer(1)]],
                           device half *out [[buffer(2)]],
                           constant uint *groups [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup float buf[Q4_WIDTH];
    const uint n = Q4_WIDTH, token = groups[row] & 255, mask = groups[row] >> 8;
    for (uint i = lane; i < n; i += 256)
        buf[i] = float(x[token*n+i]) * float(signs[i]);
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
        const half value = half(acc);
        for (uint bits = mask; bits; bits &= bits-1)
            out[ctz(bits)*n+i] = value;
    }
}
