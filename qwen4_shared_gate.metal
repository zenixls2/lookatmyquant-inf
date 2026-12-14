#include <metal_stdlib>
using namespace metal;

// MLX v0.32.5 matmul.cpp and dot.h: contiguous M=N=batch=1, K=2048.
// One partial, so omit the final singleton float sum. Bit parity unverified.
kernel void qwen4_shared_gate(
    device const bfloat4 *x [[buffer(0)]],
    device const bfloat4 *w [[buffer(1)]],
    device const bfloat *down [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[16];
    threadgroup bfloat gate;
    float4 c = 0.0f;
    // 32 items per thread, 8 per load. Only two SIMD groups have data.
    // Each SIMD group owns a disjoint 1024-element span.
    const uint end = min((sg + 1u) * 1024u, 2048u);
    for (uint i = sg * 1024 + lane * 8; i < end; i += 256) {
        c += float4(x[i / 4]) * float4(w[i / 4]);
        c += float4(x[i / 4 + 1]) * float4(w[i / 4 + 1]);
    }
    float sum = simd_sum(c.x + c.y + c.z + c.w);
    if (!lane) partials[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) {
        sum = simd_sum(partials[tid]);
        if (!tid) {
            // Scalar copy to BF16, then unary_ops.h Sigmoid.
            const bfloat z = bfloat(sum);
            const bfloat e = bfloat(metal::precise::exp(metal::abs(float(z))));
            const bfloat y = 1 / (1 + e);
            gate = z < 0 ? y : 1 - y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 2048; i += 512)
        out[i] = gate * down[i];
}
