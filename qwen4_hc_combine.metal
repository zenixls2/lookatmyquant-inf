#include <metal_stdlib>
using namespace metal;

// runtime_mlx/qwen4/model.py: B=T=1, C=4, H=2048. Dispatch C*H threads.
kernel void qwen4_hc_tile(
    device const bfloat *embedding [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    out[i] = embedding[i % 2048];
}

kernel void qwen4_hc_add(
    device const bfloat *lhs [[buffer(0)]],
    device const bfloat *rhs [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    out[i] = bfloat(float(lhs[i]) + float(rhs[i]));
}

kernel void qwen4_hc_combine(
    device const bfloat *hyper_in [[buffer(0)]],
    device const bfloat *delta [[buffer(1)]],
    device const bfloat *inj [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    // _hc_combine_c: round the broadcast product before the residual add.
    const bfloat update = bfloat(float(delta[i % 2048]) * float(inj[i / 2048]));
    out[i] = bfloat(float(hyper_in[i]) + float(update));
}
