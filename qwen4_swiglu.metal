#include <metal_stdlib>
using namespace metal;
#include "lamq_moe.metalh"

// Qwen4 0abf32d8 _pc_swiglu_c casts GU to the MoE activation dtype
// at the call site. This variant targets the BF16 embedding/HC path.
kernel void qwen4_swiglu(device const bfloat *gu [[buffer(0)]],
                         device bfloat *mid [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    const uint j = (i / 512) * 1024 + i % 512;
    const bfloat x = gu[j];
    // MLX v0.32.5 unary_ops.h Sigmoid + bf16_math.h: precise exp
    // computes in float but returns BF16 before the add and reciprocal.
    mid[i] = lamq_swiglu(x,x,gu[j+512]);
}
