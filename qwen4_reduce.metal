#include <metal_stdlib>
using namespace metal;
#include "lamq_moe.metalh"

// 0abf32d8cfdf runtime_mlx/qwen4/model.py:205-207, 1024-33, 1055-63.
// MLX v0.32.5 compile.cpp:is_fusable excludes Reduce, so products round
// independently. backend/metal/reduce.cpp:629-638,959-961 selects 32x8
// for contiguous [N,8,2048] when max threads >=256. In reduction/reduce_col.h
// col_reduce_small each y adds one value to +0, then y=0 folds y=1..7.
kernel void qwen4_reduce(device const float *routes [[buffer(0)]],
                         device const float *top_w [[buffer(1)]],
                         device const bfloat *gated [[buffer(2)]],
                         device bfloat *out [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    const uint first = (i / 2048) * 8;
    const uint col = i % 2048;
    float total = lamq_mix_experts<2048>(routes+first*2048+col,top_w+first,8);
    const bfloat routed = bfloat(total);
    out[i] = bfloat(float(routed) + float(gated[i]));
}
