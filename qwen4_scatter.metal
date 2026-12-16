#include <metal_stdlib>
using namespace metal;

// One group per packed job. Copy FP32 bit patterns without arithmetic.
kernel void qwen4_scatter(device const uint *packed_rows [[buffer(0)]],
                          device uint *routes [[buffer(1)]],
                          constant uint *slots [[buffer(2)]],
                          uint job [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    const uint dst = slots[job] * 2048;
    for (uint col = lane; col < 2048; col += 256)
        routes[dst + col] = packed_rows[job * 2048 + col];
}
