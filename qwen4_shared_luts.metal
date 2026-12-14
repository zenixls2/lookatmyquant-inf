#include <metal_stdlib>
using namespace metal;

// Exact grids: 64, 256 or 4096 entries. Keep the checkpoint's scalar order.
kernel void qwen4_shared_luts(device const float *src [[buffer(0)]],
                             device half *dst [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    dst[i] = half(src[i]);
}
