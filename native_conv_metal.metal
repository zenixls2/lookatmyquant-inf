#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

struct ConvConfig {
    uint tokens, channels, tap_count, capacity, old;
    uint heads, hidden, residual;
    float scale;
    uint ring_rows;
};

inline uint conv_history_row(constant ConvConfig &c, uint pos) {
    return c.ring_rows ? pos%c.ring_rows : pos;
}

kernel void native_conv_project(
    device const float *input [[buffer(3)]],
    device const float *weight [[buffer(4)]],
    device float *taps [[buffer(5)]],
    constant ConvConfig &c [[buffer(8)]],
    uint i [[thread_position_in_grid]]) {
    uint rows = c.heads*c.tap_count;
    uint t = i/rows, r = i%rows;
    float acc = 0.0f;
    for (uint j=0; j<c.hidden; ++j)
        acc += input[t*c.hidden+j]*weight[r*c.hidden+j];
    taps[i] = acc;
}

// MLX GEMV assigns four adjacent K elements to each lane per stripe.
// Split partitions are interleaved at 128-element boundaries.
inline float native_conv_project_chunk4(device const float *x, device const float *w,
    uint hidden, uint lane, uint partition, uint partitions) {
    float acc = 0.0f;
    uint stride = partitions*128;
    uint full = hidden/stride;
    uint offset = partition*128+lane*4;
    for (uint stripe=0; stripe<full; ++stripe) {
        uint j = stripe*stride+offset;
        for (uint k=0; k<4; ++k)
            acc += x[j+k]*w[j+k];
    }
    uint tail = hidden%stride;
    if (offset<tail) {
        uint j = full*stride+offset;
        for (uint k=0; k<4 && k<tail-offset; ++k)
            acc += x[j+k]*w[j+k];
    }
    return acc;
}

#if defined(__METAL_VERSION__)
// One complete SIMD group per token/head/tap row; lanes read contiguous
// hidden elements and reduce their FP32 partial sums into one tap.
kernel void native_conv_project_simd(
    device const float *input [[buffer(3)]],
    device const float *weight [[buffer(4)]],
    device float *taps [[buffer(5)]],
    constant ConvConfig &c [[buffer(8)]],
    uint i [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint rows = c.heads*c.tap_count;
    device const float *x = input+(i/rows)*c.hidden;
    device const float *w = weight+(i%rows)*c.hidden;
    float acc = 0.0f;
    uint full = c.hidden/32;
    for (uint stripe=0; stripe<full; ++stripe) {
        uint j = stripe*32+lane;
        acc += x[j]*w[j];
    }
    if (lane<c.hidden%32) {
        uint j = full*32+lane;
        acc += x[j]*w[j];
    }
    acc = simd_sum(acc);
    if (lane==0) taps[i] = acc;
}

inline float native_conv_project_tree(float acc) {
    for (ushort offset=16; offset>=1; offset>>=1)
        acc += simd_shuffle_down(acc,offset);
    return acc;
}

kernel void native_conv_project_simd_chunk4(
    device const float *input [[buffer(3)]],
    device const float *weight [[buffer(4)]],
    device float *taps [[buffer(5)]],
    constant ConvConfig &c [[buffer(8)]],
    uint i [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint rows = c.heads*c.tap_count;
    device const float *x = input+(i/rows)*c.hidden;
    device const float *w = weight+(i%rows)*c.hidden;
    float acc = native_conv_project_tree(native_conv_project_chunk4(x,w,c.hidden,lane,0,1));
    if (lane==0) taps[i] = acc;
}

// MLX's long-K, narrow-output GEMV uses BN=8, SN=32, TN=4:
// eight interleaved K partitions, each reduced by a descending shuffle
// tree, then accumulated in increasing partition order.
kernel void native_conv_project_simd_split8(
    device const float *input [[buffer(3)]],
    device const float *weight [[buffer(4)]],
    device float *taps [[buffer(5)]],
    constant ConvConfig &c [[buffer(8)]],
    uint i [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint partition [[simdgroup_index_in_threadgroup]]) {
    uint rows = c.heads*c.tap_count;
    device const float *x = input+(i/rows)*c.hidden;
    device const float *w = weight+(i%rows)*c.hidden;
    threadgroup float partial[8];
    float acc = native_conv_project_tree(native_conv_project_chunk4(x,w,c.hidden,lane,partition,8));
    if (lane==0) partial[partition] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partition==0 && lane==0) {
        for (uint p=1; p<8; ++p) acc += partial[p];
        taps[i] = acc;
    }
}
#endif

kernel void native_conv_apply(
    device const float *input [[buffer(0)]],
    device float *history [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device const float *taps [[buffer(5)]],
    device const float *residual [[buffer(6)]],
    device float *output [[buffer(7)]],
    constant ConvConfig &c [[buffer(8)]],
    constant uint &fused_append [[buffer(9)]],
    uint i [[thread_position_in_grid]]) {
    uint t = i/c.channels, ch = i%c.channels;
    uint pos = c.old+t;
    float acc = 0.0f;
    for (uint k=0; k<c.tap_count; ++k) {
        uint lag = c.heads ? k : c.tap_count-1-k;
        float x = 0.0f;
        if (lag <= pos) {
            uint row = pos-lag;
            x = row < c.old ? history[conv_history_row(c,row)*c.channels+ch] :
                              input[(row-c.old)*c.channels+ch];
        }
        float w = weight[k*c.channels+ch];
        if (c.heads)
            w += taps[(t*c.heads+ch/(c.channels/c.heads))*c.tap_count+k];
        acc += x*w;
    }
    float value = (acc+input[i])*c.scale;
    if (c.residual) value += residual[i];
    output[i] = value;
    // All history reads above are strictly below old; each lane owns one
    // unique suffix element. Current-visit reads always use input instead.
    if (fused_append) history[conv_history_row(c,pos)*c.channels+ch] = input[i];
}

kernel void native_conv_append(
    device const float *input [[buffer(0)]],
    device float *history [[buffer(1)]],
    constant ConvConfig &c [[buffer(8)]],
    uint i [[thread_position_in_grid]]) {
    history[conv_history_row(c,c.old+i/c.channels)*c.channels+i%c.channels] = input[i];
}
