#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
inline float bf(ushort x) { return as_type<float>(uint(x) << 16); }
struct Projection {
    uint rows, n, k, offset;
};
// One SIMD group per output channel; reuse each weight across eight input rows.
kernel void df_project(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                       device float *y [[buffer(2)]], constant Projection &p [[buffer(3)]],
                       uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    uint col = group.x * 4 + sg, first = group.y * 8;
    if (col >= p.n)
        return;
    float acc[8] = {};
    for (uint j = lane; j < p.k; j += 32) {
        float v = bf(w[col * p.k + j]);
        for (uint r = 0; r < 8 && first + r < p.rows; ++r)
            acc[r] += v * x[(first + r) * p.k + j];
    }
    for (uint r = 0; r < 8 && first + r < p.rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0)
            y[p.offset + (first + r) * p.n + col] = sum;
    }
}
kernel void df_project_q4(device const float *x [[buffer(0)]], device const uint *w [[buffer(1)]],
                          device float *y [[buffer(2)]], constant Projection &p [[buffer(3)]],
                          device const float2 *affine [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    uint col = group.x * 4 + sg, first = group.y * 8;
    if (col >= p.n)
        return;
    float acc[8] = {};
    for (uint j = lane; j < p.k / 8; j += 32) {
        uint packed = w[col * (p.k / 8) + j];
        float2 a = affine[col * (p.k / 64) + j / 8];
        for (uint i = 0; i < 8; ++i) {
            float v = float((packed >> (4 * i)) & 15) * a.x + a.y;
            for (uint r = 0; r < 8 && first + r < p.rows; ++r)
                acc[r] += v * x[(first + r) * p.k + 8 * j + i];
        }
    }
    for (uint r = 0; r < 8 && first + r < p.rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0)
            y[p.offset + (first + r) * p.n + col] = sum;
    }
}
// Context GEMM: four SIMD groups cooperate on a 32x32 output tile.
// Inputs and dequantized weights stay FP32, including matrix accumulators.
template <bool Packed, typename Weight>
inline void project_context(device const float *x, device const Weight *w, device float *y,
                            constant Projection &p, device const float2 *affine,
                            uint2 group, uint tid, uint sg,
                            threadgroup float *xs, threadgroup float *ws,
                            threadgroup float *ys) {
    const uint first = group.y * 32, col = group.x * 32;
    const uint rm = (sg / 2) * 16, cn = (sg % 2) * 16;
    simdgroup_float8x8 acc[2][2];
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 2; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k = 0; k < p.k; k += 32) {
        for (uint i = tid; i < 1024; i += 128) {
            uint r = i / 32, j = i % 32;
            xs[i] = first + r < p.rows ? x[(first + r) * p.k + k + j] : 0.f;
        }
        if (Packed) {
            uint c = tid / 4, j = (tid % 4) * 8;
            uint packed = w[(col + c) * (p.k / 8) + (k + j) / 8];
            float2 a = affine[(col + c) * (p.k / 64) + k / 64];
            for (uint i = 0; i < 8; ++i)
                ws[c * 32 + j + i] = float((packed >> (4 * i)) & 15) * a.x + a.y;
        } else {
            for (uint i = tid; i < 1024; i += 128) {
                uint c = i / 32, j = i % 32;
                ws[i] = bf(w[(col + c) * p.k + k + j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint r = 0; r < 2; ++r)
                simdgroup_load(a[r], xs + (rm + r * 8) * 32 + j, 32);
            for (uint c = 0; c < 2; ++c)
                simdgroup_load(b[c], ws + (cn + c * 8) * 32 + j, 32, ulong2(0), true);
            for (uint r = 0; r < 2; ++r)
                for (uint c = 0; c < 2; ++c)
                    simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 2; ++r)
        for (uint c = 0; c < 2; ++c)
            simdgroup_store(acc[r][c], ys + (rm + r * 8) * 32 + cn + c * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024; i += 128) {
        uint r = i / 32, c = i % 32;
        if (first + r < p.rows)
            y[p.offset + (first + r) * p.n + col + c] = ys[i];
    }
}
kernel void df_project_context(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                               device float *y [[buffer(2)]], constant Projection &p [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[1024], ws[1024], ys[1024];
    project_context<false>(x, w, y, p, nullptr, group, tid, sg, xs, ws, ys);
}
kernel void df_project_context_q4(device const float *x [[buffer(0)]], device const uint *w [[buffer(1)]],
                                  device float *y [[buffer(2)]], constant Projection &p [[buffer(3)]],
                                  device const float2 *affine [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[1024], ws[1024], ys[1024];
    project_context<true>(x, w, y, p, affine, group, tid, sg, xs, ws, ys);
}
// Eight-row projection: a SIMD group computes an 8-channel x 8-row tile
// (W * X^T). As in MLX Steel's 8x8 fragment layout, each lane holds two
// adjacent columns. Permute K so a lane loads each packed word only once,
// and use four MMA operations over its eight nibbles without shared memory.
template <bool Packed, typename Weight>
inline void project_block(device const float *x, device const Weight *w, device float *y,
                          constant Projection &p, device const float2 *affine,
                          uint2 group, uint lane, uint sg) {
    uint fm = ((lane / 4) & 4) + ((lane / 2) % 4);
    uint fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    uint col = group.x * 32 + sg * 8 + fm;
    uint first = group.y * 8;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k = 0; k < p.k; k += 32) {
        uint packed = 0;
        float2 a = float2(0);
        if (Packed) {
            packed = w[col * (p.k / 8) + (k + fn * 4) / 8];
            a = affine[col * (p.k / 64) + k / 64];
        }
        for (uint i = 0; i < 4; ++i) {
            simdgroup_float8x8 wm, xm;
            float2 weights;
            if (Packed) {
                weights = float2((packed >> (8 * i)) & 15, (packed >> (8 * i + 4)) & 15) * a.x + a.y;
            } else {
                uint j = col * p.k + k + fn * 4 + 2 * i;
                weights = float2(bf(w[j]), bf(w[j + 1]));
            }
            uint j = k + (fm / 2) * 8 + fm % 2 + 2 * i;
            float2 inputs = float2(0);
            if (first + fn < p.rows)
                inputs.x = x[(first + fn) * p.k + j];
            if (first + fn + 1 < p.rows)
                inputs.y = x[(first + fn + 1) * p.k + j];
            reinterpret_cast<thread float2 &>(wm.thread_elements()) = weights;
            reinterpret_cast<thread float2 &>(xm.thread_elements()) = inputs;
            simdgroup_multiply_accumulate(acc, wm, xm, acc);
        }
    }
    float2 out = reinterpret_cast<thread float2 &>(acc.thread_elements());
    if (first + fn < p.rows)
        y[p.offset + (first + fn) * p.n + col] = out.x;
    if (first + fn + 1 < p.rows)
        y[p.offset + (first + fn + 1) * p.n + col] = out.y;
}
kernel void df_project_block(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                             device float *y [[buffer(2)]], constant Projection &p [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    project_block<false>(x, w, y, p, nullptr, group, lane, sg);
}
kernel void df_project_block_q4(device const float *x [[buffer(0)]], device const uint *w [[buffer(1)]],
                                device float *y [[buffer(2)]], constant Projection &p [[buffer(3)]],
                                device const float2 *affine [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    project_block<true>(x, w, y, p, affine, group, lane, sg);
}
struct Norm {
    uint width, offset;
};
kernel void df_norm(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                    device float *y [[buffer(2)]], constant Norm &p [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint start = p.offset + row * p.width;
    float sum = 0;
    for (uint j = lane; j < p.width; j += 32)
        sum += x[start + j] * x[start + j];
    float scale = rsqrt(simd_sum(sum) / float(p.width) + 1e-6f);
    for (uint j = lane; j < p.width; j += 32)
        y[start + j] = x[start + j] * scale * bf(w[j]);
}
struct Rope {
    uint heads, offset;
    ulong start;
};
kernel void df_rope(device float *x [[buffer(0)]], constant Rope &p [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    uint j = i % 64, h = i / 64;
    float theta = float(p.start + h / p.heads) * pow(10000.0f, -float(j) / 64.0f);
    uint a = p.offset + h * 128 + j;
    float u = x[a], v = x[a + 64], cs = cos(theta), sn = sin(theta);
    x[a] = u * cs - v * sn;
    x[a + 64] = u * sn + v * cs;
}
kernel void df_conv(device const float *x [[buffer(0)]], device const float *delta [[buffer(1)]],
                    device const ushort *base [[buffer(2)]], device float *y [[buffer(3)]],
                    constant uint &side [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint r = i / 2304, j = i % 2304, g = j / 16, d = r * 576 + side * 288, b = side * 4608;
    float v = (bf(base[b + j]) + delta[d + g]) * x[i];
    if (r)
        v += (bf(base[b + 2304 + j]) + delta[d + 144 + g]) * x[i - 2304];
    y[i] = v;
}
kernel void df_add(device float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    x[i] += y[i];
}
kernel void df_swiglu(device float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    x[i] = x[i] / (1 + exp(-x[i])) * y[i];
}
kernel void df_attention(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]], device float *out [[buffer(3)]],
                         constant uint &total [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[2048];
    threadgroup float partial[8];
    threadgroup float maximum, denominator;
    uint kh = (group % 32) / 4;
    float hi = -INFINITY;
    for (uint t = sg; t < total; t += 8) {
        float s = 0;
        for (uint j = lane; j < 128; j += 32)
            s += q[group * 128 + j] * k[t * 1024 + kh * 128 + j];
        s = simd_sum(s) * 0.08838834764831845f;
        hi = max(hi, s);
        if (lane == 0)
            scores[t] = s;
    }
    if (lane == 0)
        partial[sg] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float h = -INFINITY;
        for (uint j = 0; j < 8; ++j)
            h = max(h, partial[j]);
        maximum = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint t = tid; t < total; t += 256) {
        float s = exp(scores[t] - maximum);
        scores[t] = s;
        sum += s;
    }
    sum = simd_sum(sum);
    if (lane == 0)
        partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0;
        for (uint j = 0; j < 8; ++j)
            s += partial[j];
        denominator = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float s = 0;
        for (uint t = 0; t < total; ++t)
            s += scores[t] * v[t * 1024 + kh * 128 + tid];
        out[group * 128 + tid] = s / denominator;
    }
}
