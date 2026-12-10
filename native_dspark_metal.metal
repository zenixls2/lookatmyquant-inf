#include "native_dflash2_metal.metal"
// BF16 rounding at the same activation boundaries as the MLX dense drafter.
inline float ds_bf(float x) {
    uint u = as_type<uint>(x);
    return as_type<float>((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
}
kernel void ds_round(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    x[i] = ds_bf(x[i]);
}
kernel void ds_init(device const float *anchor [[buffer(0)]],
                    device const ushort *mask [[buffer(1)]], device float *x [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    x[i] = i < 2304 ? ds_bf(anchor[i]) : bf(mask[i % 2304]);
}
kernel void ds_mix(device const float *taps [[buffer(0)]], device const float *alpha [[buffer(1)]],
                   device float *out [[buffer(2)]], constant uint &rowOffset [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    float v = 0;
    for (uint t = 0; t < 4; ++t)
        v += taps[(rowOffset + i / 2304) * 9216 + t * 2304 + i % 2304] * alpha[t];
    out[i] = v;
}
kernel void ds_rope(device float *x [[buffer(0)]], constant uint2 &p [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    uint j = i % 64, h = i / 64;
    float theta = float(p.y + h / p.x) * exp(-log(1000000.f) * float(j) / 64.f);
    float a = x[h * 128 + j], b = x[h * 128 + j + 64];
    x[h * 128 + j] = float(half(ds_bf(a * cos(theta) - b * sin(theta))));
    x[h * 128 + j + 64] = float(half(ds_bf(b * cos(theta) + a * sin(theta))));
}
kernel void ds_half(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    x[i] = float(half(x[i]));
}
kernel void ds_add(device float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    x[i] = ds_bf(x[i] + y[i]);
}
kernel void ds_swiglu(device float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    x[i] = ds_bf(ds_bf(x[i] / (1 + exp(-x[i]))) * y[i]);
}
// Chunked stable softmax: eight SIMD groups compute score tiles, and the
// first 128 threads reduce the value numerator. No length-dependent scratch.
kernel void ds_attention(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]], device float *out [[buffer(3)]],
                         constant uint2 &p [[buffer(4)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[1024], partial[8];
    threadgroup float maximum, denominator, previous_scale;
    uint kh = (group % 24) / 3;
    float4 query;
    for (uint j = 0; j < 4; ++j)
        query[j] = q[group * 128 + lane + j * 32];
    if (tid == 0) {
        maximum = -INFINITY;
        denominator = 0;
    }
    float acc = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint start = p.x; start < p.y; start += 1024) {
        uint n = min(1024u, p.y - start);
        float hi = -INFINITY;
        for (uint t = sg; t < n; t += 8) {
            uint base = (start + t) * 1024 + kh * 128;
            float s = 0;
            for (uint j = 0; j < 4; ++j)
                s += query[j] * k[base + lane + j * 32];
            s = simd_sum(s) * 0.08838834764831845f;
            hi = max(hi, s);
            if (lane == 0)
                scores[t] = s;
        }
        if (lane == 0)
            partial[sg] = hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float m = maximum;
            for (uint j = 0; j < 8; ++j)
                m = max(m, partial[j]);
            previous_scale = exp(maximum - m);
            maximum = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0;
        for (uint t = tid; t < n; t += 256) {
            float w = exp(scores[t] - maximum);
            scores[t] = w;
            sum += w;
        }
        sum = simd_sum(sum);
        if (lane == 0)
            partial[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            denominator *= previous_scale;
            for (uint j = 0; j < 8; ++j)
                denominator += partial[j];
        }
        if (tid < 128) {
            acc *= previous_scale;
            for (uint t = 0; t < n; ++t)
                acc += scores[t] * v[(start + t) * 1024 + kh * 128 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 128)
        out[group * 128 + tid] = ds_bf(float(half(acc / denominator)));
}
kernel void ds_markov_input(device const float *state [[buffer(0)]],
                            device const uint *token [[buffer(1)]],
                            device const ushort *embedding [[buffer(2)]],
                            device const float *h [[buffer(3)]],
                            device const float *ctx [[buffer(4)]], device float *out [[buffer(5)]],
                            constant uint &step [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i < 256)
        out[i] = state[i];
    else if (i < 512)
        out[i] = bf(embedding[min(token[0], 201023u) * 256 + i - 256]);
    else if (i < 2816)
        out[i] = h[step * 2304 + i - 512];
    else
        out[i] = ctx[i - 2816];
}
kernel void ds_rnn(device float *state [[buffer(0)]], device const float *proj [[buffer(1)]],
                   device const ushort *bias [[buffer(2)]], device float *latent [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    float gate = 1 / (1 + exp(-(proj[i] + bf(bias[i]))));
    state[i] = gate * state[i] + (1 - gate) * tanh(proj[i + 256] + bf(bias[i + 256]));
    latent[i] = tanh(proj[i + 512] + bf(bias[i + 512]));
}
kernel void ds_predict(device const float *h [[buffer(0)]], device const float *delta [[buffer(1)]],
                       device const ushort *bias [[buffer(2)]], device float *out [[buffer(3)]],
                       constant uint &step [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    out[i] = h[step * 2304 + i] + (delta[i] + bf(bias[i]));
}
