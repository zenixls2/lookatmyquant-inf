#include <metal_stdlib>
using namespace metal;

// One 2048-channel HC group per threadgroup. Match row_reduce_looped:
// four consecutive terms per thread, then 16 SIMD group totals.
inline float ple_sum(float x, threadgroup float *scratch, uint sg, uint lane) {
    x = simd_sum(x);
    if (!lane) scratch[sg] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        x = simd_sum(lane < 16 ? scratch[lane] : 0.0f);
        if (!lane) scratch[16] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = scratch[16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

inline float ple_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return x < 0 ? y : 1.0f - y;
}

kernel void qwen4_ple_conv(
    device bfloat *hidden [[buffer(0)]],
    device const bfloat *key [[buffer(1)]],
    device const bfloat *value [[buffer(2)]],
    device const bfloat *norm_key [[buffer(3)]],
    device const bfloat *norm_query [[buffer(4)]],
    device const bfloat *norm_conv [[buffer(5)]],
    device const bfloat *weights [[buffer(6)]],
    device bfloat *history [[buffer(7)]],
    constant uint &oldest [[buffer(8)]],
    uint i [[thread_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[17];
    float kk = 0, qq = 0;
    for (uint j=0;j<4;++j) {
        float k = float(key[4*i+j]), q = float(hidden[4*i+j]);
        kk += k*k;
        qq += q*q;
    }
    float kr = metal::precise::rsqrt(ple_sum(kk,scratch,sg,lane)/2048.0f + 1e-6f);
    float qr = metal::precise::rsqrt(ple_sum(qq,scratch,sg,lane)/2048.0f + 1e-6f);
    float dot = 0;
    for (uint j=0;j<4;++j) {
        uint c = 4*i+j;
        bfloat k = bfloat((float(key[c])*kr)*(1.0f+float(norm_key[c])));
        bfloat q = bfloat((float(hidden[c])*qr)*(1.0f+float(norm_query[c])));
        dot += float(k)*float(q);
    }
    float score = ple_sum(dot,scratch,sg,lane)/metal::precise::sqrt(2048.0f);
    float gate = ple_sigmoid(metal::sign(score) *
        metal::precise::sqrt(metal::max(metal::abs(score),1e-6f)));
    bfloat gv[4];
    float vv = 0;
    for (uint j=0;j<4;++j) {
        gv[j] = bfloat(gate*float(value[(4*i+j)%2048]));
        vv += float(gv[j])*float(gv[j]);
    }
    float vr = metal::precise::rsqrt(ple_sum(vv,scratch,sg,lane)/2048.0f + 1e-6f);
    for (uint j=0;j<4;++j) {
        uint c = 4*i+j;
        bfloat current = bfloat((float(gv[j])*vr)*(1.0f+float(norm_conv[c])));
        // Only write the spare row. Committing advances oldest by one;
        // rejecting leaves the same nine committed rows for the retry.
        history[((oldest+9)%10)*8192+c] = current;
        float v = 0;
        for (uint t=0;t<3;++t)
            v += float(history[((oldest+3*t)%10)*8192+c])*float(weights[4*c+t]);
        v += float(current)*float(weights[4*c+3]);
        bfloat conv = bfloat(v*ple_sigmoid(v));
        bfloat delta = bfloat(float(gv[j])+float(conv));
        hidden[c] = bfloat(float(hidden[c])+float(delta));
    }
}
