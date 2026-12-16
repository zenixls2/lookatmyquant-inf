#include <metal_stdlib>
using namespace metal;

// Pinned payload-relative offsets, in head_meta order after b0.
struct HeadBucket { uint first, codes, scales, signs, lut, bits; };
constant HeadBucket buckets[] = {
    {    33,163318206,162799104,163295678,  448,8},
    {   289,163842494,163165118,163301822,  448,8},
    {   545,164366782,163165630,163303870,  448,8},
    {  1057,165415358,163166654,163305918,  448,8},
    {  2081,167512510,163168702,163307966,  448,8},
    {  4129,171706814,163172798,163310014,  192,6},
    {  8225,177998270,163180990,163312062,  192,6},
    { 16417,111142400,163197374,163314110,50624,4},
    { 32801,127985152,163230142,163316158,50624,4},
    { 65569,     1156,162799616,163297726,34240,3},
    {131105, 50594948,162930688,163299774,17856,2}
};

kernel void qwen4_head_prepare(device const uchar *packed [[buffer(0)]],
                               device half *rot [[buffer(2)]],
                               device const bfloat *x [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               uint g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float buf[2048];
    device const uchar *data = packed + 3816;
    if (g >= 11) {
        // _dense_linear: zero-padded activation tile, BF16 output before
        // promotion. Only the first SIMD group handles each 8-row tile.
        if (tid >= 32) return;
        uint base = (g-11)*8;
        device const bfloat *w = (device const bfloat *)(data+162663936);
        simdgroup_float8x8 sum = simdgroup_float8x8(0.0f);
        for (uint k=0;k<2048;k+=8) {
            for (uint i=tid;i<64;i+=32) {
                buf[i] = i<8 ? float(x[k+i]) : 0.0f;
                uint r = base+i/8;
                buf[64+i] = r<33 ? float(w[r*2048+k+i%8]) : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 a,b;
            simdgroup_load(a,buf,8);
            simdgroup_load(b,buf+64,8,ulong2(0),true);
            simdgroup_multiply_accumulate(sum,a,b,sum);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(sum,buf,8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<8 && base+tid<33) out[base+tid]=float(bfloat(buf[tid]));
        return;
    }
    device const char *sign = (device const char *)(data+buckets[g].signs);
    for (uint i=tid;i<2048;i+=256) buf[i]=float(x[i])*float(sign[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h=1;h<2048;h<<=1) {
        for (uint j=tid;j<1024;j+=256) {
            uint i=j+(j & ~(h-1));
            float a=buf[i], b=buf[i+h];
            buf[i]=a+b;
            buf[i+h]=a-b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=tid;i<2048;i+=256) rot[g*2048+i]=half(buf[i]*rsqrt(2048.0f));
}

inline uint head_index(device const uchar *p,uint bits,uint i) {
    // LM payloads are byte aligned only. Four LM6 fields span three bytes.
    if (bits==8) return p[i];
    if (bits==6) {
        uint j=(i>>2)*3;
        uint v=uint(p[j]) | (uint(p[j+1])<<8) | (uint(p[j+2])<<16);
        return (v>>((i&3)*6))&63;
    }
    uint pos=(2047-i)*bits, w=pos>>5, shift=pos&31;
    device const uint *words=(device const uint *)p;
    uint v=words[w]>>shift;
    if (shift>20 && w+1<bits*64) v|=words[w+1]<<(32-shift);
    return v&4095;
}

kernel void qwen4_head(device const uchar *packed [[buffer(0)]],
                       device const uchar *tables [[buffer(1)]],
                       device const half *rot [[buffer(2)]],
                       device float *out [[buffer(4)]],
                       constant uint &lanes [[buffer(5)]],
                       uint tid [[thread_position_in_grid]]) {
    uint dst=33+tid/lanes, sub=tid%lanes;
    if (dst>=248320) return;
    uint g=0;
    while (g<10 && dst>=buckets[g+1].first) ++g;
    HeadBucket d=buckets[g];
    uint row=dst-d.first;
    device const uchar *data=packed+3816;
    device const uchar *p=data+d.codes+row*d.bits*256;
    device const float *lut=(device const float *)(tables+520+d.lut);
    device const half4 *x=(device const half4 *)(rot+2048*g);
    // M5 specevolve_kernels._ds_vector vs fast_kernels._emit_decode_ch16.
    float4 acc=0;
    float v=0;
    for (uint c=sub;c<128;c+=lanes) {
        half hs=0;
        #pragma unroll
        for (uint j=0;j<4;++j) {
            half4 w;
            #pragma unroll
            for (uint k=0;k<4;++k) w[k]=half(lut[head_index(p,d.bits,c*16+j*4+k)]);
            half4 a=x[c*4+j];
            if (lanes==8) acc=fma(float4(w),float4(a),acc);
            else if (d.bits==2 || d.bits==3) {
                hs+=dot(w.xy,a.xy);
                hs+=dot(w.zw,a.zw);
            } else hs+=dot(w,a);
        }
        v+=float(hs);
    }
    if (lanes==8) v=(acc.x+acc.y)+(acc.z+acc.w);
    else v+=simd_shuffle_xor(v,8u);
    v+=simd_shuffle_xor(v,4u);
    v+=simd_shuffle_xor(v,2u);
    v+=simd_shuffle_xor(v,1u);
    if (!sub) out[dst]=v*float(((device const half *)(data+d.scales))[row]);
}
