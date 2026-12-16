#include <metal_stdlib>
using namespace metal;

// runtime_mlx/qwen4/model.py @ 0abf32d8: _packed_matvec_mx, _post.
// Format is LM bit width, 12 for RTR4, or 0 for NVFP4R.
kernel void qwen4_hc_project_rotate(device const bfloat *x [[buffer(0)]],
    device const char *signs [[buffer(1)]],device float *rot [[buffer(2)]],
    constant uint2 &config [[buffer(3)]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float buf[8192];
    uint n=config.x, width=config.y ? n : 16;
    for (uint i=tid;i<n;i+=256) buf[i]=float(x[i])*float(signs[i%width]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h=1;h<width;h*=2) {
        for (uint j=tid;j<n/2;j+=256) {
            uint i=j/h*2*h+j%h;
            float a=buf[i],b=buf[i+h];
            buf[i]=a+b;
            buf[i+h]=a-b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=tid;i<n;i+=256) {
        float a=buf[i]*rsqrt(float(width));
        rot[i]=config.y ? float(half(a)) : a;
    }
}

// lamq.py: LM stream is forward, RTR states are reverse-order sliding
// windows seeded with zero at the start of each row. No read-ahead padding.
inline uint hc_index(device const uint *p,uint n,uint fmt,uint i) {
    uint bits=fmt==12 ? 4 : fmt;
    uint bit=fmt==12 ? (n-1-i)*4 : i*bits;
    uint w=bit/32, shift=bit%32;
    uint v=p[w]>>shift;
    if (shift+fmt>32 && w+1<n*bits/32) v|=p[w+1]<<(32-shift);
    return v&((1u<<fmt)-1);
}

constant float hc_e2m1[16]={0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
inline float hc_e4m3(uint v) {
    if ((v&127)==127) return 0;
    uint e=(v>>3)&15,m=v&7;
    float a=e ? as_type<float>(((e+120)<<23)|(m<<20)) : float(m)*0x1p-9f;
    return v&128 ? -a : a;
}

// One SIMD group per output. Only the activation scratch is materialized.
kernel void qwen4_hc_project_dot(device const float *rot [[buffer(0)]],
    device const uint *codes [[buffer(1)]],device const uchar *scales [[buffer(2)]],
    device const float *lut [[buffer(3)]],device const half *post [[buffer(4)]],
    device bfloat *out [[buffer(5)]],constant uint2 &config [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint n=config.x,fmt=config.y;
    float sum=0;
    if (fmt) {
        device const uint *p=codes+row*(n/32)*(fmt==12 ? 4 : fmt);
        float scale=float(((device const half *)scales)[row]);
        for (uint i=lane;i<n;i+=32) {
            float a=lut[hc_index(p,n,fmt,i)];
            if (fmt>=6) a=float(half(a));
            sum=fma(rot[i],fmt>=6 ? a : a*scale,sum);
        }
        sum=simd_sum(sum);
        if (fmt>=6) sum*=scale;
    } else {
        device const uchar *p=(device const uchar *)codes;
        for (uint i=lane;i<n;i+=32) {
            uint j=row*n+i;
            uint idx=(p[j/2]>>((i%2)*4))&15;
            float weight=hc_e2m1[idx]*hc_e4m3(scales[j/16])*lut[0];
            sum=fma(rot[i],weight,sum);
        }
        sum=float(bfloat(simd_sum(sum)))*float(post[row]);
    }
    if (!lane) out[row]=bfloat(sum);
}
