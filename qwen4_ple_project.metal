#include <metal_stdlib>
using namespace metal;

// Packed order: key codes, both scale vectors, both signs, value codes.
kernel void qwen4_ple_project_prepare(device const uchar *packed [[buffer(0)]],
                                      device half *rot [[buffer(2)]],
                                      device const bfloat *x [[buffer(3)]],
                                      uint g [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float buf[2048];
    device const char *sign=(device const char *)(packed+4214784+2048*g);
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

// DenseStage T=1, total_out=10240 (<32768): 16 lanes per row on both
// paths. Apple10 uses float4 FMA; older devices accumulate half chunks.
kernel void qwen4_ple_project(device const uchar *packed [[buffer(0)]],
                              device const float *lut [[buffer(1)]],
                              device const half *rot [[buffer(2)]],
                              device bfloat *key [[buffer(4)]],
                              device bfloat *value [[buffer(5)]],
                              constant uint &evolved [[buffer(6)]],
                              uint tid [[thread_position_in_grid]]) {
    uint dst=tid/16, sub=tid%16;
    bool kv=dst<8192;
    device const half4 *x=(device const half4 *)(rot+(kv ? 0 : 2048));
    float4 acc=0;
    float v=0;
    for (uint c=sub;c<128;c+=16) {
        uint lo=0, hi=0;
        if (kv) {
            // Reverse RTR2 stream: a 12-bit window per column, with
            // zero extension at the high end of each 128-word row.
            device const uint *p=(device const uint *)packed+dst*128+127-c;
            lo=p[0];
            if (c) hi=p[1];
        }
        half hs=0;
        #pragma unroll
        for (uint j=0;j<4;++j) {
            half4 w;
            #pragma unroll
            for (uint k=0;k<4;++k) {
                uint i=4*j+k;
                if (kv) {
                    uint shift=30-2*i;
                    uint state=lo>>shift;
                    if (shift>20) state|=hi<<(32-shift);
                    w[k]=half(lut[256+(state&4095)]);
                } else {
                    w[k]=half(lut[packed[4218880+(dst-8192)*2048+16*c+i]]);
                }
            }
            half4 a=x[c*4+j];
            if (evolved) acc=fma(float4(w),float4(a),acc);
            else if (kv) {
                hs+=dot(w.xy,a.xy);
                hs+=dot(w.zw,a.zw);
            } else hs+=dot(w,a);
        }
        v+=float(hs);
    }
    if (evolved) v=(acc.x+acc.y)+(acc.z+acc.w);
    v+=simd_shuffle_xor(v,8u);
    v+=simd_shuffle_xor(v,4u);
    v+=simd_shuffle_xor(v,2u);
    v+=simd_shuffle_xor(v,1u);
    if (!sub) {
        float scale=float(((device const half *)(packed+4194304))[dst]);
        if (kv) key[dst]=bfloat(v*scale);
        else value[dst-8192]=bfloat(v*scale);
    }
}
