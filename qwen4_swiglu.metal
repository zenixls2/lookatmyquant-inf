#include <metal_stdlib>
using namespace metal;
#include "lamq_moe.metalh"
#include "lamq_rotation.metalh"

// Qwen4 0abf32d8 _pc_swiglu_c casts GU to the MoE activation dtype
// at the call site. This variant targets the BF16 embedding/HC path.
kernel void qwen4_swiglu(device const bfloat *gu [[buffer(0)]],
                         device bfloat *mid [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    const uint j = (i / 512) * 1024 + i % 512;
    const bfloat x = gu[j];
    // MLX v0.32.5 unary_ops.h Sigmoid + bf16_math.h: precise exp
    // computes in float but returns BF16 before the add and reciprocal.
    mid[i] = lamq_swiglu(x,x,gu[j+512]);
}

// One packed expert per group. Preserve the BF16 activation boundary and
// qwen4_rotate's ascending butterfly order, including the final +0 and cast.
kernel void qwen4_swiglu_dn(device const bfloat *gu [[buffer(0)]],
                            device const uchar *slab [[buffer(1)]],
                            device half *dn [[buffer(2)]],
                            constant ulong *offsets [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    threadgroup float buf[512];
    device const uchar *bits=slab+offsets[row];
    for (uint i=tid; i<512; i+=256) {
        const uint j=row*1024+i;
        const bfloat x=gu[j];
        const bfloat activated=lamq_swiglu(x,x,gu[j+512]);
        const float sign=(bits[i>>3] & (1u<<(i&7))) ? 1.0f : -1.0f;
        buf[i]=lamq_hadamard(float(activated)*sign,tid,32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h=32; h<512; h<<=1) {
        const uint lo=(tid/h)*2*h + tid%h;
        const float a=buf[lo], b=buf[lo+h];
        buf[lo]=a+b;
        buf[lo+h]=a-b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=tid; i<512; i+=256) {
        float acc=0.0f;
        acc+=buf[i]*1.0f;
        dn[row*512+i]=half(acc*rsqrt(512.0f));
    }
}
