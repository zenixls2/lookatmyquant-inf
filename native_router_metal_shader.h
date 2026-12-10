#ifndef NATIVE_ROUTER_METAL_SHADER_H
#define NATIVE_ROUTER_METAL_SHADER_H

#include "native_rotation_shader.h"

/* Fixed checkpoint geometry: hidden 2304, experts 128, top-k 8.
 * Compile with MTLMathModeSafe. Each dispatch uses (x, tokens, 1)
 * threadgroups and exactly the indicated threadgroup width.
 * All buffers are tightly packed, row major. */
static const char native_router_metal_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    /* (128, tokens, 1), 32 threads. FP16 input and weights, FP32
     * accumulation, FP16 rounded result as in the fast router. The SIMD
     * reduction order is distinct from the MLX matmul implementation. */
    "kernel void router_logits(device const float *hidden [[buffer(0)]],"
    " device const half *weight [[buffer(1)]], device half *logits [[buffer(2)]],"
    " uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
    " #pragma clang fp contract(off)\n"
    " float sum=0.0f;\n"
    " for(uint j=lane;j<2304u;j+=32u) {\n"
    "  float x=float(half(hidden[group.y*2304u+j]));\n"
    "  sum+=x*float(weight[group.x*2304u+j]);\n"
    " }\n"
    " for(uint step=16u;step>0u;step/=2u) sum+=simd_shuffle_xor(sum,step);\n"
    " if(lane==0u) logits[group.y*128u+group.x]=half(sum);\n"
    "}\n"
    /* NATIVE_METAL_MOE_ROUTER_PAIR=1: (64, tokens, 1), 32 threads.
     * Reuse one FP16-rounded activation
     * across two independent expert rows. Each row retains the original
     * lane accumulation and reduction order. */
    "kernel void router_logits_pair(device const float *hidden [[buffer(0)]],"
    " device const half *weight [[buffer(1)]], device half *logits [[buffer(2)]],"
    " uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
    " #pragma clang fp contract(off)\n"
    " uint expert=group.x*2u;\n"
    " const device half *w=weight+expert*2304u;\n"
    " float first=0.0f,second=0.0f;\n"
    " for(uint j=lane;j<2304u;j+=32u) {\n"
    "  float x=float(half(hidden[group.y*2304u+j]));\n"
    "  first+=x*float(w[j]);\n"
    "  second+=x*float(w[2304u+j]);\n"
    " }\n"
    " for(uint step=16u;step>0u;step/=2u) {\n"
    "  first+=simd_shuffle_xor(first,step);\n"
    "  second+=simd_shuffle_xor(second,step);\n"
    " }\n"
    " if(lane==0u) {\n"
    "  logits[group.y*128u+expert]=half(first);\n"
    "  logits[group.y*128u+expert+1u]=half(second);\n"
    " }\n"
    "}\n"
    /* (1, tokens, 1), 32 threads. Mode-4 exact sigmoid, tie order and
     * selected-score normalization from the native graph router. */
    "kernel void router_top8(device const half *logits [[buffer(0)]],"
    " device const float *bias [[buffer(1)]], constant float &scale [[buffer(2)]],"
    " device uint *ids [[buffer(3)]], device float *weights [[buffer(4)]],"
    " uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
    " #pragma clang fp contract(off)\n"
    " float scores[4]; uint keys[4];\n"
    " for(uint j=0;j<4u;j++) {\n"
    "  uint expert=lane+j*32u; float x=float(logits[group.y*128u+expert]);\n"
    "  float y=1.0f/(1.0f+metal::precise::exp(metal::abs(x)));\n"
    "  scores[j]=x<0.0f?y:1.0f-y;\n"
    "  float biased=scores[j]+bias[expert]; uint bits=as_type<uint>(biased);\n"
    "  uint magnitude=bits&0x7fffffffu; bits=select(bits,0u,magnitude==0u);\n"
    "  uint key=bits^select(0x80000000u,0xffffffffu,(bits&0x80000000u)!=0u);\n"
    "  keys[j]=select(key,1u,magnitude>0x7f800000u);\n"
    " }\n"
    " float total=0.0f,raw=0.0f; uint id=0u;\n"
    " for(uint k=0;k<8u;k++) {\n"
    "  uint local=max(max(keys[0],keys[1]),max(keys[2],keys[3]));\n"
    "  uint best=simd_max(local),candidate=128u;\n"
    "  for(uint j=0;j<4u;j++) candidate=min(candidate,select(128u,lane+j*32u,keys[j]==best));\n"
    "  uint winner=simd_min(candidate);\n"
    "  float score=simd_broadcast(scores[winner>>5],winner&31u);\n"
    "  for(uint j=0;j<4u;j++) keys[j]=select(keys[j],0u,lane+j*32u==winner);\n"
    "  if(lane==k) { id=winner; raw=score; }\n"
    "  total=score+total;\n"
    " }\n"
    " total=total+1e-20f;\n"
    " if(lane<8u) { ids[group.y*8u+lane]=id; weights[group.y*8u+lane]=(raw/total)*scale; }\n"
    "}\n"
    /* (1, tokens, 1), 256 threads, FP32 signed input and rotation. */
    "kernel void router_gu_rotate(device const float *hidden [[buffer(0)]],"
    " device const float *signs [[buffer(1)]], device const float *chi [[buffer(2)]],"
    " device float *rotated [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],"
    " uint tid [[thread_index_in_threadgroup]]) {\n"
    " #pragma clang fp contract(off)\n"
    " const uint n=2304u,p=72u;\n"
    NATIVE_ROTATION_STORAGE
    NATIVE_ROTATION_SYLVESTER("hidden[group.y*n+j]*signs[j]")
    NATIVE_ROTATION_PALEY("chi[k]", "+", "rotated[group.y*n+j]=sum*(1.0f/48.0f);")
    "}\n";

static inline void native_router_paley71(float chi[71]) {
    for (unsigned j=0;j<71;j++) chi[j]=-1.0f;
    chi[0]=0.0f;
    for (unsigned j=1;j<71;j++) chi[j*j%71]=1.0f;
}

#endif
