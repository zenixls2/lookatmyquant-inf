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
#include "lamq_router.metalh"
#include "lamq_rotation.metalh"
    /* (128, tokens, 1), 32 threads. FP16 input and weights, FP32
     * accumulation, FP16 rounded result as in the fast router. The SIMD
     * reduction order is distinct from the MLX matmul implementation. */
    "kernel void router_logits(device const float *hidden [[buffer(0)]],"
    " device const half *weight [[buffer(1)]], device half *logits [[buffer(2)]],"
    " uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
    " #pragma clang fp contract(off)\n"
    " lamq_gate_dot<2304,1,1,true,half>(hidden+group.y*2304u,weight+group.x*2304u,"
    " logits+group.y*128u+group.x,lane);\n"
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
    " lamq_gate_dot<2304,2,1,true,half>(hidden+group.y*2304u,weight+expert*2304u,"
    " logits+group.y*128u+expert,lane);\n"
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
    "  keys[j]=lamq_rank_key(scores[j]+bias[expert]);\n"
    " }\n"
    " lamq_route_topk<128,8>(keys,scores,ids+group.y*8u,weights+group.y*8u,"
    " lane,true,1e-20f,scale);\n"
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
