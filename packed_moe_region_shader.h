#ifndef PACKED_MOE_REGION_SHADER_H
#define PACKED_MOE_REGION_SHADER_H

#include "native_rotation_shader.h"

/* Direct Metal glue for 2304-wide hidden states and 1152-wide expert
 * intermediates. All buffers are contiguous FP32; routes are token-major.
 * Compile with safe math (fastMathEnabled=NO on older SDKs).
 *
 * moe_rotate_gu: buffers (hidden, signs[2304], rotated), one 256-thread
 *                group per token.
 * moe_activate_rotate_dn: buffers (GU[slots,2304], signs[1152],
 *                rotated[slots,1152], float2 caps={gate,up}), one
 *                256-thread group per route slot.
 * moe_rotate_gu_matrix: same buffers as moe_rotate_gu, plus FP32 Paley
 *                matrix[72,72] at buffer(3); 288 threads per token.
 * moe_activate_rotate_dn_matrix: same buffers as moe_activate_rotate_dn,
 *                plus Paley matrix at buffer(4); 288 threads per slot.
 *                Initialize the shared matrix with native_rotation_paley72.
 * moe_reduce_down: buffers (DN[slots,2304], weights[slots],
 *                reduced[tokens,2304], uint2 shape={tokens,top_k}),
 *                dispatch tokens*2304 threads, 256 per group.
 * moe_inverse_rotate_gu: buffers (reduced, signs[2304], output),
 *                one 256-thread group per token.
 *
 * The rotation kernels require complete groups and separate input/output
 * buffers. Route weights need not be normalized by these shaders.
 */
#define MOE_REGION_ROTATION_START(WIDTH) \
    NATIVE_ROTATION_STORAGE \
    " threadgroup int chi[72];\n" \
    " uint n=" WIDTH ", p=72u;\n" \
    " if(tid<71u) { int v=-1; for(uint j=1u;j<71u;j++) if(j*j%71u==tid) v=1; chi[tid]=v; }\n"

#define MOE_REGION_MATRIX_START(WIDTH) \
    " constexpr uint N=" WIDTH ";\n" \
    " threadgroup float a[N/72*73];\n" \
    " uint n=N,p=72u;\n" \
    " ulong base=(ulong)t*n;\n"

static const char packed_moe_region_source[] =
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    /* Match the explicit exact activation path in the native bridge, including
     * the subtraction in the positive sigmoid branch. */
    "inline float region_activation(float g,float u,float2 caps) {\n"
    " float gate=metal::precise::tanh(g/caps.x)*caps.x;\n"
    " float up=metal::precise::tanh(u/caps.y)*caps.y;\n"
    " float y=1.0f/(1.0f+metal::precise::exp(metal::abs(g)));\n"
    " float sigmoid=g<0.0f?y:1.0f-y;\n"
    " return (gate*sigmoid)*up;\n"
    "}\n"
    "kernel void moe_rotate_gu(device const float *x [[buffer(0)]],\n"
    " device const float *signs [[buffer(1)]], device float *out [[buffer(2)]],\n"
    " uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    MOE_REGION_ROTATION_START("2304u")
    " ulong base=(ulong)t*n;\n"
    NATIVE_ROTATION_SYLVESTER("x[base+j]*signs[j]")
    NATIVE_ROTATION_PALEY("float(chi[k])", "+", "out[base+j]=sum*rsqrt(float(n));")
    "}\n"
    "kernel void moe_activate_rotate_dn(device const float *gu [[buffer(0)]],\n"
    " device const float *signs [[buffer(1)]], device float *out [[buffer(2)]],\n"
    " constant float2 &caps [[buffer(3)]],\n"
    " uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    MOE_REGION_ROTATION_START("1152u")
    " ulong base=(ulong)t*n;\n"
    " const device float *x=gu+2u*base;\n"
    NATIVE_ROTATION_SYLVESTER("region_activation(x[j],x[n+j],caps)*signs[j]")
    NATIVE_ROTATION_PALEY("float(chi[k])", "+", "out[base+j]=sum*rsqrt(float(n));")
    "}\n"
    "kernel void moe_rotate_gu_matrix(device const float *x [[buffer(0)]],\n"
    " device const float *signs [[buffer(1)]], device float *out [[buffer(2)]],\n"
    " device const float *paley [[buffer(3)]],\n"
    " uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    MOE_REGION_MATRIX_START("2304u")
    NATIVE_ROTATION_SYLVESTER_GROUP("x[base+j]*signs[j]", "288u")
    NATIVE_ROTATION_MATRIX_PALEY("out[base+j]=float(half(a[j]*rsqrt(float(n))));")
    "}\n"
    "kernel void moe_activate_rotate_dn_matrix(device const float *gu [[buffer(0)]],\n"
    " device const float *signs [[buffer(1)]], device float *out [[buffer(2)]],\n"
    " constant float2 &caps [[buffer(3)]], device const float *paley [[buffer(4)]],\n"
    " uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    MOE_REGION_MATRIX_START("1152u")
    " const device float *x=gu+2u*base;\n"
    NATIVE_ROTATION_SYLVESTER_GROUP("region_activation(x[j],x[n+j],caps)*signs[j]", "288u")
    NATIVE_ROTATION_MATRIX_PALEY("out[base+j]=float(half(a[j]*rsqrt(float(n))));")
    "}\n"
    "kernel void moe_reduce_down(device const float *down [[buffer(0)]],\n"
    " device const float *weights [[buffer(1)]], device float *out [[buffer(2)]],\n"
    " constant uint2 &shape [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
    " #pragma clang fp contract(off)\n"
    " if((ulong)i>=ulong(shape.x)*2304u || shape.y==0u) return;\n"
    " ulong slot=(ulong)(i/2304u)*shape.y, j=slot*2304u+i%2304u;\n"
    " float sum=down[j]*weights[slot]+0.0f;\n"
    " for(uint k=1u;k<shape.y;k++) {\n"
    "  float part=down[j+(ulong)k*2304u]*weights[slot+k]+0.0f;\n"
    "  sum=part+sum;\n"
    " }\n"
    " out[i]=sum;\n"
    "}\n"
    /* Single token: the only current-row convolution input is the same
     * channel's weighted sum. Publish that raw value into the staged suffix. */
    "struct MoeConvConfig { uint tokens, channels, tap_count, capacity, old, heads, hidden, residual; float scale; uint ring_rows; };\n"
    "kernel void moe_reduce_conv_t1(device const float *down [[buffer(0)]],\n"
    " device const float *weights [[buffer(1)]], device float *history [[buffer(2)]],\n"
    " device const float *weight [[buffer(3)]], device const float *residual [[buffer(4)]],\n"
    " device float *out [[buffer(5)]], constant MoeConvConfig &c [[buffer(6)]],\n"
    " uint i [[thread_position_in_grid]]) {\n"
    " #pragma clang fp contract(off)\n"
    " float raw=down[i]*weights[0]+0.0f;\n"
    " for(uint k=1;k<8;k++) { float part=down[k*2304u+i]*weights[k]+0.0f; raw=part+raw; }\n"
    " float acc=0.0f;\n"
    " for(uint k=0;k<c.tap_count;k++) {\n"
    "  uint lag=c.tap_count-1-k; float x=0.0f;\n"
    "  if(lag<=c.old) x=lag==0?raw:history[(c.ring_rows?(c.old-lag)%c.ring_rows:c.old-lag)*2304u+i];\n"
    "  acc+=x*weight[k*2304u+i];\n"
    " }\n"
    " out[i]=(acc+raw)*c.scale+residual[i];\n"
    " history[(c.ring_rows?c.old%c.ring_rows:c.old)*2304u+i]=raw;\n"
    "}\n"
    "kernel void moe_inverse_rotate_gu(device const float *x [[buffer(0)]],\n"
    " device const float *signs [[buffer(1)]], device float *out [[buffer(2)]],\n"
    " uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    MOE_REGION_ROTATION_START("2304u")
    " ulong base=(ulong)t*n;\n"
    NATIVE_ROTATION_SYLVESTER("x[base+j]")
    NATIVE_ROTATION_PALEY("float(chi[k])", "-", "out[base+j]=sum*(signs[j]*rsqrt(float(n)));")
    "}\n";

#undef MOE_REGION_ROTATION_START
#undef MOE_REGION_MATRIX_START

#endif
