#include "lamq_metal.h"
#import "native_stage_counters.h"
#import "native_dense_projection_metal.h"
#include "native_rotation_shader.h"
#include "native_dense_dot_shader.h"
#include "native_dense_window_shader.h"
#include <stdlib.h>
#include <string.h>

#define GROUP_ROT_ARGS(i,b,s,o) \
    "device const float *x" #i " [[buffer(" #b ")]], " \
    "device const float *s" #i " [[buffer(" #s ")]], " \
    "device float *y" #i " [[buffer(" #o ")]], "
#define GROUP_PROJECT_ARGS(i,x,c,s,l,y) \
    "device const float *x" #i " [[buffer(" #x ")]], " \
    "device const uchar *c" #i " [[buffer(" #c ")]], " \
    "device const half *s" #i " [[buffer(" #s ")]], " \
    "device const uchar *l" #i " [[buffer(" #l ")]], " \
    "device float *y" #i " [[buffer(" #y ")]], "
#define GROUP_PICK(a) "(mi==0?" #a "0:mi==1?" #a "1:mi==2?" #a "2:mi==3?" #a "3:" #a "4)"
#define GROUP_PROJECT_SELECT(i) \
    "case " #i ": x=x" #i ";codes=c" #i ";scales=s" #i ";table=l" #i ";y=y" #i ";break;\n"
#define WINDOW_DOT \
    "if(g==4u)" NDP_WINDOW_HT(2,4,"((v&4095u)*2654435761u)>>23u", \
        "float4 wv=float4(staged4[idx]);\n#pragma unroll\n" \
        "for(uint j=0;j<4u;++j){float w=wv[j];" NDP_WINDOW_ACCUM "}\n") \
    "else if(g==2u)" NDP_WINDOW_HT(3,2,"((v&4095u)*2654435761u)>>22u", \
        "float2 wv=float2(((threadgroup half2*)staged4)[idx]);\n#pragma unroll\n" \
        "for(uint j=0;j<2u;++j){float w=wv[j];" NDP_WINDOW_ACCUM "}\n") \
    "else if(g==1u && k!=4u)" NDP_WINDOW_RTR \
    "else if(g==1u)" NDP_WINDOW_HT(4,1,"v&4095u", \
        "constexpr uint j=0;float w=float(((threadgroup half*)staged4)[idx]);" NDP_WINDOW_ACCUM) \
    "else if(k==5u)" NDP_WINDOW_LM(5) \
    "else if(k==6u)" NDP_WINDOW_LM(6) \
    "else" NDP_WINDOW_LM(8) \
    NDP_WINDOW_REDUCE

#define FIXED_TRELLIS_DOT(N,ROWS) \
    "#if NDP_FIXED_TRELLIS\n" \
    "if((g>1u || (g==1u && k==4u)) && n==" QKV_STRING(N) "u && m%" QKV_STRING(ROWS) "u==0u){\n" \
    "constexpr uint n=" QKV_STRING(N) "u;\n" \
    "if(g==4u)" NDP_WINDOW_HT_BODY(2,4,"((v&4095u)*2654435761u)>>23u", \
        "float4 wv=float4(staged4[idx]);\n#pragma unroll\n" \
        "for(uint j=0;j<4u;++j){float w=wv[j];" NDP_WINDOW_ACCUM "}\n", "", NDP_WINDOW_LOAD_FIXED_2) \
    "else if(g==2u){" NDP_WINDOW_HT3_FIXED("float2 wv=float2(((threadgroup half2*)staged4)[idx]);\n#pragma unroll\n" \
        "for(uint j=0;j<2u;++j){float w=wv[j];" NDP_WINDOW_ACCUM "}\n") \
    "}else" NDP_WINDOW_HT_BODY(4,1,"v&4095u", \
        "constexpr uint j=0;float w=float(((threadgroup half*)staged4)[idx]);" NDP_WINDOW_ACCUM, \
        "", NDP_WINDOW_LOAD_FIXED_4) \
    NDP_WINDOW_REDUCE "return;}\n" \
    "#endif\n"

#define INTERLEAVED_DOT \
    "if(p.word_interleaved){if(g==2u)" NDP_WINDOW_HT3_INTERLEAVED \
    "else" NDP_WINDOW_RTR4_INTERLEAVED NDP_WINDOW_REDUCE "return;}\n"

/* Four token accumulators share exactly the control lane's decoded weight.
 * Interleaved matrices retain the paired window's contiguous lane order. */
#define REUSE_READ(COL) "native_dense_read4(x,n,t,p.tokens," COL ")"
#define REUSE_INTERLEAVED(K,G,INDEX,VALUE) \
    "{constexpr uint K=" QKV_STRING(K) "u,G=" QKV_STRING(G) "u;\n" \
    "for(uint c=hl*16u;c<n;c+=256u){\n" \
    "uint wpr=n*K/32u,bit0=(n-c-16u)*K,word=bit0/32u;\n" \
    "const device uint4 *words=(const device uint4*)codes+(ulong)(r0/4u)*wpr+word;\n" \
    "uint4 a=words[0],b=words[1],d=uint4(0u);\n" \
    "if(K==3u && (bit0&16u)){d=word+2u<wpr?words[2]:uint4(0u);" \
    "a=(a>>16u)|(b<<16u);b=(b>>16u)|(d<<16u);d>>=16u;}" \
    "if(K==4u && c)d=words[2];uint4 window[3]={a,b,d};\n" \
    "#pragma unroll\nfor(uint i=0;i<16u;i+=G){uint bit=(16u-i-G)*K,bw=bit/32u,off=bit%32u;\n" \
    "uint4 v=window[bw]>>off;if(off>20u)v|=window[bw+1u]<<(32u-off);\n" \
    "uint4 idx=" INDEX ";\n" \
    "#pragma unroll\nfor(uint j=0;j<G;++j){float4 xr=" REUSE_READ("c+i+j") ";\n" \
    "#pragma unroll\nfor(uint r=0;r<4u;++r){float w=" VALUE ";acc[r]+=w*xr;}}}}}\n"


static NSString *const source = @
    "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
#include "lamq_quant.metalh"
    NDP_RTR_HELPERS
#include "lamq_rotation.metalh"
    "struct Rotation { uint n,p,inverse,chi[71]; };\n"
    "kernel void native_dense_rotate(device const float *raw [[buffer(0)]],"
    " device const float *signs [[buffer(1)]], device float *out [[buffer(2)]],"
    " constant Rotation &rmeta [[buffer(3)]], uint t [[threadgroup_position_in_grid]],"
    " uint tid [[thread_index_in_threadgroup]]) {\n"
    " uint n=rmeta.n,p=rmeta.p,base=t*n;\n"
    NATIVE_ROTATION_STORAGE
    NATIVE_ROTATION_SYLVESTER("raw[base+j]*(rmeta.inverse?1.0f:signs[j])")
    " threadgroup_barrier(mem_flags::mem_device);\n"
    " if(rmeta.inverse){\n"
    NATIVE_ROTATION_PALEY("float(rmeta.chi[k])-1", "-", "out[base+j]=sum*rsqrt(float(n))*signs[j];")
    " }else{\n"
    NATIVE_ROTATION_PALEY("float(rmeta.chi[k])-1", "+", "out[base+j]=sum*rsqrt(float(n));")
    " }\n"
    "}\n"
    "kernel void native_dense_rotate3072(device const float *raw [[buffer(0)]],"
    " device const float *signs [[buffer(1)]], device float *out [[buffer(2)]],"
    " constant Rotation &rmeta [[buffer(3)]], uint t [[threadgroup_position_in_grid]],"
    " uint tid [[thread_index_in_threadgroup]]) {\n"
    "constexpr uint n=3072u,p=12u;uint base=t*n;"
    "threadgroup float a[256*17],paley[16*16];"
    "uint r=tid/16u,c=tid%16u;"
    "paley[tid]=r>=12u||c>=12u?0.0f:r==c||r==0u?1.0f:c==0u?-1.0f:"
    "float(rmeta.chi[(c+11u-r)%11u])-1.0f;"
    "for(uint col=12u;col<16u;++col)a[tid*17u+col]=0.0f;\n"
    NATIVE_ROTATION_SYLVESTER_STRIDE("raw[base+j]*signs[j]", "256u", "17u")
    "simdgroup_float8x8 b00,b01,b10,b11;"
    "simdgroup_load(b00,paley,16u,ulong2(0,0),true);"
    "simdgroup_load(b01,paley+8u,16u,ulong2(0,0),true);"
    "simdgroup_load(b10,paley+128u,16u,ulong2(0,0),true);"
    "simdgroup_load(b11,paley+136u,16u,ulong2(0,0),true);"
    "for(uint rb=tid/32u;rb<32u;rb+=8u){"
    "simdgroup_float8x8 z0,z1;"
    "simdgroup_load(z0,a+rb*8u*17u,17u);"
    "simdgroup_load(z1,a+rb*8u*17u+8u,17u);"
    "auto acc0=make_filled_simdgroup_matrix<float,8,8>(0.0f);"
    "auto acc1=make_filled_simdgroup_matrix<float,8,8>(0.0f);"
    "simdgroup_multiply_accumulate(acc0,z0,b00,acc0);"
    "simdgroup_multiply_accumulate(acc0,z1,b01,acc0);"
    "simdgroup_multiply_accumulate(acc1,z0,b10,acc1);"
    "simdgroup_multiply_accumulate(acc1,z1,b11,acc1);"
    "simdgroup_store(acc0,a+rb*8u*17u,17u);"
    "simdgroup_store(acc1,a+rb*8u*17u+8u,17u);}"
    "threadgroup_barrier(mem_flags::mem_threadgroup);"
    "for(uint j=tid;j<n;j+=256u)out[base+j]=a[(j/p)*17u+j%p]*rsqrt(float(n));}\n"
    "struct Projection { uint tokens,n,m,k,g,out_rot,word_interleaved; };\n"
    "kernel void native_dense_project(device const float *x [[buffer(0)]],"
    " device const uchar *codes [[buffer(1)]], device const half *scales [[buffer(2)]],"
    " device const uchar *table [[buffer(3)]], device float *y [[buffer(4)]],"
    " constant Projection &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],"
    " uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
    " uint m=p.m,n=p.n,k=p.k,g=p.g,hl=lane&15u,blocks=(m+3u)/4u;\n"
    " threadgroup half staged[4096];\n"
    " if(g){uint entries=g==1u?4096u:2048u;for(uint j=tid;j<entries;j+=128u)"
    " staged[j]=((const device half*)table)[j];threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
    " uint hw=group*8u+tid/16u; if(hw>=p.tokens*blocks)return;\n"
    " uint t=hw/blocks,r0=(hw%blocks)*4u;float acc[4]={};auto xs=x+(ulong)t*n;\n"
    " if(g==4u)" QKV_TRELLIS(2,4,"((v&4095u)*2654435761u)>>23u")
    " else if(g==2u)" QKV_TRELLIS(3,2,"((v&4095u)*2654435761u)>>22u")
    " else if(g==1u)" NDP_RTR_DOT("float","xs[col]")
    " else if(k==5u)" QKV_LM(5)
    " else if(k==6u)" QKV_LM(6)
    " else" QKV_LM(8)
    QKV_REDUCE_ROWS "}\n"
    "kernel void native_dense_project_window(device const float *x [[buffer(0)]],"
    " device const uchar *codes [[buffer(1)]], device const half *scales [[buffer(2)]],"
    " device const uchar *table [[buffer(3)]], device float *y [[buffer(4)]],"
    " constant Projection &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],"
    " uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
    "uint m=p.m,n=p.n,k=p.k,g=p.g,hl=lane&15u,blocks=(m+3u)/4u;\n"
    "constexpr uint lanes=16u;\n"
    "threadgroup half4 staged4[1024];\n"
    "if(g){uint entries=g==1u?1024u:512u;for(uint j=tid;j<entries;j+=128u)"
    "staged4[j]=((const device half4*)table)[j];threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
    "uint hw=group*8u+tid/16u;if(hw>=((p.tokens+1u)/2u)*blocks)return;\n"
    "uint t=2u*(hw/blocks),r0=(hw%blocks)*4u;bool paired=t+1u<p.tokens;\n"
    "float acc[4]={},second[4]={};auto xs=x+(ulong)t*n;\n"
    INTERLEAVED_DOT WINDOW_DOT "}\n"
    "inline float4 native_dense_read4(device const float *x,uint n,uint t,uint tokens,uint col){"
    "uint end=tokens-1u;return float4(x[(ulong)t*n+col],x[(ulong)min(t+1u,end)*n+col],"
    "x[(ulong)min(t+2u,end)*n+col],x[(ulong)min(t+3u,end)*n+col]);}\n"
    "kernel void native_dense_project_reuse4(device const float *x [[buffer(0)]],"
    " device const uchar *codes [[buffer(1)]], device const half *scales [[buffer(2)]],"
    " device const uchar *table [[buffer(3)]], device float *y [[buffer(4)]],"
    " constant Projection &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],"
    " uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
    "uint m=p.m,n=p.n,k=p.k,g=p.g,hl=lane&15u,blocks=(m+3u)/4u;\n"
    "threadgroup half4 staged4[1024];threadgroup half *staged=(threadgroup half*)staged4;\n"
    "if(g){uint entries=g==1u?1024u:512u;for(uint j=tid;j<entries;j+=128u)"
    "staged4[j]=((const device half4*)table)[j];threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
    "uint hw=group*8u+tid/16u;if(hw>=((p.tokens+3u)/4u)*blocks)return;\n"
    "uint t=4u*(hw/blocks),r0=(hw%blocks)*4u;float4 acc[4]={};\n"
    "if(p.word_interleaved){if(g==2u)"
    REUSE_INTERLEAVED(3,2,"((v&4095u)*2654435761u)>>22u", "float(staged[idx[r]*2u+j])")
    "else" REUSE_INTERLEAVED(4,1,"v&4095u", "float(staged[idx[r]])")
    "}else if(g==4u)" QKV_TRELLIS_BODY(2,4,"((v&4095u)*2654435761u)>>23u","float4",REUSE_READ("col+j"))
    "else if(g==2u)" QKV_TRELLIS_BODY(3,2,"((v&4095u)*2654435761u)>>22u","float4",REUSE_READ("col+j"))
    "else if(g==1u)" NDP_RTR_DOT("float4",REUSE_READ("col"))
    "else if(k==5u)" QKV_LM_BODY(5,"((const device float*)table)[idx]","float4",REUSE_READ("col"))
    "else if(k==6u)" QKV_LM_BODY(6,"((const device float*)table)[idx]","float4",REUSE_READ("col"))
    "else" QKV_LM_BODY(8,"((const device float*)table)[idx]","float4",REUSE_READ("col"))
    "#pragma unroll\nfor(uint r=0;r<4u;++r){\n"
    "#pragma unroll\nfor(uint q=0;q<4u;++q){float s=acc[r][q];"
    "s+=simd_shuffle_xor(s,8u);s+=simd_shuffle_xor(s,4u);"
    "s+=simd_shuffle_xor(s,2u);s+=simd_shuffle_xor(s,1u);"
    "if(hl==0u&&r0+r<m&&t+q<p.tokens)y[(ulong)(t+q)*m+r0+r]=s*float(scales[r0+r]);}}}\n"
    "kernel void native_dense_project_o(device const float *x [[buffer(0)]],"
    " device const uchar *codes [[buffer(1)]], device const half *scales [[buffer(2)]],"
    " device const uchar *table [[buffer(3)]], device float *y [[buffer(4)]],"
    " constant Projection &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],"
    " uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
    "uint m=p.m,n=p.n,k=p.k,g=p.g,hl=lane;constexpr uint lanes=32u;\n"
    "threadgroup half4 staged4[1024];\n"
    "if(g){uint entries=g==1u?1024u:512u;for(uint j=tid;j<entries;j+=128u)"
    "staged4[j]=((const device half4*)table)[j];threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
    "uint r0=group*16u+(tid/32u)*4u;if(r0>=m)return;\n"
    "constexpr uint t=0;constexpr bool paired=false;float acc[4]={},second[4]={};auto xs=x;\n"
    FIXED_TRELLIS_DOT(3072,16) WINDOW_DOT "}\n"
    "kernel void native_dense_project_o_pair(device const float *x [[buffer(0)]],"
    " device const uchar *codes [[buffer(1)]], device const half *scales [[buffer(2)]],"
    " device const uchar *table [[buffer(3)]], device float *y [[buffer(4)]],"
    " constant Projection &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],"
    " uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
    "uint m=p.m,n=p.n,k=p.k,g=p.g,hl=lane,blocks=(m+15u)/16u;"
    "constexpr uint lanes=32u;\n"
    "threadgroup half4 staged4[1024];\n"
    "if(g){uint entries=g==1u?1024u:512u;for(uint j=tid;j<entries;j+=128u)"
    "staged4[j]=((const device half4*)table)[j];threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
    "uint t=2u*(group/blocks),r0=(group%blocks)*16u+(tid/32u)*4u;if(r0>=m)return;\n"
    "bool paired=t+1u<p.tokens;float acc[4]={},second[4]={};auto xs=x+(ulong)t*n;\n"
    FIXED_TRELLIS_DOT(3072,16) WINDOW_DOT "}\n"
    "kernel void native_dense_attention_rotate("
    GROUP_ROT_ARGS(0,0,1,2) GROUP_ROT_ARGS(1,3,4,5) GROUP_ROT_ARGS(2,6,7,8)
    GROUP_ROT_ARGS(3,9,10,11) GROUP_ROT_ARGS(4,12,13,14)
    "device const float *paley [[buffer(15)]], uint mi [[threadgroup_position_in_grid]],"
    "uint tid [[thread_index_in_threadgroup]]) {\n"
    "constexpr uint N=2304,n=N,p=72u;threadgroup float a[N/72*73];\n"
    "auto x=" GROUP_PICK(x) ";auto signs=" GROUP_PICK(s) ";auto y=" GROUP_PICK(y) ";\n"
    NATIVE_ROTATION_SYLVESTER_GROUP("x[j]*signs[j]", "288u")
    NATIVE_ROTATION_MATRIX_PALEY("y[j]=a[j]*rsqrt(float(n));")
    "}\n"
    "kernel void native_dense_attention_project("
    GROUP_PROJECT_ARGS(0,0,1,2,3,4) GROUP_PROJECT_ARGS(1,5,6,7,8,9)
    GROUP_PROJECT_ARGS(2,10,11,12,13,14) GROUP_PROJECT_ARGS(3,15,16,17,18,19)
    GROUP_PROJECT_ARGS(4,20,21,22,23,24)
    "constant Projection *meta [[buffer(25)]],uint group [[threadgroup_position_in_grid]],"
    "uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
    "uint mi=0;while(mi<4u&&group>=(meta[mi].m+31u)/32u){group-=(meta[mi].m+31u)/32u;++mi;}\n"
    "constant Projection &p=meta[mi];uint m=p.m,n=p.n,k=p.k,g=p.g,hl=lane&15u;\n"
    "constexpr uint lanes=16u;\n"
    "auto x=x0;const device uchar *codes;const device half *scales;const device uchar *table;device float *y;\n"
    "switch(mi){" GROUP_PROJECT_SELECT(0) GROUP_PROJECT_SELECT(1) GROUP_PROJECT_SELECT(2)
    GROUP_PROJECT_SELECT(3) GROUP_PROJECT_SELECT(4) "default:return;}\n"
    "threadgroup half4 staged4[1024];\n"
    "if(g){uint entries=g==1u?1024u:512u;for(uint j=tid;j<entries;j+=128u)"
    "staged4[j]=((const device half4*)table)[j];threadgroup_barrier(mem_flags::mem_threadgroup);}\n"
    "uint r0=group*32u+(tid/16u)*4u;if(r0>=m)return;\n"
    "constexpr uint t=0;constexpr bool paired=false;float acc[4]={},second[4]={};auto xs=x;\n"
    INTERLEAVED_DOT FIXED_TRELLIS_DOT(2304,32) WINDOW_DOT "}\n"
    ;

typedef struct { uint32_t n,p,inverse,chi[71]; } rotation_config;

id<MTLLibrary> native_dense_projection_library(id<MTLDevice> device, NSError **error) {
    MTLCompileOptions *options=lamq_safe_options(NO);
    const char *fixed=getenv("NATIVE_METAL_T1_DENSE_FIXED_TRELLIS");
    if (fixed && !strcmp(fixed,"1")) options.preprocessorMacros=@{@"NDP_FIXED_TRELLIS": @1};
    return [device newLibraryWithSource:source options:options error:error];
}

void native_dense_rotation_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, uint32_t tokens, uint32_t n,
    uint32_t inverse, id<MTLBuffer> input, id<MTLBuffer> signs, id<MTLBuffer> output) {
    rotation_config r={.n=n,.p=native_dense_rotation_factor(n),.inverse=inverse};
    if (r.p>1) {
        r.chi[0]=1;
        for (uint32_t i=1;i<r.p-1;++i) r.chi[i*i%(r.p-1)]=2;
    }
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:input offset:0 atIndex:0];
    [encoder setBuffer:signs offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    [encoder setBytes:&r length:sizeof(r) atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(tokens,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    id<MTLBuffer> dependencies[]={input,signs,output};
    native_buffer_barrier(encoder,dependencies,3);
}

static int encode_projection(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> input_rotate,
    id<MTLComputePipelineState> project,
    native_dense_projection_config c, id<MTLBuffer> const buffers[NDP_BUFFER_COUNT], int window) {
    size_t bytes[NDP_BUFFER_COUNT];
    if (!encoder || !rotate || !input_rotate || !project || !buffers || !native_dense_projection_sizes(c,bytes) ||
        rotate.threadExecutionWidth!=32 || rotate.maxTotalThreadsPerThreadgroup<256 ||
        input_rotate.threadExecutionWidth!=32 || input_rotate.maxTotalThreadsPerThreadgroup<256 ||
        project.threadExecutionWidth!=32 || project.maxTotalThreadsPerThreadgroup<128 ||
        (window && !native_dense_projection_window_supported(c)) ||
        (window==3 && c.tokens>8) ||
        (c.word_interleaved && window!=1 && window!=3)) return 0;
    for (unsigned i=0;i<NDP_BUFFER_COUNT;++i) {
        if (!bytes[i]) continue;
        if (!buffers[i] || buffers[i].length<bytes[i]) return 0;
        for (unsigned j=0;j<i;++j) if (bytes[j] && buffers[i]==buffers[j]) return 0;
    }
    native_dense_rotation_encode(encoder,input_rotate,c.tokens,c.n,0,buffers[NDP_INPUT],buffers[NDP_SIGNS_IN],buffers[NDP_SCRATCH]);
    [encoder setComputePipelineState:project];
    [encoder setBuffer:buffers[NDP_SCRATCH] offset:0 atIndex:0];
    [encoder setBuffer:buffers[NDP_CODES] offset:0 atIndex:1];
    [encoder setBuffer:buffers[NDP_SCALES] offset:0 atIndex:2];
    [encoder setBuffer:buffers[NDP_TABLE] offset:0 atIndex:3];
    [encoder setBuffer:buffers[NDP_OUTPUT] offset:0 atIndex:4];
    [encoder setBytes:&c length:sizeof(c) atIndex:5];
    /* O SIMD uses a full SIMD group per four output channels. The
     * original kernel indexes one token; the paired version indexes
     * a token pair and a separate 16-output tile per threadgroup.
     * Input/output rotations remain batched in both cases. */
    size_t tasks=window==2?(c.m+3u)/4u:native_dense_projection_tasks(c,window);
    size_t tasks_per_group=window==2?4:8;
    size_t groups=window==4?((c.m+15u)/16u)*((c.tokens+1u)/2u):
        (tasks+tasks_per_group-1)/tasks_per_group;
    uint32_t rows=window==2?c.tokens:1;
    for (uint32_t row=0;row<rows;++row) {
        if (row) {
            [encoder setBufferOffset:(size_t)row*c.n*sizeof(float) atIndex:0];
            [encoder setBufferOffset:(size_t)row*c.m*sizeof(float) atIndex:4];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    id<MTLBuffer> dependencies[]={buffers[NDP_SCRATCH],buffers[NDP_CODES],buffers[NDP_SCALES],
        buffers[NDP_TABLE],buffers[NDP_OUTPUT]};
    native_buffer_barrier(encoder,dependencies,5);
    if (c.out_rot) native_dense_rotation_encode(encoder,rotate,c.tokens,c.m,1,buffers[NDP_OUTPUT],buffers[NDP_SIGNS_OUT],buffers[NDP_OUTPUT]);
    return 1;
}

int native_dense_projection_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    native_dense_projection_config c, id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]) {
    return encode_projection(encoder,rotate,rotate,project,c,buffers,0);
}

int native_dense_projection_encode_window(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    native_dense_projection_config c, id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]) {
    return encode_projection(encoder,rotate,rotate,project,c,buffers,1);
}

int native_dense_projection_encode_reuse4(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    native_dense_projection_config c, id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]) {
    return encode_projection(encoder,rotate,rotate,project,c,buffers,3);
}

int native_dense_projection_encode_o(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> rotate3072,
    id<MTLComputePipelineState> project, native_dense_projection_config c,
    id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]) {
    if (c.tokens>8 || c.n!=3072) return 0;
    return encode_projection(encoder,rotate,rotate3072,project,c,buffers,2);
}

int native_dense_projection_encode_o_pair(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> rotate3072,
    id<MTLComputePipelineState> project, native_dense_projection_config c,
    id<MTLBuffer> const buffers[NDP_BUFFER_COUNT]) {
    if (c.tokens<2 || c.tokens>8 || c.n!=3072) return 0;
    return encode_projection(encoder,rotate,rotate3072,project,c,buffers,4);
}

int native_dense_attention_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> grouped_rotate,
    id<MTLComputePipelineState> grouped_project, id<MTLBuffer> paley,
    const native_dense_projection_config configs[NDP_ATTENTION_COUNT],
    id<MTLBuffer> const buffers[NDP_ATTENTION_COUNT][NDP_BUFFER_COUNT]) {
    if (!encoder || !rotate || !grouped_rotate || !grouped_project || !paley ||
        !configs || !buffers || paley.length<72*72*sizeof(float) ||
        rotate.threadExecutionWidth!=32 || rotate.maxTotalThreadsPerThreadgroup<256 ||
        grouped_rotate.threadExecutionWidth!=32 || grouped_rotate.maxTotalThreadsPerThreadgroup<288 ||
        grouped_project.threadExecutionWidth!=32 || grouped_project.maxTotalThreadsPerThreadgroup<128) return 0;
    size_t bytes[NDP_ATTENTION_COUNT][NDP_BUFFER_COUNT], groups=0;
    for (unsigned i=0;i<NDP_ATTENTION_COUNT;++i) {
        native_dense_projection_config c=configs[i];
        if (c.tokens>8 || c.tokens!=configs[0].tokens || c.n!=2304 ||
            !native_dense_projection_sizes(c,bytes[i])) return 0;
        groups+=(c.m+31u)/32u;
        for (unsigned j=0;j<NDP_BUFFER_COUNT;++j) {
            if (!bytes[i][j]) continue;
            if (!buffers[i][j] || buffers[i][j].length<bytes[i][j]) return 0;
            if (j<NDP_SCRATCH) continue;
            if (buffers[i][j]==paley) return 0;
            for (unsigned a=0;a<NDP_ATTENTION_COUNT;++a)
                for (unsigned b=0;b<NDP_BUFFER_COUNT;++b)
                    if ((a!=i || b!=j) && buffers[i][j]==buffers[a][b]) return 0;
        }
    }
    id<MTLBuffer> rotation_dependencies[NDP_ATTENTION_COUNT*3+1];
    rotation_dependencies[NDP_ATTENTION_COUNT*3]=paley;
    [encoder setComputePipelineState:grouped_rotate];
    for (unsigned i=0;i<NDP_ATTENTION_COUNT;++i) {
        rotation_dependencies[i*3]=buffers[i][NDP_INPUT];
        rotation_dependencies[i*3+1]=buffers[i][NDP_SIGNS_IN];
        rotation_dependencies[i*3+2]=buffers[i][NDP_SCRATCH];
        [encoder setBuffer:buffers[i][NDP_INPUT] offset:0 atIndex:i*3];
        [encoder setBuffer:buffers[i][NDP_SIGNS_IN] offset:0 atIndex:i*3+1];
        [encoder setBuffer:buffers[i][NDP_SCRATCH] offset:0 atIndex:i*3+2];
    }
    [encoder setBuffer:paley offset:0 atIndex:15];
    for (uint32_t row=0;row<configs[0].tokens;++row) {
        if (row) for (unsigned i=0;i<NDP_ATTENTION_COUNT;++i) {
            size_t offset=(size_t)row*configs[i].n*sizeof(float);
            [encoder setBufferOffset:offset atIndex:i*3];
            [encoder setBufferOffset:offset atIndex:i*3+2];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(NDP_ATTENTION_COUNT,1,1) threadsPerThreadgroup:MTLSizeMake(288,1,1)];
    }
    native_buffer_barrier(encoder,rotation_dependencies,NDP_ATTENTION_COUNT*3+1);
    [encoder setComputePipelineState:grouped_project];
    const unsigned slots[]={NDP_SCRATCH,NDP_CODES,NDP_SCALES,NDP_TABLE,NDP_OUTPUT};
    id<MTLBuffer> project_dependencies[NDP_ATTENTION_COUNT*5];
    for (unsigned i=0;i<NDP_ATTENTION_COUNT;++i)
        for (unsigned j=0;j<5;++j) {
            project_dependencies[i*5+j]=buffers[i][slots[j]];
            [encoder setBuffer:buffers[i][slots[j]] offset:0 atIndex:i*5+j];
        }
    [encoder setBytes:configs length:NDP_ATTENTION_COUNT*sizeof(*configs) atIndex:25];
    for (uint32_t row=0;row<configs[0].tokens;++row) {
        if (row) for (unsigned i=0;i<NDP_ATTENTION_COUNT;++i) {
            [encoder setBufferOffset:(size_t)row*configs[i].n*sizeof(float) atIndex:i*5];
            [encoder setBufferOffset:(size_t)row*configs[i].m*sizeof(float) atIndex:i*5+4];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    native_buffer_barrier(encoder,project_dependencies,NDP_ATTENTION_COUNT*5);
    for (unsigned i=0;i<NDP_ATTENTION_COUNT;++i)
        if (configs[i].out_rot)
            native_dense_rotation_encode(encoder,rotate,configs[i].tokens,configs[i].m,1,
                buffers[i][NDP_OUTPUT],buffers[i][NDP_SIGNS_OUT],buffers[i][NDP_OUTPUT]);
    return 1;
}
