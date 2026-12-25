#include "lamq_metal.h"
#import "native_target_roots_metal.h"
#include "native_dense_projection_metal.h"
#include "native_dense_dot_shader.h"
#include <string.h>
#include <stdlib.h>

static NSString *const source = @
    "#include <metal_stdlib>\nusing namespace metal;\n"
#include "lamq_greedy.metalh"
#include "lamq_quant.metalh"
    "struct Embed { uint tokens,V,buckets; float eps; };\n"
    "kernel void native_target_embedding("
    "device const int *ids [[buffer(0)]],device const uint *inverse [[buffer(1)]],"
    "device const uint *hi [[buffer(2)]],device const uint *dims [[buffer(3)]],"
    "device const uint *codes [[buffer(4)]],device const half *scales [[buffer(5)]],"
    "device const half *levels [[buffer(6)]],device const half *luts [[buffer(7)]],"
    "device const float *signs [[buffer(8)]],device const float *norm [[buffer(9)]],"
    "device float *out [[buffer(10)]],constant Embed &e [[buffer(11)]],"
    "uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {\n"
    "if(uint(ids[t])>=e.V) { for(uint j=lane;j<2304u;j+=256u) out[(ulong)t*2304u+j]=as_type<float>(0x7fc00000u); return; }\n"
    "uint pos=inverse[ids[t]], b=0, lo=0;\n"
    "while(b<e.buckets && pos>=hi[b]) { lo=hi[b]; ++b; }\n"
    "if(b==e.buckets) { for(uint j=lane;j<2304u;j+=256u) out[(ulong)t*2304u+j]=as_type<float>(0x7fc00000u); return; }\n"
    "uint r=pos-lo,d=b*6u,fid=dims[d],k=dims[d+1],wpr=dims[d+2];\n"
    "uint co=dims[d+3]+r*wpr,so=dims[d+4]+r,level=dims[d+5];\n"
    "bool lm=fid==10u || fid==11u; uint width=lm?k:12u;\n"
    "bool periodic=fid==12u || fid==13u;\n"
    "threadgroup float row[2304],rotated[2304],sums[8];\n"
    "for(uint j=lane;j<2304u;j+=256u) {\n"
    " uint bit=(lm?j:2303u-j)*k; if(periodic) bit=(bit+1u)>>1;\n"
    " uint w=bit/32u,off=bit%32u;\n"
    " uint v=lamq_window(codes+co,wpr,w,off,width);\n"
    " v&=(1u<<width)-1u; row[j]=float((lm||periodic)?levels[level+v]:luts[(fid-3u)*4096u+v])*float(scales[so]); }\n"
    "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "for(uint step=1u;step<32u;step*=2u) { uint stride=step*72u;\n"
    " for(uint j=lane;j<1152u;j+=256u) { uint x=(j/stride)*2u*stride+j%stride,y=x+stride;\n"
    " float u=row[x],v=row[y]; row[x]=u+v;row[y]=u-v; }\n"
    " threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "const uint residues[3]={0x6b1d977eu,0x16472971u,0x1u}; float sum=0.0f;\n"
    "for(uint j=lane;j<2304u;j+=256u) { uint base=(j/72u)*72u,col=j%72u; float v=row[base];\n"
    " if(col==0u) { for(uint i=1u;i<72u;++i) v-=row[base+i]; } else { v+=row[j];\n"
    " for(uint i=1u;i<72u;++i) if(i!=col) { uint q=(col+71u-i)%71u;\n"
    " v+=row[base+i]*(((residues[q/32u]>>(q%32u))&1u)?1.0f:-1.0f); } }\n"
    " v*=signs[(ulong)b*2304u+j]*(1.0f/48.0f); rotated[j]=v; sum+=v*v; }\n"
    "sum=simd_sum(sum); if((lane&31u)==0u) sums[lane/32u]=sum;\n"
    "threadgroup_barrier(mem_flags::mem_threadgroup); float total=0.0f;\n"
    "for(uint i=0;i<8u;++i) total+=sums[i]; float inv=rsqrt(total/2304.0f+e.eps);\n"
    "for(uint j=lane;j<2304u;j+=256u) out[(ulong)t*2304u+j]=rotated[j]*inv*norm[j]; }\n"
    "struct Head { uint tokens,n,m,rate2,offset; float cap; uint storage; };\n"
    /* Last column occupies the low bits. Alternating (k,k+1) steps put
     * the wider field first when counting back from that column. */
    "inline uint head_rtr_bit(uint reverse_col,uint rate2){return (reverse_col*rate2+1u)/2u;}\n"
    "inline float head_value(device const uchar *p,uint i,bool half_storage){"
    "return half_storage?float(((device const half*)p)[i]):((device const float*)p)[i];}\n"
    "template<typename Table> inline void head_direct(device const float *x,device const uchar *codes,"
    "device const uchar *scales,device const Table *table,device float *y,"
    "constant Head &p,uint group,uint tid,uint lane) {\n"
    "uint hl=lane&15u,n=p.n,m=p.m,k=p.rate2/2u,blocks=(m+3u)/4u; uint hw=group*8u+tid/16u;\n"
    "uint t=hw/blocks,r0=(hw%blocks)*4u; if(t>=p.tokens)return;\n"
    "float acc[4]={}; auto xs=x+(ulong)t*n;\n"
    "if(k==6u)" QKV_LM_VALUE(6,"float(table[idx])")
    "else if(k==8u)" QKV_LM_VALUE(8,"float(table[idx])")
    "else { uint wpr=n*p.rate2/64u;\n"
    "for(uint col=hl;col<n;col+=16u) { uint bit=head_rtr_bit(n-1u-col,p.rate2),w=bit/32u,off=bit%32u;\n"
    "for(uint r=0;r<4u && r0+r<m;++r) { const device uint *row=(const device uint*)codes+(ulong)(r0+r)*wpr;\n"
    "uint v=lamq_window(row,wpr,w,off,12u);\n"
    "acc[r]+=float(table[v&4095u])*xs[col]; } } }\n"
    "#pragma unroll\n"
    "for(uint r=0;r<4u;++r){float s=acc[r];\n"
    "s+=simd_shuffle_xor(s,8u);s+=simd_shuffle_xor(s,4u);"
    "s+=simd_shuffle_xor(s,2u);s+=simd_shuffle_xor(s,1u);\n"
    "if(hl==0u&&r0+r<m)y[(ulong)t*m+r0+r]=s*head_value(scales,r0+r,p.storage&1u);}}\n"
    "kernel void native_target_head_project(device const float *x [[buffer(0)]],"
    "device const uchar *codes [[buffer(1)]],device const uchar *scales [[buffer(2)]],"
    "device const uchar *table [[buffer(3)]],device float *y [[buffer(4)]],"
    "constant Head &p [[buffer(5)]],uint group [[threadgroup_position_in_grid]],"
    "uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {\n"
    "if(p.storage&2u)head_direct(x,codes,scales,(device const half*)table,y,p,group,tid,lane);"
    "else head_direct(x,codes,scales,(device const float*)table,y,p,group,tid,lane); }\n"
    /* Persistent half-warp tiles follow the graph head's packed 16-column
     * windows. Keep native FP32 activations and tables; only dot summation
     * order changes. Stage the table once, and reuse each window over four
     * rows by default, or eight in register-cache mode. Only one 16-FP32
     * activation window is live, with four additional row accumulators.
     * Width specialization makes packed word shifts compile-time. */
    "template<uint Rate2,uint R,bool Interleaved,bool Pair=false> inline void head_tiled_dot(device const float *x,"
    "device const uchar *codes,device const uchar *scales,threadgroup const float *table,"
    "device float *y,constant Head &p,uint t,uint hw,uint stride,uint hl) {\n"
    "constexpr uint K=Rate2/2u;\n"
    "const uint n=p.n,m=p.m,blocks=(m+R-1u)/R,wpr=n*Rate2/64u;\n"
    /* Start of a 16-column tile is aligned to 8, 16 or 32 bits. */
    "constexpr uint max_off=(Rate2&1u)?24u:((K&1u)?16u:0u);\n"
    "constexpr uint rtr_words=((15u*Rate2+1u)/2u+12u+max_off+31u)/32u;\n"
    "for(;hw<blocks;hw+=stride) { uint r0=hw*R;float acc[R]={},acc2[R]={};\n"
    "for(uint col=hl*16u;col<n;col+=256u) {\n"
    "const device float4 *px=(const device float4*)(x+(ulong)t*n+col);\n"
    "float4 a[4]={px[0],px[1],px[2],px[3]};\n"
    "float4 a2[4]; if(Pair){const device float4 *px2=(const device float4*)(x+(ulong)min(t+1u,p.tokens-1u)*n+col);"
    "for(uint i=0;i<4u;++i)a2[i]=px2[i];}\n"
    /* Complete tiles have one aligned uint4 per source word. The final
     * partial tile keeps row-major bytes and uses the original extractor. */
    "uint4 packed[4]={}; bool vector_tile=Interleaved && r0+4u<=m;\n"
    "if(vector_tile) { uint bit=(K==6u || K==8u)?col*K:(n-col-16u)*Rate2/2u,w=bit/32u;\n"
    "const device uint4 *q=(const device uint4*)codes+(ulong)hw*wpr+w;\n"
    "const uint count=(K==6u || K==8u)?K/2u:rtr_words;\n"
    "#pragma unroll\n"
    "for(uint i=0;i<count;++i)if(w+i<wpr)packed[i]=q[i]; }\n"
    "#pragma unroll\n"
    "for(uint r=0;r<R;++r) { uint row=min(r0+r,m-1u);float v=0.0f,v2=0.0f;\n"
    "if(K==6u || K==8u) {\n"
    "const device uchar *q=codes+(ulong)row*n*K/8u+col*K/8u;\n"
    "#pragma unroll\n"
    "for(uint b=0;b<4u;++b) { const device uchar *z=q+b*K/2u;\n"
    "uint bits; if(vector_tile) { uint bit=b*4u*K,wi=bit/32u,off=bit%32u;\n"
    "bits=packed[wi][r]>>off; if(off+4u*K>32u)bits|=packed[wi+1u][r]<<(32u-off); }\n"
    "else { bits=uint(z[0])|(uint(z[1])<<8u)|(uint(z[2])<<16u);\n"
    "if(K==8u)bits|=uint(z[3])<<24u; }\n"
    "#pragma unroll\n"
    "for(uint j=0;j<4u;++j){float w=table[(bits>>(j*K))&((1u<<K)-1u)];v+=w*a[b][j];if(Pair)v2+=w*a2[b][j];} }\n"
    "} else { uint bit=(n-col-16u)*Rate2/2u,w=bit/32u;\n"
    "const device uint *q=(const device uint*)codes+(ulong)row*wpr+w;\n"
    "uint words[4]={};\n"
    "#pragma unroll\n"
    "for(uint i=0;i<rtr_words;++i)\n"
    "words[i]=vector_tile?packed[i][r]:w+i<wpr?q[i]:0u;\n"
    "uint align=bit%32u; if(align) {\n"
    "#pragma unroll\n"
    "for(uint i=0;i<3u;++i)words[i]=(words[i]>>align)|(words[i+1u]<<(32u-align)); }\n"
    "#pragma unroll\n"
    "for(uint j=0;j<16u;++j) { const uint shift=head_rtr_bit(15u-j,Rate2),wi=shift/32u,off=shift%32u;\n"
    "uint idx=lamq_window(words,4u,wi,off,12u);\n"
    "float w=table[idx&4095u];v+=w*a[j/4u][j%4u];if(Pair)v2+=w*a2[j/4u][j%4u]; } } acc[r]+=v;if(Pair)acc2[r]+=v2; } }\n"
    "#pragma unroll\n"
    "for(uint r=0;r<R;++r){float s=acc[r];\n"
    "s+=simd_shuffle_xor(s,8u);s+=simd_shuffle_xor(s,4u);"
    "s+=simd_shuffle_xor(s,2u);s+=simd_shuffle_xor(s,1u);\n"
    "if(hl==0u&&r0+r<m)y[(ulong)t*m+r0+r]=s*head_value(scales,r0+r,p.storage&1u);"
    "if(Pair){float s2=acc2[r];s2+=simd_shuffle_xor(s2,8u);s2+=simd_shuffle_xor(s2,4u);"
    "s2+=simd_shuffle_xor(s2,2u);s2+=simd_shuffle_xor(s2,1u);"
    "if(hl==0u&&r0+r<m&&t+1u<p.tokens)y[(ulong)(t+1u)*m+r0+r]=s2*head_value(scales,r0+r,p.storage&1u);} } } }\n"
    "template<uint R,bool Interleaved,bool Pair=false> inline void head_tiled_dispatch(device const float *x,"
    "device const uchar *codes,device const uchar *scales,device const uchar *table,"
    "device float *y,constant Head &p,uint2 group,uint2 groups,uint tid,uint lane,"
    "threadgroup float *staged) {\n"
    "uint k=p.rate2/2u,count=(k==6u || k==8u)?(1u<<k):4096u;\n"
    "for(uint i=tid;i<count;i+=256u)staged[i]=head_value(table,i,p.storage&2u);\n"
    "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "uint hw=group.x*16u+tid/16u,stride=groups.x*16u,hl=lane&15u;\n"
    "uint t=group.y*(Pair?2u:1u);switch(p.rate2) {\n"
    "case 2:head_tiled_dot<2,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break;\n"
    "case 3:head_tiled_dot<3,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break;\n"
    "case 4:head_tiled_dot<4,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break;\n"
    "case 5:head_tiled_dot<5,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break;\n"
    "case 6:head_tiled_dot<6,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break;\n"
    "case 7:head_tiled_dot<7,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break;\n"
    "case 8:head_tiled_dot<8,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break;\n"
    "case 12:head_tiled_dot<12,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break;\n"
    "case 16:head_tiled_dot<16,R,Interleaved,Pair>(x,codes,scales,staged,y,p,t,hw,stride,hl);break; } }\n"
    "kernel void native_target_head_project_tiled(device const float *x [[buffer(0)]],"
    "device const uchar *codes [[buffer(1)]],device const uchar *scales [[buffer(2)]],"
    "device const uchar *table [[buffer(3)]],device float *y [[buffer(4)]],"
    "constant Head &p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],"
    "uint2 groups [[threadgroups_per_grid]],uint tid [[thread_index_in_threadgroup]],"
    "uint lane [[thread_index_in_simdgroup]]) {\n"
    "threadgroup float staged[4096]; head_tiled_dispatch<4,false>(x,codes,scales,table,y,p,group,groups,tid,lane,staged); }\n"
    "kernel void native_target_head_project_paired(device const float *x [[buffer(0)]],"
    "device const uchar *codes [[buffer(1)]],device const uchar *scales [[buffer(2)]],"
    "device const uchar *table [[buffer(3)]],device float *y [[buffer(4)]],"
    "constant Head &p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],"
    "uint2 groups [[threadgroups_per_grid]],uint tid [[thread_index_in_threadgroup]],"
    "uint lane [[thread_index_in_simdgroup]]) {\n"
    "threadgroup float staged[4096]; head_tiled_dispatch<4,false,true>(x,codes,scales,table,y,p,group,groups,tid,lane,staged); }\n"
    "kernel void native_target_head_project_interleaved(device const float *x [[buffer(0)]],"
    "device const uchar *codes [[buffer(1)]],device const uchar *scales [[buffer(2)]],"
    "device const uchar *table [[buffer(3)]],device float *y [[buffer(4)]],"
    "constant Head &p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],"
    "uint2 groups [[threadgroups_per_grid]],uint tid [[thread_index_in_threadgroup]],"
    "uint lane [[thread_index_in_simdgroup]]) {\n"
    "threadgroup float staged[4096]; head_tiled_dispatch<4,true>(x,codes,scales,table,y,p,group,groups,tid,lane,staged); }\n"
    "kernel void native_target_head_project_register_cached(device const float *x [[buffer(0)]],"
    "device const uchar *codes [[buffer(1)]],device const uchar *scales [[buffer(2)]],"
    "device const uchar *table [[buffer(3)]],device float *y [[buffer(4)]],"
    "constant Head &p [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],"
    "uint2 groups [[threadgroups_per_grid]],uint tid [[thread_index_in_threadgroup]],"
    "uint lane [[thread_index_in_simdgroup]]) {\n"
    "threadgroup float staged[4096]; head_tiled_dispatch<8,false>(x,codes,scales,table,y,p,group,groups,tid,lane,staged); }\n"
    /* Use precise tanh only in the unsaturated range, including for greedy.
     * Safe arithmetic mode alone does not select precise intrinsics. */
    "inline float head_softcap(float s,float cap){"
    "if(cap>0.0f){float x=s/cap;return x>=10.0f?cap:x<=-10.0f?-cap:cap*precise::tanh(x);}return s;}\n"
    "kernel void native_target_head_scatter(device const float *logits [[buffer(0)]],"
    "device const int *order [[buffer(1)]],device float *output [[buffer(2)]],"
    "constant Head &p [[buffer(3)]],constant uint &vocab [[buffer(4)]],"
    "uint j [[thread_position_in_grid]]) {"
    "if(j>=p.tokens*p.m)return;uint t=j/p.m,r=j%p.m;"
    "output[(ulong)t*vocab+uint(order[p.offset+r])]=head_softcap(logits[j],p.cap);}\n"
    "kernel void native_target_head_reduce(device const float *logits [[buffer(0)]],"
    "device const int *order [[buffer(1)]],device float *scores [[buffer(2)]],"
    "device int *ids [[buffer(3)]],constant Head &p [[buffer(4)]],"
    "uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {\n"
    "LamqWinner best={-INFINITY,UINT_MAX};\n"
    "for(uint j=lane;j<p.m;j+=256u) { float s=logits[(ulong)t*p.m+j];"
    "best=lamq_best(best,lamq_candidate(head_softcap(s,p.cap),uint(order[p.offset+j]))); }\n"
    "threadgroup LamqWinner partial[8];\n"
    "best=lamq_reduce_winner<256>(best,partial,lane);\n"
    "if(!lane){if(p.offset)best=lamq_best(best,LamqWinner{scores[t],uint(ids[t])});"
    "scores[t]=best.score;ids[t]=int(best.token);} }\n";

id<MTLLibrary> native_target_roots_library(id<MTLDevice> device, NSError **error) {
    MTLCompileOptions *options=lamq_safe_options(NO);
    return [device newLibraryWithSource:source options:options error:error];
}

static int pipeline_ok(id<MTLComputePipelineState> pipeline, unsigned threads) {
    return pipeline && pipeline.threadExecutionWidth==32 &&
        pipeline.maxTotalThreadsPerThreadgroup>=threads;
}

int native_target_embedding_upload(id<MTLDevice> device, const embed_init *s,
    id<MTLBuffer> __strong buffers[NTE_BUFFER_COUNT]) {
    if (!device || !s || !buffers || !s->fast || s->hidden_size!=2304 ||
        !s->vocab_size || s->vocab_size>INT32_MAX || !s->bucket_count ||
        s->bucket_count>UINT32_MAX/2304 || !s->fast_codes_count ||
        s->fast_codes_count>UINT32_MAX || s->fast_scales_count!=s->vocab_size ||
        !s->fast_levels_count || s->fast_levels_count>UINT32_MAX ||
        s->norm.count!=2304) return 0;
    const void *data[]={s->inv_order,s->fast_b_hi,s->fast_b_dims,s->fast_codes,
        s->fast_scales,s->fast_levels,s->fast_rtr_luts,s->fast_signs_all,s->norm.data};
    size_t sizes[]={s->vocab_size*4,s->bucket_count*4,s->bucket_count*24,
        s->fast_codes_count*4,s->fast_scales_count*2,s->fast_levels_count*2,
        4*4096*2,s->bucket_count*2304*4,2304*4};
    id<MTLBuffer> uploaded[9]={nil};
    for (unsigned i=0;i<9;++i) {
        if (!data[i] || buffers[NTE_INVERSE+i]) return 0;
        uploaded[i]=[device newBufferWithBytes:data[i] length:sizes[i] options:MTLResourceStorageModeShared];
        if (!uploaded[i]) return 0;
    }
    for (unsigned i=0;i<9;++i) buffers[NTE_INVERSE+i]=uploaded[i];
    return 1;
}

static id<MTLBuffer> upload_values(id<MTLDevice> device, const float *values, size_t n,
    uint32_t exact_f16, uint32_t bit, uint32_t *storage) {
    if (exact_f16) {
        uint16_t *half=malloc(n*sizeof(*half));
        if (!half) return nil;
        int exact=native_target_head_exact_half(values,half,n);
        id<MTLBuffer> buffer=exact?[device newBufferWithBytes:half length:n*2
            options:MTLResourceStorageModeShared]:nil;
        free(half);
        if (exact) {
            if (buffer) *storage|=bit;
            return buffer;
        }
    }
    return [device newBufferWithBytes:values length:n*4 options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> upload_floats(id<MTLDevice> device, const head_raw_tensor *t, size_t n,
    uint32_t exact_f16, uint32_t bit, uint32_t *storage) {
    int half=!strcmp(t->dtype+1,"f2");
    if ((!half && strcmp(t->dtype+1,"f4")) || !t->data || t->rank!=1 ||
        t->shape[0]!=n || t->bytes!=n*(half?2:4) ||
        (t->dtype[0]!='<' && t->dtype[0]!='>' && t->dtype[0]!='=')) return nil;
    initialized_tensor values={0};
    if (tensor_init_f32(&values,t->data,t->bytes,half?TENSOR_INIT_F16:TENSOR_INIT_F32,
        t->dtype[0]!='>')) return nil;
    id<MTLBuffer> buffer=upload_values(device,values.data,n,exact_f16,bit,storage);
    tensor_init_free(&values);
    return buffer;
}

int native_target_head_upload_bucket(id<MTLDevice> device, uint32_t hidden,
    const head_bucket *b, native_target_head_binding *binding) {
    return native_target_head_upload_bucket_layout(device,hidden,b,binding,0);
}

int native_target_head_upload_bucket_layout(id<MTLDevice> device, uint32_t hidden,
    const head_bucket *b, native_target_head_binding *binding, uint32_t word_interleaved) {
    return native_target_head_upload_bucket_storage(device,hidden,b,binding,word_interleaved,0);
}

int native_target_head_upload_bucket_storage(id<MTLDevice> device, uint32_t hidden,
    const head_bucket *b, native_target_head_binding *binding, uint32_t word_interleaved, uint32_t exact_f16) {
    if (exact_f16>1 || word_interleaved>1 || (word_interleaved && hidden%16u)) return 0;
    if (!device || !b || !binding || b->rows>INT32_MAX || b->k>8 ||
        !native_dense_rotation_factor(hidden) || !b->signs.data || b->signs.count!=hidden) return 0;
    native_target_head_bucket shape={(uint32_t)b->rows,b->k};
    native_target_head_config c={1,hidden,shape.rows,1,0,0};
    size_t sizes[NTH_BUCKET_BUFFER_COUNT];
    if (!native_target_head_sizes(c,shape,sizes) || !b->codes.data || b->codes.bytes!=sizes[NTH_CODES]) return 0;
    int lm=b->k==6 || b->k==8;
    if (!inkling_rate_matches(head_format_id(b->format),b->k)) return 0;
    size_t stride=sizes[NTH_CODES]/b->rows;
    if (lm ? (strcmp(b->codes.dtype+1,"u1") ||
        !((b->codes.rank==1 && b->codes.shape[0]==b->codes.bytes) ||
          (b->codes.rank==2 && b->codes.shape[0]==b->rows && b->codes.shape[1]==stride))) :
        (b->g!=1 || b->K!=4096 || b->hash_mult || strcmp(b->codes.dtype+1,"u4") ||
        b->codes.rank!=2 || b->codes.shape[0]!=b->rows || b->codes.shape[1]!=stride/4 ||
        (b->codes.dtype[0]!='<' && b->codes.dtype[0]!='>' && b->codes.dtype[0]!='='))) return 0;
    if (lm && (!b->levels.data || b->levels.count!=(1u<<(uint32_t)b->k))) return 0;
    for (unsigned i=0;i<NTH_BUCKET_BUFFER_COUNT;++i) if (binding->buffers[i]) return 0;
    id<MTLBuffer> codes=word_interleaved?
        [device newBufferWithLength:sizes[NTH_CODES] options:MTLResourceStorageModeShared]:
        [device newBufferWithBytes:b->codes.data length:sizes[NTH_CODES] options:MTLResourceStorageModeShared];
    if (!codes) return 0;
    if (word_interleaved) {
        native_target_head_interleave_words(codes.contents,b->codes.data,shape.rows,(uint32_t)(stride/4),
            !lm && b->codes.dtype[0]=='>');
    } else if (!lm && b->codes.dtype[0]=='>') {
        uint32_t *words=codes.contents;
        for (size_t i=0;i<sizes[NTH_CODES]/4;++i) words[i]=__builtin_bswap32(words[i]);
    }
    uint32_t storage=0;
    id<MTLBuffer> scales=upload_floats(device,&b->scales,b->rows,exact_f16,NTH_SCALE_F16,&storage);
    id<MTLBuffer> table=lm?upload_values(device,b->levels.data,b->levels.count,exact_f16,NTH_TABLE_F16,&storage):
        upload_floats(device,&b->lut,4096,exact_f16,NTH_TABLE_F16,&storage);
    id<MTLBuffer> signs=[device newBufferWithBytes:b->signs.data length:sizes[NTH_SIGNS] options:MTLResourceStorageModeShared];
    if (!scales || !table || !signs) return 0;
    binding->shape=shape;
    binding->word_interleaved=word_interleaved;
    binding->storage=storage;
    binding->buffers[NTH_CODES]=codes;
    binding->buffers[NTH_SCALES]=scales;
    binding->buffers[NTH_TABLE]=table;
    binding->buffers[NTH_SIGNS]=signs;
    return 1;
}

int native_target_embedding_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_target_embedding_config c,
    size_t code_words, size_t scales, size_t levels,
    id<MTLBuffer> const buffers[NTE_BUFFER_COUNT]) {
    if (!encoder || !pipeline_ok(pipeline,256) || !buffers || !c.tokens ||
        !c.vocabulary || c.vocabulary>INT32_MAX || !c.buckets ||
        c.buckets>UINT32_MAX/2304 || c.tokens>UINT32_MAX/2304 ||
        !isfinite(c.eps) || c.eps<=0 || !code_words || code_words>UINT32_MAX ||
        scales<c.vocabulary || scales>UINT32_MAX || !levels || levels>UINT32_MAX) return 0;
    size_t bytes[]={c.tokens*4ull,c.vocabulary*4ull,c.buckets*4ull,c.buckets*24ull,
        code_words*4,scales*2,levels*2,4*4096*2,c.buckets*2304ull*4,2304*4,c.tokens*2304ull*4};
    for (unsigned i=0;i<NTE_BUFFER_COUNT;++i) {
        if (!buffers[i] || buffers[i].length<bytes[i]) return 0;
        for (unsigned j=0;j<i;++j) if (buffers[i]==buffers[j]) return 0;
    }
    [encoder setComputePipelineState:pipeline];
    for (unsigned i=0;i<NTE_BUFFER_COUNT;++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:&c length:sizeof(c) atIndex:NTE_BUFFER_COUNT];
    [encoder dispatchThreadgroups:MTLSizeMake(c.tokens,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 1;
}

typedef struct { uint32_t tokens,n,m,rate2,offset; float cap; uint32_t storage; } head_dispatch;

int native_target_head_encode_logits(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    id<MTLComputePipelineState> reduce, native_target_head_config c,
    const native_target_head_binding *buckets, id<MTLBuffer> order,
    id<MTLBuffer> input, id<MTLBuffer> rotated, id<MTLBuffer> logits,
    id<MTLBuffer> best, id<MTLBuffer> ids,
    id<MTLComputePipelineState> scatter, id<MTLBuffer> output) {
    if (!encoder || !pipeline_ok(rotate,256) || !pipeline_ok(project,c.tiled?256:128) ||
        !pipeline_ok(reduce,256) || !buckets || !native_dense_rotation_factor(c.hidden) ||
        !c.buckets || c.buckets>c.vocabulary || c.tiled>4 ||
        (c.tiled && c.hidden%16u)) return 0;
    if (output && (!pipeline_ok(scatter,256) || output.device!=encoder.device ||
        scatter.device!=encoder.device || output.hazardTrackingMode==MTLHazardTrackingModeUntracked ||
        output.length<(size_t)c.tokens*c.vocabulary*sizeof(float))) return 0;
    size_t offset=0,max_rows=0;
    id<MTLBuffer> common[]={order,input,rotated,logits,best,ids,output};
    unsigned count=output?7:6;
    for (uint32_t i=0;i<c.buckets;++i) {
        size_t bytes[NTH_BUCKET_BUFFER_COUNT];
        native_target_head_bucket b=buckets[i].shape;
        if (buckets[i].word_interleaved!=(c.tiled==3) || !native_target_head_sizes(c,b,bytes) || b.rows>c.vocabulary-offset) return 0;
        if (buckets[i].storage&~(NTH_SCALE_F16|NTH_TABLE_F16)) return 0;
        if (buckets[i].storage&NTH_SCALE_F16) bytes[NTH_SCALES]/=2;
        if (buckets[i].storage&NTH_TABLE_F16) bytes[NTH_TABLE]/=2;
        for (unsigned j=0;j<NTH_BUCKET_BUFFER_COUNT;++j) {
            id<MTLBuffer> buffer=buckets[i].buffers[j];
            if (!buffer || buffer.length<bytes[j]) return 0;
            for (unsigned k=0;k<count;++k) if (buffer==common[k]) return 0;
        }
        offset+=b.rows;
        if (b.rows>max_rows) max_rows=b.rows;
    }
    if (offset!=c.vocabulary) return 0;
    size_t bytes[]={c.vocabulary*4ull,c.tokens*c.hidden*4ull,c.tokens*c.hidden*4ull,
        c.tokens*max_rows*4,c.tokens*4ull,c.tokens*4ull,(size_t)c.tokens*c.vocabulary*4};
    for (unsigned i=0;i<count;++i) {
        if (!common[i] || common[i].length<bytes[i]) return 0;
        for (unsigned j=0;j<i;++j) if (common[i]==common[j]) return 0;
    }
    offset=0;
    for (uint32_t i=0;i<c.buckets;++i) {
        const native_target_head_binding *b=buckets+i;
        head_dispatch p={c.tokens,c.hidden,b->shape.rows,(uint32_t)(2*b->shape.k),(uint32_t)offset,c.cap,b->storage};
        native_dense_rotation_encode(encoder,rotate,c.tokens,c.hidden,0,input,b->buffers[NTH_SIGNS],rotated);
        [encoder setComputePipelineState:project];
        [encoder setBuffer:rotated offset:0 atIndex:0];
        for (unsigned j=0;j<3;++j) [encoder setBuffer:b->buffers[j] offset:0 atIndex:j+1];
        [encoder setBuffer:logits offset:0 atIndex:4];
        [encoder setBytes:&p length:sizeof(p) atIndex:5];
        size_t tasks=(size_t)c.tokens*((p.m+3u)/4u);
        if (c.tiled) {
            size_t rows=c.tiled==2?8:4;
            size_t groups=((p.m+rows-1)/rows+15u)/16u;
            size_t cap=640/rows;
            if (groups>cap) groups=cap;
            [encoder dispatchThreadgroups:MTLSizeMake(groups,c.tiled==4?(c.tokens+1u)/2u:c.tokens,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        } else {
            [encoder dispatchThreadgroups:MTLSizeMake((tasks+7)/8,1,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [encoder setComputePipelineState:reduce];
        [encoder setBuffer:logits offset:0 atIndex:0];
        [encoder setBuffer:order offset:0 atIndex:1];
        [encoder setBuffer:best offset:0 atIndex:2];
        [encoder setBuffer:ids offset:0 atIndex:3];
        [encoder setBytes:&p length:sizeof(p) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake(c.tokens,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (output) {
            [encoder setComputePipelineState:scatter];
            [encoder setBuffer:logits offset:0 atIndex:0];
            [encoder setBuffer:order offset:0 atIndex:1];
            [encoder setBuffer:output offset:0 atIndex:2];
            [encoder setBytes:&p length:sizeof(p) atIndex:3];
            [encoder setBytes:&c.vocabulary length:sizeof(c.vocabulary) atIndex:4];
            size_t elements=(size_t)c.tokens*p.m;
            [encoder dispatchThreadgroups:MTLSizeMake((elements+255)/256,1,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        offset+=p.m;
    }
    return 1;
}

int native_target_head_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> rotate, id<MTLComputePipelineState> project,
    id<MTLComputePipelineState> reduce, native_target_head_config c,
    const native_target_head_binding *buckets, id<MTLBuffer> order,
    id<MTLBuffer> input, id<MTLBuffer> rotated, id<MTLBuffer> logits,
    id<MTLBuffer> best, id<MTLBuffer> ids) {
    return native_target_head_encode_logits(encoder,rotate,project,reduce,c,buckets,
        order,input,rotated,logits,best,ids,nil,nil);
}
