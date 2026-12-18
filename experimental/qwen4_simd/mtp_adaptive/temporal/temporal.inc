#include "native_qwen4_attn_block.h"
#include "lamq_metal.h"
static int prepare_temporal(native_qwen4_attn_bridge *s,id<MTLDevice> dev,MTLCompileOptions *fast){
    NSString *src=@TEMPORAL_SOURCE;
    MTLCompileOptions *safe=lamq_safe_options(YES);
    NSString *names[]={@"temporal_ab",@"temporal_pre",@"temporal_step",@"temporal_post"};
    if(!safe)return 0;
    id<MTLLibrary> lib=nil;
    for(unsigned i=0;i<4;i++){
        NSError *err=nil;
        NSString *text=i?src:[@"#define FAST_AB 1\n" stringByAppendingString:src];
        if(i<2)lib=[dev newLibraryWithSource:text options:i?safe:fast error:&err];
        if(!lib){NSLog(@"%@",err);return 0;}
        id<MTLFunction> fn=[lib newFunctionWithName:names[i]];
        if(!fn)return 0;
        s->pass[i]=[dev newComputePipelineStateWithFunction:fn error:&err];
        if(s->pass[i].threadExecutionWidth!=32 || s->pass[i].maxTotalThreadsPerThreadgroup<128)return 0;
    }
    s->rows=[dev newBufferWithLength:8*(8192+4096+64)*4
           options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
    return s->rows!=nil;
}
static _Thread_local unsigned groups,steps;
void temporal_count(unsigned pos){
    fprintf(stderr,"temporal %u %u %u\n",pos,groups,steps);
    groups=steps=0;
}
int temporal_encode(native_qwen4_prefix *p,native_qwen4_attn_block *s,void *command,
                    unsigned first,unsigned n,q4_group *w){
    native_qwen4_attn_bridge *bridge=s->bridge;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if(!bridge || !bridge->rows || bridge->rows.device!=cb.device || !p->chain ||
       p->chain->cache || n<2 || n>8 || (n>4 && !w->warm_loop) || !s->linear || s->full)return 0;
    const native_qwen4_gdn_inputs *g=s->linear;
    // Reserve in chronological order even when the shader elides prompt
    // stores. The fourth output must wrap onto the original input.
    void *conv[4]={},*rec[4]={};
    for(unsigned t=0;t<n;t++){
        native_qwen4_token_buffers b;
        if(!native_qwen4_token_cache_next(p->cache,first+t,s->layer,&b))return 0;
        unsigned in=(t+3)&3,out=t&3;
        if(!t){conv[in]=b.gdn.conv_in;rec[in]=b.gdn.rec_in;}
        if(conv[in]!=b.gdn.conv_in || rec[in]!=b.gdn.rec_in ||
           (t>=3 && (conv[out]!=b.gdn.conv_out || rec[out]!=b.gdn.rec_out)))return 0;
        conv[out]=b.gdn.conv_out;
        rec[out]=b.gdn.rec_out;
    }
    void *fixed[]={s->wa,s->wb,g->conv,g->a_exp_neg,g->dt_bias,g->norm};
    size_t lengths[]={131072,131072,131072,128,128,512};
    if(!lamq_validate_buffers(cb.device,fixed,lengths,6))return 0;
    for(unsigned i=0;i<n;i++){
        void *v[]={w->x[i],w->raw[i],w->aux[i],w->core[i]};
        size_t sizes[]={4096,32768,8192,8192};
        if(!lamq_validate_buffers(cb.device,v,sizes,4))return 0;
    }
    if(n==2){conv[2]=conv[3];rec[2]=rec[3];}
    for(unsigned i=0;i<4;i++){
        void *v[]={conv[i],rec[i]};
        size_t sizes[]={98304,2097152};
        if(!lamq_validate_buffers(cb.device,v,sizes,2))return 0;
    }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if(!e)return 0;
#define BUF(k,v) [e setBuffer:(__bridge id<MTLBuffer>)(v) offset:0 atIndex:(k)]
#define ROW(k) [e setBuffer:bridge->rows offset:0 atIndex:(k)]
#define GRID(x,y,z) [e dispatchThreadgroups:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(z,1,1)]
    [e setComputePipelineState:bridge->pass[0]];
    for(unsigned i=0;i<8;i++)BUF(i,w->x[i<n?i:0]);
    BUF(8,s->wa);BUF(9,s->wb);ROW(10);
    GRID(16,n,128);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:bridge->pass[1]];
    for(unsigned i=0;i<8;i++)BUF(i,w->raw[i<n?i:0]);
    for(unsigned i=0;i<4;i++)BUF(8+i,conv[i]);
    BUF(12,g->conv);ROW(13);[e setBytes:&n length:4 atIndex:14];
    BUF(15,g->a_exp_neg);BUF(16,g->dt_bias);
    GRID(64,1,128);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:bridge->pass[2]];
    for(unsigned i=0;i<4;i++)BUF(i,rec[i]);
    ROW(4);[e setBytes:&n length:4 atIndex:5];
    GRID(4096,1,32);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:bridge->pass[3]];
    for(unsigned i=0;i<8;i++){BUF(i,w->aux[i<n?i:0]);BUF(8+i,w->core[i<n?i:0]);}
    BUF(16,g->norm);ROW(17);
    GRID(32,n,128);
    [e endEncoding];
#undef BUF
#undef ROW
#undef GRID
    ++groups;steps+=n;
    return 1;
}
