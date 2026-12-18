#include "native_qwen4_attn_block.h"
#include "lamq_metal.h"
static _Thread_local unsigned causal_groups,causal_tokens,kv_groups;
void causal_count(unsigned pos){
    fprintf(stderr,"causal_batch %u %u %u %u\n",pos,causal_groups,causal_tokens,kv_groups);
    causal_groups=causal_tokens=kv_groups=0;
}

// Each query has a private output and an independent causal upper bound.
// The K buffer is reused for output only after all cache appends finish.
int causal_rows(native_qwen4_prefix *p,void *cmd,unsigned layer,unsigned first,
                unsigned n,const native_qwen4_full_io *io,q4_group *w,int tiled){
    native_qwen4_full_attention *s=p->attention;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)cmd;
    if(!s || !io || io->keys || io->values || layer%4!=3 || n<2 || n>8 ||
       first>2048-n || cb.device!=s->append.device || cb.status!=MTLCommandBufferStatusNotEnqueued)return 0;
    void *args[38]={io->q_norm,io->k_norm,io->cosine,io->sine};
    size_t bytes[38]={512,512,128*(first+n),128*(first+n),1024*(first+n),1024*(first+n)};
    for(unsigned i=0;i<n;i++){
        native_qwen4_token_buffers state;
        if(!native_qwen4_token_cache_next(p->cache,first+i,layer,&state))return 0;
        if(!i){args[4]=state.keys;args[5]=state.values;}
        else if(args[4]!=state.keys || args[5]!=state.values)return 0;
        unsigned a=6+4*i;
        args[a]=w->aux[i];bytes[a]=16384;
        args[a+1]=w->core[i];bytes[a+1]=8192;
        args[a+2]=w->rotated[i];bytes[a+2]=1024;
        args[a+3]=w->raw[i];bytes[a+3]=8192;
    }
    uint64_t gpu[38]={},host[38]={};
    for(unsigned i=0;i<6+4*n;i++){
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)args[i];
        if(!b || b.device!=cb.device || b.length<bytes[i] ||
           b.hazardTrackingMode!=MTLHazardTrackingModeTracked)return 0;
        if(@available(macOS 13.0,*))gpu[i]=b.gpuAddress;
        if(!gpu[i])return 0;
        if(b.storageMode==MTLStorageModeShared)host[i]=(uintptr_t)b.contents;
        else if(b.storageMode!=MTLStorageModePrivate)return 0;
        for(unsigned j=0;j<i;j++)
            if(lamq_overlap(gpu[i],gpu[j],bytes[i],bytes[j]) ||
               lamq_overlap(host[i],host[j],bytes[i],bytes[j]))return 0;
    }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if(!e)return 0;
#define CAUSAL_BIND(ptr,k) [e setBuffer:(__bridge id<MTLBuffer>)(ptr) offset:0 atIndex:(k)]
    [e setComputePipelineState:s->append];
    for(unsigned i=0;i<6;i++)CAUSAL_BIND(args[i],i+3);
    for(unsigned i=0;i<n;i++){
        unsigned pos=first+i;
        CAUSAL_BIND(w->aux[i],0);CAUSAL_BIND(w->core[i],1);
        CAUSAL_BIND(w->rotated[i],2);CAUSAL_BIND(w->raw[i],9);
        [e setBytes:&pos length:4 atIndex:10];
        [e dispatchThreadgroups:MTLSizeMake(18,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:s->attend];
    CAUSAL_BIND(args[4],1);CAUSAL_BIND(args[5],2);
    for(unsigned i=0;i<n;i++){
        unsigned pos=first+i;
        CAUSAL_BIND(w->raw[i],0);CAUSAL_BIND(w->aux[i],3);CAUSAL_BIND(w->core[i],4);
        [e setBytes:&pos length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
    }
    [e endEncoding];
#undef CAUSAL_BIND
    ++causal_groups;causal_tokens+=n;kv_groups+=2*tiled;
    return 1;
}
