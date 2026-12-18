// The ordinary shared expert uses one packed gate/up GEMV and one down
// GEMV. Each rotation and rank-16 product reads the same immutable row.
// The existing tracked buffers order the two phases around the GEMV.
#include "native_qwen4_shared_linear.h"
static _Thread_local unsigned shared_gu,shared_down;
void q4_shared_counts(unsigned pos){
    fprintf(stderr,"q4_shared %u %u %u\n",pos,shared_gu,shared_down);
    shared_gu=shared_down=0;
}
int q4_shared_phase(native_qwen4_shared_post *s,void *command,
        const native_qwen4_shared_linear *stage,
        const native_qwen4_shared_projection_view *first,
        const native_qwen4_shared_projection_view *second,void *x,void *out) {
    if(!s || !command || !stage || !first || !x || !s->parallelDX)return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->a.device;
    unsigned count=second?2:1;
    const uint32_t n=second?2048:512, m=second?512:2048;
    const native_qwen4_shared_projection_view *p[]={first,second};
    id<MTLComputePipelineState> rot=q4_rotation_pipeline(stage->rotation,n);
    if(cb.device!=dev || rot.device!=dev)return 0;
    for(unsigned i=0;i<count;i++){
        const native_qwen4_shared_projection_view *v=p[i];
        if(v->n!=n || v->m!=m || v->lora_rank!=16)return 0;
        void *args[]={x,v->s_in,stage->rotated,v->lora_a,(__bridge void *)s->parallelDX,
                      stage->raw,v->lora_b,out,v->row_scale};
        const size_t bytes[]={2*n,n,2*n*count,32*n,256*count,4*m*count,32*m,2*m*count,2*m};
        if(!lamq_validate_buffers(dev,args,bytes,out?(v->row_scale?9:8):5))return 0;
    }
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if(!enc)return 0;
#define SH_BIND(ptr,off,slot) [enc setBuffer:(__bridge id<MTLBuffer>)(ptr) offset:(off) atIndex:(slot)]
    if(!out){
        [enc setComputePipelineState:rot];
        SH_BIND(x,0,0);
        SH_BIND(stage->rotated,0,2);
        for(unsigned i=0;i<count;i++){
            const uint32_t group=0x100u<<i;
            SH_BIND(p[i]->s_in,0,1);
            [enc setBytes:&group length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        [enc setComputePipelineState:s->a];
        [enc setBytes:&n length:4 atIndex:3];
        for(unsigned i=0;i<count;i++){
            SH_BIND(p[i]->lora_a,0,1);
            [enc setBuffer:s->parallelDX offset:256*i atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
        }
    }else{
        if(second)shared_gu++;else shared_down++;
        [enc setComputePipelineState:s->b];
        for(unsigned i=0;i<count;i++){
            uint32_t scaled=p[i]->row_scale!=NULL;
            [enc setBuffer:s->parallelDX offset:256*i atIndex:0];
            SH_BIND(p[i]->lora_b,0,1);
            SH_BIND(stage->raw,4*m*i,2);
            SH_BIND(scaled?p[i]->row_scale:p[i]->lora_b,0,3);
            SH_BIND(out,2*m*i,4);
            [enc setBytes:&scaled length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(m/8,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
    }
#undef SH_BIND
    [enc endEncoding];
    return 1;
}
