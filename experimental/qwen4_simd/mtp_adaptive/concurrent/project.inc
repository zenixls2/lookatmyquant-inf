// Independent LoRA-A and input rotation share x read-only. End this
// encoder before the dense projection consumes the tracked rotations.
// The B encoder depends on both producers and only writes its own row.
extern id<MTLComputePipelineState> q4_rotation_pipeline(void *,unsigned);
static _Thread_local unsigned pre_groups, post_groups, pre_rows, post_rows;
void q4_projection_counts(unsigned pos,unsigned width) {
    fprintf(stderr,"parallel_proj %u %u %u %u %u %u\n",pos,width,pre_groups,post_groups,pre_rows,post_rows);
    pre_groups=post_groups=pre_rows=post_rows=0;
}

int q4_parallel_project(native_qwen4_shared_post *s,void *command,void *rot,
        const native_qwen4_shared_projection_view *p,void **x,void **rx,
        void **base,void **out,unsigned width,int finish) {
    if(!s || !command || !rot || !p || !x || !rx || !base ||
       width<2 || width>8 || (finish && !out) || p->row_scale ||
       p->lora_rank!=(out?16u:0u))return 0;
    const uint32_t n=p->n,m=p->m;
    if(!((n==2048 && (m==4096 || m==8192)) || (n==4096 && m==2048)))return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=s->a.device;
    id<MTLComputePipelineState> rotate=q4_rotation_pipeline(rot,n);
    if(cb.device!=dev || rotate.device!=dev || !s->parallelDX)return 0;
    // Validate the complete binding set once, before encoding either phase.
    if(!finish){
        void *ptr[36]={p->s_in,p->lora_a,p->lora_b,(__bridge void *)s->parallelDX};
        size_t len[36]={n,32*n,32*m,8*256};
        unsigned count=out?4:1;
        for(unsigned i=0;i<width;i++){
            ptr[count]=x[i];len[count++]=2*n;
            ptr[count]=rx[i];len[count++]=2*n;
            ptr[count]=base[i];len[count++]=4*m;
            if(out){ptr[count]=out[i];len[count++]=2*m;}
        }
        uint64_t gpu[36]={0},host[36]={0};
        for(unsigned i=0;i<count;i++){
            id<MTLBuffer> buffer=(__bridge id<MTLBuffer>)ptr[i];
            if(!buffer || buffer.device!=dev || buffer.length<len[i] ||
               buffer.hazardTrackingMode!=MTLHazardTrackingModeTracked)return 0;
            if(@available(macOS 13.0,*)){gpu[i]=buffer.gpuAddress;}else return 0;
            if(!gpu[i])return 0;
            if(buffer.storageMode==MTLStorageModeShared){
                host[i]=(uintptr_t)buffer.contents;
                if(!host[i])return 0;
            }else if(buffer.storageMode!=MTLStorageModePrivate)return 0;
            for(unsigned j=0;j<i;j++)
                if(overlap(gpu[i],gpu[j],len[i],len[j]) ||
                   overlap(host[i],host[j],len[i],len[j]))return 0;
        }
    }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if(!e)return 0;
#define BIND(obj,idx) [e setBuffer:(__bridge id<MTLBuffer>)(obj) offset:0 atIndex:idx]
    if(!finish){
        ++pre_groups; pre_rows+=width;
        const uint32_t group=0x100;
        [e setComputePipelineState:rotate];
        BIND(p->s_in,1);
        [e setBytes:&group length:4 atIndex:3];
        for(unsigned i=0;i<width;i++){
            BIND(x[i],0); BIND(rx[i],2);
            [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        if(out){
            [e setComputePipelineState:s->a];
            BIND(p->lora_a,1);
            [e setBytes:&n length:4 atIndex:3];
            for(unsigned i=0;i<width;i++){
                BIND(x[i],0);
                [e setBuffer:s->parallelDX offset:256*i atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
            }
        }
    }else{
        ++post_groups; post_rows+=width;
        const uint32_t scaled=0;
        [e setComputePipelineState:s->b];
        BIND(p->lora_b,1); BIND(p->lora_b,3);
        [e setBytes:&scaled length:4 atIndex:5];
        for(unsigned i=0;i<width;i++){
            [e setBuffer:s->parallelDX offset:256*i atIndex:0];
            BIND(base[i],2); BIND(out[i],4);
            [e dispatchThreadgroups:MTLSizeMake(m/8,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
    }
#undef BIND
    [e endEncoding];
    return 1;
}
