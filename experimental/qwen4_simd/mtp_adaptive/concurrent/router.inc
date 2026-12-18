// Score rows independently. A single buffer barrier makes every logit
// available before the original softmax dispatches. Probability scratch
// is private to the group and is never consumed by the next layer.
static _Thread_local unsigned route_groups,route_rows;
void q4_route_counts(unsigned pos){
    fprintf(stderr,"q4_route %u %u %u\n",pos,route_groups,route_rows);
    route_groups=route_rows=0;
}
int q4_route_batch(native_qwen4_router *s,void *command,unsigned width,
                    void *gate,void **x,void **ids,void **weights) {
    if(!s || !command || width<2 || width>8 || !s->routeRows)return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if(cb.device!=s->dot.device || cb.status!=MTLCommandBufferStatusNotEnqueued)return 0;
    void *args[26]={gate,(__bridge void *)s->routeRows};
    size_t bytes[26]={256*2048*2,8*2048};
    for(unsigned i=0;i<width;i++){
        unsigned j=2+i*3;
        args[j]=x[i];args[j+1]=ids[i];args[j+2]=weights[i];
        bytes[j]=4096;bytes[j+1]=bytes[j+2]=32;
    }
    if(!lamq_validate_buffers(cb.device,args,bytes,2+3*width))return 0;
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if(!enc)return 0;
    [enc setComputePipelineState:s->dot];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
    for(unsigned i=0;i<width;i++){
        [enc setBuffer:(__bridge id<MTLBuffer>)x[i] offset:0 atIndex:0];
        [enc setBuffer:s->routeRows offset:2048*i atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:s->softmax];
    const uint32_t normalize=1;
    [enc setBytes:&normalize length:4 atIndex:6];
    for(unsigned i=0;i<width;i++){
        [enc setBuffer:s->routeRows offset:2048*i atIndex:2];
        [enc setBuffer:s->routeRows offset:2048*i+1024 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)ids[i] offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)weights[i] offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    }
    [enc endEncoding];
    route_groups++;route_rows+=width;
    return 1;
}
