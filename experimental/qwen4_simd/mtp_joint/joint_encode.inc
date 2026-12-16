// Each row keeps its own rotations, 33 special logits and packed output.
// Buffers are distinct allocations owned by the caller and tracked to fence.
int q4_joint_head(native_qwen4_head *s,void *command,void *const inputs[3],
                  void *const rotations[3],void *const outputs[3],unsigned rows) {
    if (!s || !command || !inputs || !rotations || !outputs || s->lanes!=16 || !s->four_rows ||
        (rows!=1 && rows!=2 && rows!=4)) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    if (cb.status!=MTLCommandBufferStatusNotEnqueued || cb.device!=s->pipeline.device) return 0;
    id<MTLBuffer> args[11]={s->packed,s->luts};
    const size_t sizes[11]={PackedBytes,LutBytes,ScratchBytes,ScratchBytes,ScratchBytes,
                            4*248320,4*248320,4*248320,4096,4096,4096};
    for (unsigned i=0;i<3;i++) {
        args[i+2]=(__bridge id<MTLBuffer>)rotations[i];
        args[i+5]=(__bridge id<MTLBuffer>)outputs[i];
        args[i+8]=(__bridge id<MTLBuffer>)inputs[i];
    }
    uint64_t gpu[11]={0},host[11]={0};
    for (unsigned i=0;i<11;i++) {
        id<MTLBuffer> buf=args[i];
        if (buf.device!=cb.device || buf.length<sizes[i] ||
            buf.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        if (@available(macOS 13.0,*)) gpu[i]=buf.gpuAddress;
        if (buf.storageMode==MTLStorageModeShared) {
            host[i]=(uintptr_t)buf.contents;
            if (!host[i]) return 0;
        } else if (buf.storageMode!=MTLStorageModePrivate) return 0;
        for (unsigned j=0;j<i;j++)
            if (buf==args[j] || overlap(gpu[i],gpu[j],sizes[i],sizes[j]) ||
                overlap(host[i],host[j],sizes[i],sizes[j])) return 0;
    }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:s->prepare];
    [e setBuffer:s->packed offset:0 atIndex:0];
    for (unsigned i=0;i<3;i++) {
        [e setBuffer:args[2+i] offset:0 atIndex:2];
        [e setBuffer:args[8+i] offset:0 atIndex:3];
        [e setBuffer:args[5+i] offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(Threads,1,1)];
    }
    [e setComputePipelineState:s->joint[rows==4?2:rows-1]];
    for (unsigned i=0;i<8;i++) [e setBuffer:args[i] offset:0 atIndex:i];
    NSUInteger tiles=16384u+(248320u-16417u+rows-1)/rows;
    [e dispatchThreadgroups:MTLSizeMake((tiles+15)/16,1,1) threadsPerThreadgroup:MTLSizeMake(Threads,1,1)];
    [e endEncoding];
    return 1;
}
