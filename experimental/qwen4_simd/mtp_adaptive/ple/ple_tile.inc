// The serial prepare kernel still rounds each signed Walsh transform to half.
// Reuse the caller's attention scratch before its first projection.
int ple_prepare_row(native_qwen4_ple_project *s,void *command,void *emb,void *rot) {
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    void *args[]={(__bridge void *)s->packed,emb,rot};
    size_t bytes[]={PackedBytes,4096,ScratchBytes};
    if (cb.device!=s->prepare.device || !lamq_validate_buffers(cb.device,args,bytes,3)) return 0;
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:s->prepare];
    [e setBuffer:s->packed offset:0 atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)rot offset:0 atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)emb offset:0 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(Threads,1,1)];
    [e endEncoding];
    return 1;
}

int ple_tile_rows(native_qwen4_ple_project *s,void *command,unsigned n,
                  void **rot,void **key,void **val) {
    if (n<2 || n>4) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    void *args[14]={(__bridge void *)s->packed,(__bridge void *)s->luts};
    size_t bytes[14]={PackedBytes,LutBytes};
    for (unsigned i=0;i<n;i++) {
        unsigned j=2+i*3;
        args[j]=rot[i]; args[j+1]=key[i]; args[j+2]=val[i];
        bytes[j]=8192; bytes[j+1]=16384; bytes[j+2]=4096;
    }
    if (cb.device!=s->tile[n-2].device || !lamq_validate_buffers(cb.device,args,bytes,2+3*n)) return 0;
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:s->tile[n-2]];
    for (unsigned i=0;i<2+3*n;i++) [e setBuffer:(__bridge id<MTLBuffer>)args[i] offset:0 atIndex:i];
    [e setBytes:&s->evolved length:sizeof(s->evolved) atIndex:14];
    [e dispatchThreadgroups:MTLSizeMake(640,1,1) threadsPerThreadgroup:MTLSizeMake(Threads,1,1)];
    [e endEncoding];
    return 1;
}
