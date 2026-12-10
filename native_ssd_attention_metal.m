#import "native_stage_counters.h"
#import "native_ssd_attention_metal.h"
#import "native_kv_metal.h"

int native_ssd_attention_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_ssd_attention_config config,
    id<MTLBuffer> const buffers[8]) {
    size_t bytes[8];
    if (!encoder || !pipeline || !buffers ||
        !native_ssd_attention_sizes(&config,bytes) ||
        pipeline.threadExecutionWidth!=32 || pipeline.maxTotalThreadsPerThreadgroup<32) return 0;
    for (unsigned i=0; i<8; ++i) {
        if (!buffers[i] || buffers[i].length<bytes[i] || buffers[i].device!=pipeline.device) return 0;
        for (unsigned j=0; j<i; ++j) if (buffers[i]==buffers[j]) return 0;
    }
    [encoder setComputePipelineState:pipeline];
    for (unsigned i=0; i<8; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:&config length:sizeof(config) atIndex:8];
    [encoder dispatchThreadgroups:MTLSizeMake(config.heads,config.tokens,1)
           threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    native_buffer_barrier(encoder,buffers,8);
    return 1;
}

int native_ssd_attention_tail_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_ssd_attention_tail_config config,
    id<MTLBuffer> const buffers[10]) {
    size_t bytes[10];
    if (!encoder || !pipeline || !buffers ||
        !native_ssd_attention_tail_sizes(&config,bytes) ||
        pipeline.threadExecutionWidth!=32 || pipeline.maxTotalThreadsPerThreadgroup<32) return 0;
    for (unsigned i=0; i<10; ++i) {
        if (!buffers[i] || buffers[i].length<bytes[i] || buffers[i].device!=pipeline.device) return 0;
        for (unsigned j=0; j<i; ++j) if (buffers[i]==buffers[j]) return 0;
    }
    [encoder setComputePipelineState:pipeline];
    for (unsigned i=0; i<8; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:&config length:sizeof(config) atIndex:8];
    [encoder setBuffer:buffers[8] offset:0 atIndex:9];
    [encoder setBuffer:buffers[9] offset:0 atIndex:10];
    [encoder dispatchThreadgroups:MTLSizeMake(config.history.heads,config.history.tokens,1)
           threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    native_buffer_barrier(encoder,buffers,10);
    return 1;
}

int native_ssd_attention_ring_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_ssd_attention_ring_config config,
    id<MTLBuffer> const buffers[12]) {
    size_t bytes[12];
    if (!encoder || !pipeline || !buffers ||
        !native_ssd_attention_ring_sizes(&config,bytes) ||
        pipeline.threadExecutionWidth!=32 || pipeline.maxTotalThreadsPerThreadgroup<32) return 0;
    for (unsigned i=0;i<12;++i) {
        if (!buffers[i] || buffers[i].length<bytes[i] || buffers[i].device!=pipeline.device) return 0;
        for (unsigned j=0;j<i;++j) if (buffers[i]==buffers[j]) return 0;
    }
    [encoder setComputePipelineState:pipeline];
    for (unsigned i=0;i<12;++i)
        [encoder setBuffer:buffers[i] offset:0 atIndex:i<8?i:i+1];
    [encoder setBytes:&config length:sizeof(config) atIndex:8];
    [encoder dispatchThreadgroups:MTLSizeMake(config.tail.history.heads,config.tail.history.tokens,1)
           threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    native_buffer_barrier(encoder,buffers,12);
    return 1;
}

int native_ssd_attention_ring_ordered_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> compact, id<MTLComputePipelineState> partial,
    id<MTLComputePipelineState> reduce, int grouped, native_ssd_attention_ring_config config,
    id<MTLBuffer> const buffers[12], id<MTLBuffer> scratch) {
    size_t bytes[12];
    if (!encoder || !buffers || !native_ssd_attention_ring_sizes(&config,bytes)) return 0;
    native_ssd_attention_config c=config.tail.history;
    // Ordered SSD is global-only; the dense chronological origin is zero.
    if (c.window) return 0;
    native_kv_config dense={c.tokens,c.heads,c.kv_heads,c.dim,c.position0+c.tokens,
        0,c.position0,c.position0,0,c.rel_extent,c.rel_dim,c.scale,config.tail.align_rows};
    uint32_t splits=native_kv_ordered_splits(dense);
    int compact_rows=!splits || (dense.align_rows && native_kv_ordered_has_compact_rows(dense));
    size_t scratch_bytes=native_kv_ordered_bytes(dense);
    if ((compact_rows && (!compact || compact.threadExecutionWidth!=32 || compact.maxTotalThreadsPerThreadgroup<128)) ||
        (splits && (!partial || !reduce || !scratch || !scratch_bytes || scratch.length<scratch_bytes ||
            partial.threadExecutionWidth!=32 || partial.maxTotalThreadsPerThreadgroup<64 ||
            reduce.threadExecutionWidth!=32 || reduce.maxTotalThreadsPerThreadgroup<32 ||
            scratch.device!=partial.device || reduce.device!=partial.device))) return 0;
    id<MTLDevice> device=splits?partial.device:compact.device;
    if (compact_rows && compact.device!=device) return 0;
    id<MTLBuffer> dependencies[13];
    for (unsigned i=0;i<12;++i) {
        if (!buffers[i] || buffers[i].length<bytes[i] || buffers[i].device!=device || buffers[i]==scratch) return 0;
        for (unsigned j=0;j<i;++j) if (buffers[i]==buffers[j]) return 0;
        dependencies[i]=buffers[i];
    }
    dependencies[12]=splits?scratch:nil;
    for (unsigned i=0;i<12;++i)
        [encoder setBuffer:buffers[i] offset:0 atIndex:i<8?i:i+1];
    [encoder setBytes:&config length:sizeof(config) atIndex:8];
    if (compact_rows) {
        [encoder setComputePipelineState:compact];
        [encoder dispatchThreadgroups:MTLSizeMake(c.heads,c.tokens,1)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        if (splits) native_buffer_barrier(encoder,dependencies,13);
    }
    if (splits) {
        [encoder setComputePipelineState:partial];
        [encoder setBuffer:scratch offset:0 atIndex:13];
        [encoder setBytes:&splits length:sizeof(splits) atIndex:14];
        uint32_t repeats=c.heads/c.kv_heads;
        uint32_t groups=grouped?c.kv_heads*((repeats+1)/2):c.heads;
        [encoder dispatchThreadgroups:MTLSizeMake(groups,c.tokens,splits/2)
            threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        native_buffer_barrier(encoder,dependencies,13);
        [encoder setComputePipelineState:reduce];
        [encoder setBuffer:buffers[4] offset:0 atIndex:5];
        [encoder setBuffer:buffers[7] offset:0 atIndex:8];
        [encoder setBytes:&dense length:sizeof(dense) atIndex:9];
        [encoder setBuffer:scratch offset:0 atIndex:10];
        [encoder setBytes:&splits length:sizeof(splits) atIndex:11];
        [encoder dispatchThreadgroups:MTLSizeMake(c.heads,c.tokens,1)
            threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    native_buffer_barrier(encoder,dependencies,13);
    return 1;
}
