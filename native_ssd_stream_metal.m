#import "native_stage_counters.h"
#import "native_ssd_stream_metal.h"

int native_ssd_stream_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline,native_ssd_attention_ring_config config,
    uint32_t phase,id<MTLBuffer> const buffers[14]) {
    size_t bytes[14];
    if (!encoder || !pipeline || !buffers || phase>NATIVE_SSD_STREAM_FINISH ||
        !native_ssd_stream_sizes(&config,bytes) || pipeline.threadExecutionWidth!=32 ||
        pipeline.maxTotalThreadsPerThreadgroup<32) return 0;
    for (unsigned i=0;i<14;++i) {
        if (!buffers[i] || buffers[i].length<bytes[i] ||
            buffers[i].device!=pipeline.device) return 0;
        for (unsigned j=0;j<i;++j) if (buffers[i]==buffers[j]) return 0;
    }
    [encoder setComputePipelineState:pipeline];
    for (unsigned i=0;i<14;++i)
        [encoder setBuffer:buffers[i] offset:0 atIndex:i<8?i:i+1];
    [encoder setBytes:&config length:sizeof(config) atIndex:8];
    [encoder setBytes:&phase length:sizeof(phase) atIndex:15];
    [encoder dispatchThreadgroups:MTLSizeMake(config.tail.history.heads,
        config.tail.history.tokens,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    native_buffer_barrier(encoder,buffers,14);
    return 1;
}
