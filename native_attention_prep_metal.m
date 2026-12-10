#import "native_stage_counters.h"
#import "native_attention_prep_metal.h"
#include <stdlib.h>
#include <string.h>

int native_attention_prep_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_attention_prep_config config,
    id<MTLBuffer> const buffers[NAP_BUFFER_COUNT]) {
    size_t bytes[NAP_BUFFER_COUNT];
    if (!encoder || !pipeline || !buffers || !native_attention_prep_sizes(config,bytes) ||
        pipeline.threadExecutionWidth!=32 || pipeline.maxTotalThreadsPerThreadgroup<32) return 0;
    for (unsigned i=0; i<NAP_BUFFER_COUNT; ++i) {
        if (!buffers[i] || buffers[i].length<bytes[i]) return 0;
        for (unsigned j=0; j<i; ++j) if (buffers[i]==buffers[j]) return 0;
    }
    [encoder setComputePipelineState:pipeline];
    for (unsigned i=0; i<NAP_BUFFER_COUNT; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:&config length:sizeof(config) atIndex:NAP_BUFFER_COUNT];
    const char *setting=getenv("NATIVE_METAL_ATTENTION_PREP_REGISTER_CACHE");
    uint32_t register_cache=setting && strcmp(setting,"1")==0;
    [encoder setBytes:&register_cache length:sizeof(register_cache) atIndex:NAP_BUFFER_COUNT+1];
    [encoder dispatchThreadgroups:MTLSizeMake(config.heads,config.tokens,1)
        threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    native_buffer_barrier(encoder,buffers,NAP_BUFFER_COUNT);
    return 1;
}

int native_attention_gate_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, uint32_t count,
    id<MTLBuffer> attention, id<MTLBuffer> gate, id<MTLBuffer> output) {
    size_t bytes=(size_t)count*4;
    if (!encoder || !pipeline || !count || !attention || !gate || !output ||
        attention==gate || attention==output || gate==output || attention.length<bytes ||
        gate.length<bytes || output.length<bytes || pipeline.maxTotalThreadsPerThreadgroup<32) return 0;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:attention offset:0 atIndex:0];
    [encoder setBuffer:gate offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    [encoder setBytes:&count length:sizeof(count) atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    id<MTLBuffer> buffers[]={attention,gate,output};
    native_buffer_barrier(encoder,buffers,3);
    return 1;
}
