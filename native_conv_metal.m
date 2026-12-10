#import "native_stage_counters.h"
#import "native_conv_metal.h"
#include <stdlib.h>
#include <string.h>

int native_conv_encode_with_simd(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> convolution, id<MTLComputePipelineState> dynamic,
    id<MTLComputePipelineState> append, native_conv_config config, int commit, int simd,
    id<MTLBuffer> const buffers[NC_BUFFER_COUNT]) {
    const char *setting = getenv("NATIVE_METAL_CONV_FUSED_APPEND");
    uint32_t fused_append = commit == 1 && setting && !strcmp(setting,"1");
    size_t bytes[NC_BUFFER_COUNT];
    if (!encoder || !convolution || !buffers ||
        !native_conv_sizes(&config,commit,bytes) || simd<0 || simd>3 ||
        convolution.maxTotalThreadsPerThreadgroup < 32 ||
        (config.heads && (!dynamic || dynamic.maxTotalThreadsPerThreadgroup < native_conv_project_threads(simd) ||
            (simd && dynamic.threadExecutionWidth!=32))) ||
        (commit && !fused_append && (!append || append.maxTotalThreadsPerThreadgroup < 32))) return 0;
    for (unsigned i=0; i<NC_BUFFER_COUNT; ++i) {
        if (!bytes[i]) continue;
        if (!buffers[i] || buffers[i].length < bytes[i]) return 0;
        for (unsigned j=0; j<i; ++j)
            if (bytes[j] && buffers[i]==buffers[j]) return 0;
    }
    /* Bind valid placeholders for unused arguments (Metal validation requires
     * every referenced argument to be bound even for the inactive branch). */
    for (unsigned i=0; i<NC_BUFFER_COUNT; ++i)
        [encoder setBuffer:bytes[i] ? buffers[i] : buffers[NC_INPUT] offset:0 atIndex:i];
    [encoder setBytes:&config length:sizeof(config) atIndex:NC_BUFFER_COUNT];
    [encoder setBytes:&fused_append length:sizeof(fused_append) atIndex:NC_BUFFER_COUNT+1];
    MTLSize group = MTLSizeMake(32,1,1);
    if (config.heads) {
        [encoder setComputePipelineState:dynamic];
        if (simd)
            [encoder dispatchThreadgroups:MTLSizeMake(bytes[NC_DYN_TAPS]/4,1,1)
                threadsPerThreadgroup:MTLSizeMake(native_conv_project_threads(simd),1,1)];
        else
            [encoder dispatchThreads:MTLSizeMake(bytes[NC_DYN_TAPS]/4,1,1)
                threadsPerThreadgroup:group];
        id<MTLBuffer> dependencies[]={buffers[NC_DYN_INPUT],buffers[NC_DYN_WEIGHT],buffers[NC_DYN_TAPS]};
        native_buffer_barrier(encoder,dependencies,3);
    }
    [encoder setComputePipelineState:convolution];
    [encoder dispatchThreads:MTLSizeMake(bytes[NC_OUTPUT]/4,1,1)
        threadsPerThreadgroup:group];
    id<MTLBuffer> dependencies[]={buffers[NC_INPUT],buffers[NC_HISTORY],buffers[NC_WEIGHT],
        config.heads?buffers[NC_DYN_TAPS]:nil,config.residual?buffers[NC_RESIDUAL]:nil,buffers[NC_OUTPUT]};
    native_buffer_barrier(encoder,dependencies,6);
    if (commit && !fused_append) {
        [encoder setComputePipelineState:append];
        [encoder dispatchThreads:MTLSizeMake(bytes[NC_INPUT]/4,1,1)
            threadsPerThreadgroup:group];
        id<MTLBuffer> append_dependencies[]={buffers[NC_INPUT],buffers[NC_HISTORY]};
        native_buffer_barrier(encoder,append_dependencies,2);
    }
    return 1;
}

int native_conv_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> convolution, id<MTLComputePipelineState> dynamic,
    id<MTLComputePipelineState> append, native_conv_config config, int commit,
    id<MTLBuffer> const buffers[NC_BUFFER_COUNT]) {
    return native_conv_encode_with_simd(encoder,convolution,dynamic,append,config,commit,0,buffers);
}
