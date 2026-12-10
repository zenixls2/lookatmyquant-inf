#import "native_acceptance.h"

_Static_assert(sizeof(native_acceptance_config) == 28, "config ABI");
_Static_assert(sizeof(native_acceptance_plan) == 24, "plan ABI");

int native_acceptance_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, native_acceptance_config config,
    id<MTLBuffer> window, id<MTLBuffer> picks, id<MTLBuffer> eos,
    id<MTLBuffer> output) {
    if (!encoder || !pipeline || !native_acceptance_config_valid(config)) return 0;
    id<MTLBuffer> buffers[] = {window, picks, eos, output};
    NSUInteger bytes[] = {(NSUInteger)config.rows * 4, (NSUInteger)config.rows * 4,
        (NSUInteger)(config.eos_count ? config.eos_count : 1) * 4,
        sizeof(native_acceptance_plan)};
    for (unsigned i=0; i<4; ++i) {
        if (!buffers[i] || buffers[i].length < bytes[i]) return 0;
        for (unsigned j=0; j<i; ++j) if (buffers[i] == buffers[j]) return 0;
    }
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder setComputePipelineState:pipeline];
    for (unsigned i=0; i<4; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:&config length:sizeof(config) atIndex:4];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 1;
}
