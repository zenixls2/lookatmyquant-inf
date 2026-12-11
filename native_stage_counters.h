#ifndef NATIVE_STAGE_COUNTERS_H
#define NATIVE_STAGE_COUNTERS_H
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <stdlib.h>
#include <string.h>
#include "native_build_features.h"

/* Diagnostic state attached only to the benchmark's command buffer. The
 * selector provides one process-wide key across the model/target dylibs. */
static inline const void *native_stage_key(void) {
    return (const void *)sel_registerName("nativeStandaloneStageCounterState");
}

static inline NSDictionary *native_stage_state(id<MTLCommandBuffer> command) {
#if NATIVE_DISABLE_DEBUG
    (void)command;
    return nil;
#else
    return objc_getAssociatedObject(command,native_stage_key());
#endif
}

static inline const void *native_stage_region_key(void) {
    return (const void *)sel_registerName("nativeStandaloneStageRegion");
}

static inline void native_stage_region(id<MTLCommandBuffer> command, NSString *region) {
    if ([native_stage_state(command)[@"regions"] boolValue])
        objc_setAssociatedObject(command,native_stage_region_key(),region,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

/* Scope is owned by the model encode call. All participating stages use the
 * same serial encoder, but diagnostic sample boundaries retain their original
 * encoders. The associated object is cleared before ending the scope. */
static inline const void *native_shared_encoder_key(void) {
    return (const void *)sel_registerName("nativeStandaloneSharedComputeEncoder");
}

static inline BOOL native_metal_flag(const char *name) {
    const char *value=getenv(name);
    return value && !strcmp(value,"1");
}

static inline id<MTLComputeCommandEncoder> native_shared_encoder(id<MTLCommandBuffer> command) {
    return objc_getAssociatedObject(command,native_shared_encoder_key());
}

static inline const void *native_resource_barrier_key(void) {
    return (const void *)sel_registerName("nativeStandaloneResourceBarriers");
}

static inline void native_enable_resource_barriers(id<MTLComputeCommandEncoder> encoder) {
    if (encoder)
        objc_setAssociatedObject(encoder,native_resource_barrier_key(),
            native_metal_flag("NATIVE_METAL_RESOURCE_BARRIERS")?@YES:nil,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

/* Buffer identity, rather than byte range, is the conservative dependency
 * unit. Include reads as well as writes: later stages may overwrite reused
 * input scratch or append to history which an earlier dispatch read. */
static inline void native_buffer_barrier(id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> const *buffers, NSUInteger count) {
    if (count>64 || !objc_getAssociatedObject(encoder,native_resource_barrier_key())) {
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }
    id<MTLResource> resources[64];
    NSUInteger used=0;
    for (NSUInteger i=0;i<count;++i) {
        if (!buffers[i]) continue;
        NSUInteger j=0;
        while (j<used && resources[j]!=buffers[i]) ++j;
        if (j==used) resources[used++]=buffers[i];
    }
    if (used) [encoder memoryBarrierWithResources:resources count:used];
}

static inline BOOL native_shared_begin(id<MTLCommandBuffer> command) {
    if (!native_metal_flag("NATIVE_METAL_CONSOLIDATE_SUBSYSTEMS") || native_stage_state(command))
        return NO;
    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
    if (!encoder) return NO;
    native_enable_resource_barriers(encoder);
    objc_setAssociatedObject(command,native_shared_encoder_key(),encoder,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return YES;
}

static inline void native_shared_finish(id<MTLCommandBuffer> command) {
    id<MTLComputeCommandEncoder> encoder=native_shared_encoder(command);
    objc_setAssociatedObject(command,native_shared_encoder_key(),nil,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    [encoder endEncoding];
}

/* Every logical stage boundary needs an execution dependency when it is no
 * longer a real encoder boundary. In particular, MoE scratch is reused across
 * visits and cache append must not race prior reads. */
static inline void native_stage_end(id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> encoder) {
    if (!encoder) return;
    if (encoder==native_shared_encoder(command))
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    else [encoder endEncoding];
}

/* Stages whose dispatch helpers already issue a trailing dependency barrier
 * do not need a second barrier at a logical encoder boundary. */
static inline void native_stage_end_ordered(id<MTLCommandBuffer> command,
    id<MTLComputeCommandEncoder> encoder) {
    if (encoder && encoder!=native_shared_encoder(command)) [encoder endEncoding];
}

static inline id<MTLComputeCommandEncoder> native_stage_encoder(
    id<MTLCommandBuffer> command, NSString *stage) {
#if NATIVE_DISABLE_DEBUG
    (void)stage;
    id<MTLComputeCommandEncoder> encoder=native_shared_encoder(command);
    if (!encoder) {
        encoder=[command computeCommandEncoder];
        native_enable_resource_barriers(encoder);
    }
    return encoder;
#else
    NSDictionary *state=native_stage_state(command);
    if (!state) {
        id<MTLComputeCommandEncoder> encoder=native_shared_encoder(command);
        if (!encoder) {
            encoder=[command computeCommandEncoder];
            native_enable_resource_barriers(encoder);
        }
        return encoder;
    }
    id<MTLCounterSampleBuffer> buffer=state[@"buffer"];
    NSMutableArray *stages=state[@"stages"];
    NSString *region=objc_getAssociatedObject(command,native_stage_region_key());
    if ([region isEqualToString:@"skip"]) return [command computeCommandEncoder];
    if (region) stage=[NSString stringWithFormat:@"%@/%@",region,stage];
    NSUInteger first=2*stages.count;
    if (first+1>=buffer.sampleCount) return nil;
    MTLComputePassDescriptor *pass=[MTLComputePassDescriptor computePassDescriptor];
    MTLComputePassSampleBufferAttachmentDescriptor *attachment=pass.sampleBufferAttachments[0];
    attachment.sampleBuffer=buffer;
    attachment.startOfEncoderSampleIndex=first;
    attachment.endOfEncoderSampleIndex=first+1;
    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoderWithDescriptor:pass];
    if (encoder) [stages addObject:stage];
    return encoder;
#endif
}

/* Split only the diagnostic path, while retaining the normal encoder and
 * its existing barriers when profiling is disabled. */
static inline BOOL native_stage_next(id<MTLCommandBuffer> command,
    id<MTLComputeCommandEncoder> __strong *encoder, NSString *stage) {
    if (!native_stage_state(command)) return YES;
    [*encoder endEncoding];
    *encoder=nil;
    *encoder=native_stage_encoder(command,stage);
    return *encoder!=nil;
}
#endif
