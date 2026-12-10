#import "native_conv_metal.h"
#include <stdlib.h>
#include <string.h>

/* Offline encoder probe: these objects implement only the selectors used by
 * native_conv_encode, and never create a Metal device. */
@interface ConvMockResource : NSObject
@property(nonatomic) NSUInteger length;
@property(nonatomic) NSUInteger maxTotalThreadsPerThreadgroup;
@property(nonatomic) NSUInteger threadExecutionWidth;
@end
@implementation ConvMockResource
@end

@interface ConvMockEncoder : NSObject
@property(nonatomic) uint32_t fused;
@property(nonatomic) NSUInteger barriers;
@property(nonatomic) NSUInteger groups;
@property(nonatomic) NSUInteger groupCount;
@property(nonatomic) NSUInteger groupWidth;
@property(nonatomic,strong) id current;
@property(nonatomic,strong) NSMutableArray *dispatches;
@end
@implementation ConvMockEncoder
- (void)setBuffer:(id)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index==NC_BUFFER_COUNT+1 && length==sizeof(uint32_t))
        memcpy(&_fused,bytes,length);
}
- (void)setComputePipelineState:(id)pipeline { self.current=pipeline; }
- (void)dispatchThreads:(MTLSize)size threadsPerThreadgroup:(MTLSize)group {
    [self.dispatches addObject:self.current];
}
- (void)dispatchThreadgroups:(MTLSize)size threadsPerThreadgroup:(MTLSize)group {
    self.groups++;
    self.groupCount=size.width;
    self.groupWidth=group.width;
    if (group.height==1 && group.depth==1)
        [self.dispatches addObject:self.current];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope { self.barriers++; }
@end

int check_conv_dispatches(int dynamic, int commit, int fused, int simd) {
    @autoreleasepool {
        native_conv_config c={3,6,3,9,2,dynamic ? 2 : 0,dynamic ? 5 : 0,0,0,0};
        size_t sizes[NC_BUFFER_COUNT];
        if (!native_conv_sizes(&c,commit,sizes)) return 0;
        id<MTLBuffer> buffers[NC_BUFFER_COUNT]={nil};
        for (unsigned i=0;i<NC_BUFFER_COUNT;++i) {
            if (!sizes[i]) continue;
            ConvMockResource *resource=[ConvMockResource new];
            resource.length=sizes[i];
            buffers[i]=(id<MTLBuffer>)resource;
        }
        ConvMockResource *apply=[ConvMockResource new], *project=[ConvMockResource new],
                         *append=[ConvMockResource new];
        apply.maxTotalThreadsPerThreadgroup=project.maxTotalThreadsPerThreadgroup=
            append.maxTotalThreadsPerThreadgroup=32;
        project.threadExecutionWidth=32;
        project.maxTotalThreadsPerThreadgroup=256;
        ConvMockEncoder *encoder=[ConvMockEncoder new];
        encoder.fused=UINT32_MAX;
        encoder.dispatches=[NSMutableArray array];
        if (!native_conv_encode_with_simd((id<MTLComputeCommandEncoder>)encoder,
                (id<MTLComputePipelineState>)apply,(id<MTLComputePipelineState>)project,
                fused ? nil : (id<MTLComputePipelineState>)append,c,commit,simd,buffers)) return 0;
        NSMutableArray *expected=[NSMutableArray array];
        if (dynamic) [expected addObject:project];
        [expected addObject:apply];
        if (commit && !fused) [expected addObject:append];
        return encoder.groups==(NSUInteger)(simd && dynamic) &&
            (!encoder.groups || (encoder.groupCount==sizes[NC_DYN_TAPS]/4 &&
                encoder.groupWidth==native_conv_project_threads(simd))) &&
            encoder.fused==(uint32_t)(commit && fused) &&
            [encoder.dispatches isEqualToArray:expected] && encoder.barriers==expected.count;
    }
}

/* Opt-in test bridge; production encoder never accesses buffer contents. */
int run_native_conv(const char *path, native_conv_config config, int commit,
                    void *const data[NC_BUFFER_COUNT]) {
    @autoreleasepool {
        size_t sizes[NC_BUFFER_COUNT];
        if (!native_conv_sizes(&config,commit,sizes)) return 0;
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        NSError *error=nil;
        NSString *source=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path]
            encoding:NSUTF8StringEncoding error:&error];
        MTLCompileOptions *options=[MTLCompileOptions new];
        if (@available(macOS 15.0,*)) options.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> library=[device newLibraryWithSource:source options:options error:&error];
        if (!library) { NSLog(@"%@",error); return 0; }
        int simd=native_conv_project_mode(getenv("NATIVE_METAL_CONV_PROJECT_SIMD"));
        NSArray *variants=@[@"native_conv_project",@"native_conv_project_simd",
            @"native_conv_project_simd_chunk4",@"native_conv_project_simd_split8"];
        NSString *names[]={@"native_conv_apply",variants[simd],@"native_conv_append"};
        id<MTLComputePipelineState> pipelines[3];
        for (unsigned i=0;i<3;++i) {
            pipelines[i]=[device newComputePipelineStateWithFunction:[library newFunctionWithName:names[i]]
                error:&error];
            if (!pipelines[i]) { NSLog(@"%@",error); return 0; }
        }
        id<MTLBuffer> buffers[NC_BUFFER_COUNT]={nil};
        for (unsigned i=0;i<NC_BUFFER_COUNT;++i) {
            if (!sizes[i]) continue;
            buffers[i]=data[i] && i!=NC_OUTPUT && i!=NC_DYN_TAPS ?
                [device newBufferWithBytes:data[i] length:sizes[i] options:MTLResourceStorageModeShared] :
                [device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared];
            if (!buffers[i]) return 0;
        }
        id<MTLCommandQueue> queue=[device newCommandQueue];
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder=[cmd computeCommandEncoder];
        if (!native_conv_encode_with_simd(encoder,pipelines[0],pipelines[1],pipelines[2],config,commit,simd,buffers))
            return 0;
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) { NSLog(@"%@",cmd.error); return 0; }
        if (config.heads) memcpy(data[NC_DYN_TAPS],buffers[NC_DYN_TAPS].contents,sizes[NC_DYN_TAPS]);
        memcpy(data[NC_OUTPUT],buffers[NC_OUTPUT].contents,sizes[NC_OUTPUT]);
        memcpy(data[NC_HISTORY],buffers[NC_HISTORY].contents,sizes[NC_HISTORY]);
        return 1;
    }
}
