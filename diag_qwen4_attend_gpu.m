#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 5) return 2;
        NSError *error = nil;
        NSString *shaderPath = [NSString stringWithUTF8String:argv[1]];
        NSData *src = [NSData dataWithContentsOfFile:shaderPath];
        NSData *input = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]];
        const NSUInteger sizes[] = {16*256*2, 64*2*256*2, 64*2*256*2, 16*512*2};
        NSUInteger total = sizes[0]+sizes[1]+sizes[2]+sizes[3];
        if (!src || !input || input.length != total) return 3;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_1;
        NSString *source = [[NSString alloc] initWithData:src encoding:NSUTF8StringEncoding];
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"q4_attend"];
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 1024) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String ?: "pipeline failure");
            return 4;
        }
        id<MTLBuffer> buffers[5];
        NSUInteger offset = 0;
        const uint8_t *bytes = input.bytes;
        for (NSUInteger i=0; i<4; ++i) {
            buffers[i] = [device newBufferWithBytes:bytes+offset length:sizes[i]
                                            options:MTLResourceStorageModeShared];
            offset += sizes[i];
            if (!buffers[i]) return 5;
        }
        buffers[4] = [device newBufferWithLength:16*256*2 options:MTLResourceStorageModeShared];
        if (!buffers[4]) return 5;
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        for (NSUInteger i=0; i<5; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
        unsigned position = (unsigned)strtoul(argv[3], NULL, 10);
        [encoder setBytes:&position length:sizeof(position) atIndex:5];
        [encoder dispatchThreadgroups:MTLSizeMake(16,1,1)
                threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "%s\n", command.error.localizedDescription.UTF8String ?: "GPU failure");
            return 6;
        }
        NSData *output = [NSData dataWithBytes:buffers[4].contents length:16*256*2];
        if (![output writeToFile:[NSString stringWithUTF8String:argv[4]] atomically:NO]) return 7;
        return 0;
    }
}
