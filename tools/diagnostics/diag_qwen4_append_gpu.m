#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 5) return 2;
        NSError *error = nil;
        NSData *src = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]];
        NSData *input = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]];
        const NSUInteger sizes[] = {
            16*512*2, 2*256*2, 2*256*2, 256*2, 256*2,
            64*64*2, 64*64*2, 64*512*2, 64*512*2, 16*256*2
        };
        NSUInteger total = 0;
        for (NSUInteger i=0; i<10; ++i) total += sizes[i];
        if (!src || !input || input.length != total) return 3;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_1;
        NSString *source = [[NSString alloc] initWithData:src encoding:NSUTF8StringEncoding];
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"q4_append"];
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 32) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String ?: "pipeline failure");
            return 4;
        }
        id<MTLBuffer> buffers[11];
        const uint8_t *bytes = input.bytes;
        NSUInteger offset = 0;
        for (NSUInteger i=0; i<10; ++i) {
            buffers[i] = [device newBufferWithBytes:bytes+offset length:sizes[i]
                                            options:MTLResourceStorageModeShared];
            offset += sizes[i];
            if (!buffers[i]) return 5;
        }
        buffers[10] = [device newBufferWithLength:64*512*2 options:MTLResourceStorageModeShared];
        if (!buffers[10]) return 5;
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        for (NSUInteger i=0; i<10; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
        unsigned position = (unsigned)strtoul(argv[3], NULL, 10);
        [encoder setBytes:&position length:sizeof(position) atIndex:10];
        [encoder dispatchThreadgroups:MTLSizeMake(18,1,1)
                threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "%s\n", command.error.localizedDescription.UTF8String ?: "GPU failure");
            return 6;
        }
        NSMutableData *output = [NSMutableData dataWithCapacity:16*256*2+2*512*2];
        [output appendBytes:buffers[9].contents length:16*256*2];
        [output appendBytes:(const uint8_t *)buffers[7].contents+63*512*2 length:512*2];
        [output appendBytes:(const uint8_t *)buffers[8].contents+63*512*2 length:512*2];
        if (![output writeToFile:[NSString stringWithUTF8String:argv[4]] atomically:NO]) return 7;
        return 0;
    }
}
