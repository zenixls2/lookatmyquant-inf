#import "native_qwen4_lm5.h"
#include <stdlib.h>
#include <string.h>

@implementation NativeQwen4LM5 {
    id<MTLComputePipelineState> _pipeline;
    NSUInteger _rows, _threads;
}

- (instancetype)initWithLibrary:(id<MTLLibrary>)library error:(NSError **)error {
    return [self initWithLibrary:library sharedUp:NO error:error];
}

- (instancetype)initWithSharedUpLibrary:(id<MTLLibrary>)library error:(NSError **)error {
    return [self initWithLibrary:library sharedUp:YES error:error];
}

- (instancetype)initWithLibrary:(id<MTLLibrary>)library sharedUp:(BOOL)shared error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    const char *enabled = getenv("NATIVE_QWEN4_LM5_T1");
    if (!enabled || strcmp(enabled, "1") != 0) {
        if (error) {
            *error = [NSError errorWithDomain:@"NativeQwen4LM5" code:2
                                     userInfo:@{NSLocalizedDescriptionKey:@"NATIVE_QWEN4_LM5_T1 is disabled"}];
        }
        return nil;
    }
    _rows=shared ? 512 : 8192;
    _threads=shared ? 256 : 32;
    NSString *name=shared ? @"qwen4_shared_lm5_t1" : @"qwen4_lm5_t1";
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (function) {
        _pipeline = [library.device newComputePipelineStateWithFunction:function error:error];
        if (!_pipeline) return nil;
        if (_pipeline.device==library.device && _pipeline.threadExecutionWidth == 32 &&
            _pipeline.maxTotalThreadsPerThreadgroup >= _threads) return self;
    }
    if (error) {
        NSString *reason = function ? @"Unsupported LM5 device or threadgroup size"
                                    : [@"Missing function: " stringByAppendingString:name];
        *error = [NSError errorWithDomain:@"NativeQwen4LM5" code:1
                                 userInfo:@{NSLocalizedDescriptionKey:reason}];
    }
    return nil;
}

- (BOOL)encode:(id<MTLCommandBuffer>)command
       buffers:(id<MTLBuffer> const *)buffers
       offsets:(const NSUInteger *)offsets
         count:(NSUInteger)count {
    const NSUInteger bytes[QLM5_COUNT] = {
        2048 * 2, _rows * 320 * 4, 32 * 4, _rows * 2, _rows * 4
    };
    if (!command || command.device != _pipeline.device ||
        command.status > MTLCommandBufferStatusEnqueued ||
        !buffers || !offsets || count != QLM5_COUNT) return NO;
    for (NSUInteger i = 0; i < count; ++i) {
        id<MTLBuffer> b = buffers[i];
        if (!b || b.device != _pipeline.device || offsets[i] % 4 ||
            offsets[i] > b.length || bytes[i] > b.length - offsets[i]) return NO;
    }
    for (NSUInteger i = 0; i < QLM5_Y; ++i) {
        if (buffers[i] == buffers[QLM5_Y] &&
            offsets[i] < offsets[QLM5_Y] + bytes[QLM5_Y] &&
            offsets[QLM5_Y] < offsets[i] + bytes[i]) return NO;
    }
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (!encoder) return NO;
    [encoder setComputePipelineState:_pipeline];
    for (NSUInteger i = 0; i < count; ++i)
        [encoder setBuffer:buffers[i] offset:offsets[i] atIndex:i];
    [encoder dispatchThreadgroups:MTLSizeMake(_rows / 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(_threads, 1, 1)];
    [encoder endEncoding];
    return YES;
}
@end
