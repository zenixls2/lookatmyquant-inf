#ifndef NATIVE_QWEN4_LM5_H
#define NATIVE_QWEN4_LM5_H

#import <Metal/Metal.h>

enum {
    QLM5_X, QLM5_CODES, QLM5_LEVELS, QLM5_SCALES, QLM5_Y, QLM5_COUNT
};

/* Opt-in single rotated FP16 row -> FP32 projection, before output rotation.
 * Build once per device from the offline qwen4_lm5_t1.metal library and reuse
 * across layers and command buffers. Configure NATIVE_QWEN4_LM5_T1="1"
 * via native_kernel_configure before construction (disabled by default). */
@interface NativeQwen4LM5 : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (instancetype)initWithLibrary:(id<MTLLibrary>)library error:(NSError **)error;
/* Separate opt-in qwen4_shared_lm5_t1.metal specialization: 512 rows,
 * eight K splits reduced in FP32. Same bindings with 512 instead of 8192. */
- (instancetype)initWithSharedUpLibrary:(id<MTLLibrary>)library error:(NSError **)error;

/* Exactly five buffers and byte offsets in shader order (4-byte aligned):
 * half[2048], uint[8192][320], float[32], half[8192], float[8192].
 * Keep inputs immutable through completion; distinct buffers must not alias
 * underlying storage. Caller supplies an open command buffer without an
 * active encoder and owns submission, synchronization and resource lifetime.
 * Returns NO before dispatch on invalid bindings. */
- (BOOL)encode:(id<MTLCommandBuffer>)command
       buffers:(id<MTLBuffer> const *)buffers
       offsets:(const NSUInteger *)offsets
         count:(NSUInteger)count;
@end

#endif
