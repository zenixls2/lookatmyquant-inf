#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_head.h"
#include <assert.h>
#include <errno.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,strong) NSMutableData *data;
@property NSUInteger maxBufferLength,maxTotalThreadsPerThreadgroup,length,allocated;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLCommandBufferStatus status;
@property uint64_t gpuAddress;
@property unsigned bindings,starts,ends;
@property NSUInteger threadExecutionWidth;
@property unsigned dispatches;
@property BOOL m5;
@end
@implementation Mock
- (BOOL)supportsFamily:(MTLGPUFamily)family { assert(family==1010); return _m5; }
- (void *)contents { return _data.mutableBytes; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)options {
    assert(options==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    _allocated+=n;
    Mock *b=[Mock new];
    b.device=self;
    b.length=n;
    b.data=[NSMutableData dataWithLength:n];
    b.hazardTrackingMode=MTLHazardTrackingModeTracked;
    return b;
}
- (id)newLibraryWithSource:(NSString *)src options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(src.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqual:@"qwen4_head"] || [name isEqual:@"qwen4_head_prepare"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; _bindings=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(Mock *)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    const size_t sizes[]={190833318,67528,45056,4096,993280};
    assert(i==_bindings++ && i<5 && !off && b.length==sizes[i]);
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(i==_bindings++ && i==5 && n==4 && *(const uint32_t *)p==(_m5 ? 8 : 16));
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bindings==5+_dispatches && t.width==256);
    assert(g.width==(_dispatches ? (_m5 ? 7759 : 15518) : 16));
    ++_dispatches;
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(int argc,char **argv) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        d.maxBufferLength=190833318;
        d.maxTotalThreadsPerThreadgroup=256;
        d.threadExecutionWidth=32;
        d.m5=argc>3;
        void *dev=(__bridge void *)d;
        const size_t budget=NATIVE_QWEN4_HEAD_BYTES;
        char err[128]={0};
        assert(!native_qwen4_head_create(dev,argv[1],budget-1,"mock",NULL,0));
        assert(errno==EFBIG && !d.allocated);
        assert(!native_qwen4_head_create(dev,argv[1],budget,"mock",err,sizeof(err)));
        assert(errno==EINVAL && err[0] && !d.allocated);
        if (argc<3) return 0;
        native_qwen4_head *s=native_qwen4_head_create(dev,argv[2],budget,"mock",err,sizeof(err));
        assert(s && d.allocated==budget);
        Mock *x=[Mock new], *y=[Mock new];
        x.device=y.device=d;
        x.storageMode=y.storageMode=MTLStorageModePrivate;
        x.hazardTrackingMode=y.hazardTrackingMode=MTLHazardTrackingModeTracked;
        x.length=4096;
        y.length=993279;
        void *in=(__bridge void *)x,*out=(__bridge void *)y;
        int (*head)(void *,void *,void *,void *)=native_qwen4_head_encode;
        assert(!head(s,dev,in,out));
        y.length++;
        assert(!head(s,dev,out,out));
        x.gpuAddress=4096;
        y.gpuAddress=8191;
        assert(!head(s,dev,in,out));
        y.gpuAddress++;
        x.hazardTrackingMode=MTLHazardTrackingModeUntracked;
        assert(!head(s,dev,in,out));
        x.hazardTrackingMode=MTLHazardTrackingModeTracked;
        assert(!d.starts && head(s,dev,in,out));
        assert(d.starts==1 && d.ends==1 && d.dispatches==2 && d.allocated==budget);
        native_qwen4_head_destroy(s);
    }
}
