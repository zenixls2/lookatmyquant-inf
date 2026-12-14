#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_ple_project.h"
#include <assert.h>
#include <errno.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,strong) NSMutableData *data;
@property NSUInteger length,allocated;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLCommandBufferStatus status;
@property uint64_t gpuAddress;
@property unsigned bindings,starts,ends,dispatches;
@property BOOL m5;
@end
@implementation Mock
- (NSUInteger)maxBufferLength { return 8413184; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 256; }
- (NSUInteger)threadExecutionWidth { return 32; }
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
    assert([name isEqual:@"qwen4_ple_project"] || [name isEqual:@"qwen4_ple_project_prepare"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(Mock *)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    const size_t sizes[]={8413184,17408,8192,4096,16384,4096};
    assert(i==_bindings++ && i<6 && !off && b.length==sizes[i]);
    if (_m5 && i<2) assert(fwrite(b.contents,1,b.length,stdout)==b.length);
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(i==_bindings++ && i==6 && n==4 && *(const uint32_t *)p==_m5);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bindings==6+_dispatches && t.width==256);
    assert(g.width==(_dispatches ? 640 : 2));
    ++_dispatches;
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(int argc,char **argv) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        d.m5=argc>2;
        void *dev=(__bridge void *)d;
        const size_t budget=NATIVE_QWEN4_PLE_PROJECT_BYTES;
        char err[128]={0};
        assert(!native_qwen4_ple_project_create(dev,argv[1],budget-1,"mock",NULL,0));
        assert(errno==EFBIG && !d.allocated);
        native_qwen4_ple_project *s=native_qwen4_ple_project_create(dev,argv[1],budget,"mock",err,sizeof(err));
        if (argc==2) {
            assert(!s && errno==EINVAL && err[0]);
            return 0;
        }
        assert(s && d.allocated==budget);
        Mock *x=[Mock new], *k=[Mock new], *v=[Mock new];
        x.device=k.device=v.device=d;
        x.storageMode=k.storageMode=v.storageMode=MTLStorageModePrivate;
        x.hazardTrackingMode=k.hazardTrackingMode=v.hazardTrackingMode=MTLHazardTrackingModeTracked;
        x.length=v.length=4096;
        k.length=16383;
        void *in=(__bridge void *)x,*key=(__bridge void *)k,*val=(__bridge void *)v;
        int (*encode)(void *,void *,void *,void *,void *)=native_qwen4_ple_project_encode;
        assert(!encode(s,dev,in,key,val));
        k.length++;
        assert(!encode(s,dev,in,key,in));
        k.gpuAddress=4096;
        v.gpuAddress=20479;
        assert(!encode(s,dev,in,key,val));
        v.gpuAddress++;
        x.hazardTrackingMode=MTLHazardTrackingModeUntracked;
        assert(!encode(s,dev,in,key,val));
        x.hazardTrackingMode=MTLHazardTrackingModeTracked;
        assert(!d.starts && encode(s,dev,in,key,val));
        assert(d.starts==1 && d.ends==1 && d.dispatches==2 && d.allocated==budget);
        native_qwen4_ple_project_destroy(s);
    }
}
