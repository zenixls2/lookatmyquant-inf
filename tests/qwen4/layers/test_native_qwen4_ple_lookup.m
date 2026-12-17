#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_ple_lookup.h"
#include "native_qwen4_ple_ids.h"
#include <assert.h>

@interface MockPle : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,strong) NSMutableData *data;
@property NSUInteger maxBufferLength,maxTotalThreadsPerThreadgroup,length,allocated;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLCommandBufferStatus status;
@property unsigned starts,ends,bindings;
@end
@implementation MockPle
- (void *)contents { return _data.mutableBytes; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts {
    assert(opts==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    _allocated+=n;
    MockPle *b=[MockPle new];
    b.device=self;
    b.length=n;
    b.data=[NSMutableData dataWithLength:n];
    b.hazardTrackingMode=MTLHazardTrackingModeTracked;
    return b;
}
- (id)newLibraryWithSource:(NSString *)src options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(src.length && opts && err);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqual:@"qwen4_ple_lookup"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; _bindings=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(i==_bindings++ && i==0 && n==1664);
    assert(fwrite(p,1,n,stdout)==n);
}
- (void)setBuffer:(MockPle *)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    assert(i==_bindings++ && !off && (i==1 ? b.length==71608 : b.length==4096));
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bindings==3 && g.width==16 && t.width==64);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(int argc,char **argv) {
    @autoreleasepool {
        MockPle *d=[MockPle new], *out=[MockPle new];
        out.device=d.device=d;
        d.maxBufferLength=NATIVE_QWEN4_PLE_LOOKUP_BYTES;
        d.maxTotalThreadsPerThreadgroup=64;
        void *dev=(__bridge void *)d,*dst=(__bridge void *)out;
        size_t budget=d.maxBufferLength;
        assert(!native_qwen4_ple_lookup_create(dev,argv[1],budget-1,"mock",NULL,0));
        assert(errno==EFBIG && !d.allocated);
        char error[128]={0};
        assert(!native_qwen4_ple_lookup_create(dev,argv[1],budget,"mock",error,sizeof(error)));
        assert(error[0] && !d.allocated);
        if (argc<3) return 0;
        native_qwen4_ple_lookup *s=native_qwen4_ple_lookup_create(dev,argv[2],budget,"mock",NULL,0);
        assert(s && d.allocated==budget);
        uint32_t ids[16]={0};
        out.storageMode=MTLStorageModePrivate;
        out.length=4096;
        out.hazardTrackingMode=MTLHazardTrackingModeUntracked;
        assert(!native_qwen4_ple_lookup_encode(s,dev,ids,dst));
        out.hazardTrackingMode=MTLHazardTrackingModeTracked;
        out.length=4095;
        assert(!native_qwen4_ple_lookup_encode(s,dev,ids,dst));
        out.length=4096;
        ids[15]=160003584;
        assert(!native_qwen4_ple_lookup_encode(s,dev,ids,dst));
        assert(!d.starts);
        native_qwen4_ple_ids state;
        native_qwen4_ple_ids_init(&state);
        assert(native_qwen4_ple_ids_next(&state,0,42,ids));
        assert(fwrite(ids,sizeof(ids),1,stdout)==1);
        assert(native_qwen4_ple_lookup_encode(s,dev,ids,dst));
        assert(native_qwen4_ple_ids_finish(&state,0,0));
        while (fread(ids,sizeof(ids),1,stdin)==1)
            assert(native_qwen4_ple_lookup_encode(s,dev,ids,dst));
        assert(d.starts==d.ends && d.allocated==budget);
        native_qwen4_ple_lookup_destroy(s);
    }
}
