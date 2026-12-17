#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_embed.h"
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
@property BOOL scalar;
@end
@implementation Mock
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
    assert([name isEqual:@"qwen4_embed"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; _bindings=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(Mock *)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    const size_t sizes[]={190833318,67528,4,16384};
    assert(i==_bindings++ && i<4 && !off && b.length==sizes[i] && (i!=2 || !_scalar));
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(_scalar && i==_bindings++ && i==2 && n==4 && *(const uint32_t *)p==248319);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bindings==4 && g.width==1 && t.width==256);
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
        void *dev=(__bridge void *)d;
        const size_t budget=NATIVE_QWEN4_EMBED_BYTES;
        char err[128]={0};
        assert(!native_qwen4_embed_create(dev,argv[1],budget-1,"mock",NULL,0));
        assert(errno==EFBIG && !d.allocated);
        assert(!native_qwen4_embed_create(dev,argv[1],budget,"mock",err,sizeof(err)));
        assert(errno==EINVAL && err[0] && !d.allocated);
        if (argc<3) return 0;
        native_qwen4_embed *s=native_qwen4_embed_create(dev,argv[2],budget,"mock",err,sizeof(err));
        assert(s && d.allocated==budget);
        Mock *token=[Mock new], *hidden=[Mock new];
        token.device=hidden.device=d;
        token.storageMode=hidden.storageMode=MTLStorageModePrivate;
        token.hazardTrackingMode=hidden.hazardTrackingMode=MTLHazardTrackingModeTracked;
        token.length=4;
        hidden.length=16383;
        void *ids=(__bridge void *)token,*out=(__bridge void *)hidden;
        assert(!native_qwen4_embed_encode(s,dev,0,out));
        hidden.length=16384;
        assert(!native_qwen4_embed_encode(s,dev,248320,out));
        assert(!native_qwen4_embed_encode_buffer(s,dev,NULL,out));
        assert(!native_qwen4_embed_encode_buffer(s,dev,out,out));
        token.gpuAddress=hidden.gpuAddress=4096;
        assert(!native_qwen4_embed_encode_buffer(s,dev,ids,out));
        token.gpuAddress=4092;
        token.hazardTrackingMode=MTLHazardTrackingModeUntracked;
        assert(!native_qwen4_embed_encode_buffer(s,dev,ids,out));
        token.hazardTrackingMode=MTLHazardTrackingModeTracked;
        assert(!d.starts && native_qwen4_embed_encode_buffer(s,dev,ids,out));
        d.scalar=YES;
        assert(native_qwen4_embed_encode(s,dev,248319,out));
        assert(d.starts==2 && d.ends==2 && d.allocated==budget);
        native_qwen4_embed_destroy(s);
    }
}
