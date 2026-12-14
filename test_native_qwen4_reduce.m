#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_reduce.h"
#include <assert.h>

@interface Mock : NSObject {
@public
    void *expected[4];
}
@property(nonatomic,weak) id device;
@property NSUInteger length, maxTotalThreadsPerThreadgroup, rows, starts, ends, bound;
@property MTLStorageMode storageMode;
@property uint64_t gpuAddress;
@property void *contents;
@end

@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_reduce"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; _bound=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bound++ && i<4 && !offset && expected[i]==(__bridge void *)b);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bound==4 && g.width==_rows*8 && t.width==256);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        char error[64];
        assert(!native_qwen4_reduce_create(dev,"mock",error,sizeof(error)) && error[0]);
        d.maxTotalThreadsPerThreadgroup=256;
        native_qwen4_reduce *s=native_qwen4_reduce_create(dev,"mock",NULL,0);
        assert(s);
        Mock *b[4];
        void **args=d->expected;
        const size_t stride[]={65536,32,4096,4096};
        for (unsigned i=0;i<4;++i) {
            b[i]=[Mock new];
            b[i].device=d;
            b[i].storageMode=MTLStorageModePrivate;
            b[i].gpuAddress=(i+1)*262144;
            b[i].length=4*stride[i];
            args[i]=(__bridge void *)b[i];
        }
#define RUN(n) native_qwen4_reduce_encode(s,dev,args[0],args[1],args[2],args[3],n)
        assert(!RUN(0) && !RUN(5));
        for (unsigned i=0;i<4;++i) {
            --b[i].length; assert(!RUN(4)); ++b[i].length;
            b[i].device=nil; assert(!RUN(4)); b[i].device=d;
            void *saved=args[i];
            args[i]=NULL; assert(!RUN(4)); args[i]=saved;
        }
        args[3]=args[2]; assert(!RUN(4)); args[3]=(__bridge void *)b[3];
        b[3].gpuAddress=b[0].gpuAddress+b[0].length-4;
        assert(!RUN(4));
        b[3].gpuAddress=b[0].gpuAddress+b[0].length+128;
        b[2].storageMode=b[3].storageMode=MTLStorageModeShared;
        static char host[32768];
        b[2].contents=host;
        b[3].contents=host+16382;
        assert(!RUN(4) && !d.starts);
        b[3].contents=host+16384;
        for (unsigned n=1;n<=4;++n) {
            d.rows=n;
            for (unsigned i=0;i<4;++i) b[i].length=n*stride[i];
            assert(RUN(n) && d.ends==n);
        }
        native_qwen4_reduce_destroy(s);
    }
    return 0;
}
