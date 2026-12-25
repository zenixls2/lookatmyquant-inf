#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_swiglu.h"
#include <assert.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device, input, output;
@property NSUInteger length, maxTotalThreadsPerThreadgroup, count, starts, ends, bound;
@property NSUInteger threadExecutionWidth, fusedLookups;
@property MTLStorageMode storageMode;
@property uint64_t gpuAddress;
@property void *contents;
@end

@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 14.0,*)) assert(opts.languageVersion==MTLLanguageVersion3_1);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    if ([name isEqualToString:@"qwen4_swiglu_dn"]) ++_fusedLookups;
    else assert([name isEqualToString:@"qwen4_swiglu"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; _bound=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bound++ && i<2 && !offset && b==(i?_output:_input));
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bound==2 && g.width==_count*2 && t.width==256);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new], *a=[Mock new], *b=[Mock new];
        d.device=d;
        d.input=a;
        d.output=b;
        void *dev=(__bridge void *)d, *gu=(__bridge void *)a, *mid=(__bridge void *)b;
        char error[64]={0};
        const char *key="NATIVE_QWEN4_FUSE_EXPERT_MID";
        assert(!unsetenv(key));
        d.maxTotalThreadsPerThreadgroup=255;
        assert(!native_qwen4_swiglu_create(dev,"mock",error,sizeof(error)) && error[0]);
        d.maxTotalThreadsPerThreadgroup=256;
        native_qwen4_swiglu *s=native_qwen4_swiglu_create(dev,"mock",NULL,0);
        assert(s && !native_qwen4_swiglu_fused(s) && !d.fusedLookups);
        a.device=b.device=d;
        a.length=16384;
        b.length=8192;
        a.storageMode=b.storageMode=MTLStorageModePrivate;
        a.gpuAddress=65536;
        b.gpuAddress=a.gpuAddress+a.length;
#define RUN(n) native_qwen4_swiglu_encode(s,dev,gu,mid,n)
        assert(!RUN(0) && !RUN(9) && !RUN(SIZE_MAX));
        assert(!native_qwen4_swiglu_encode(s,dev,gu,gu,8));
        Mock *other=[Mock new];
        other.device=other;
        assert(!native_qwen4_swiglu_encode(s,(__bridge void *)other,gu,mid,8));
        for (Mock *buf in @[a,b]) {
            --buf.length; assert(!RUN(8)); ++buf.length;
            buf.device=nil; assert(!RUN(8)); buf.device=d;
        }
        b.gpuAddress-=2;
        assert(!RUN(8));
        b.gpuAddress+=2;
        static char host[24576];
        a.storageMode=b.storageMode=MTLStorageModeShared;
        b.contents=host;
        a.contents=host+8190;
        assert(!RUN(8) && !d.starts);
        a.contents=host+8192;
        for (unsigned n=1;n<=8;++n) {
            d.count=n;
            a.length=n*2048;
            b.length=n*1024;
            assert(RUN(n) && d.starts==n && d.ends==n);
        }
        native_qwen4_swiglu_destroy(s);
        assert(!setenv(key,"1",1));
        d.threadExecutionWidth=16;
        assert(!native_qwen4_swiglu_create(dev,"mock",error,sizeof(error)));
        assert(strstr(error,"qwen4_swiglu_dn"));
        d.threadExecutionWidth=32;
        s=native_qwen4_swiglu_create(dev,"mock",NULL,0);
        assert(native_qwen4_swiglu_fused(s) && d.fusedLookups==2);
        assert(RUN(8)); // Standalone BF16 output remains available.
        native_qwen4_swiglu_destroy(s);
    }
}
