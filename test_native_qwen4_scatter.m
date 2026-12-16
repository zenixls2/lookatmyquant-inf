#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_scatter.h"
#include <assert.h>
#include <string.h>

@interface Mock : NSObject {
@public
    uint32_t slots[8];
    void *bound[2];
}
@property(nonatomic,weak) id device;
@property NSUInteger length, maxTotalThreadsPerThreadgroup, count, starts, ends;
@property uint64_t gpuAddress;
@property void *contents;
@property MTLStorageMode storageMode;
@end
@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(id)options error:(NSError **)error {
    assert(text.length && !options && error);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_scatter"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)error {
    assert(fn==self && error);
    return self;
}
- (id)computeCommandEncoder { ++_starts; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i<2 && !offset && bound[i]==(__bridge void *)b);
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(i==2 && n && n<=sizeof(slots) && n%4==0);
    memcpy(slots,bytes,n);
    _count=n/4;
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.width==_count && t.width==256);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new], *a=[Mock new], *b=[Mock new];
        d.device=a.device=b.device=d;
        void *dev=(__bridge void *)d;
        d->bound[0]=(__bridge void *)a;
        d->bound[1]=(__bridge void *)b;
        char error[64];
        assert(!native_qwen4_scatter_create(dev,"mock",error,sizeof(error)) && error[0]);
        d.maxTotalThreadsPerThreadgroup=256;
        native_qwen4_scatter *s=native_qwen4_scatter_create(dev,"mock",NULL,0);
        assert(s);
        static uint32_t host[40*2048];
        a.contents=host;
        b.contents=host+8*2048;
        a.length=8*8192;
        b.length=32*8192;
        native_qwen4_route_job jobs[8]={0};
        const uint32_t indices[]={31,3,16,9,0,23,18,1};
        for (unsigned i=0;i<8;++i) {
            jobs[i].scatter=indices[i];
            jobs[i].token=indices[i]/8;
        }
#define RUN(n,r) native_qwen4_scatter_encode(s,dev,d->bound[0],d->bound[1],jobs,n,r)
        assert(!RUN(0,4) && !RUN(9,4) && !RUN(8,0) && !RUN(8,5) && !RUN(8,3));
        jobs[0].scatter=UINT32_MAX;
        assert(!RUN(8,4));
        jobs[0]=jobs[1];
        assert(!RUN(8,4));
        jobs[0].scatter=31;
        assert(!RUN(8,4));
        jobs[0].token=3;
        --a.length; assert(!RUN(8,4)); ++a.length;
        --b.length; assert(!RUN(8,4)); ++b.length;
        b.device=nil; assert(!RUN(8,4)); b.device=d;
        assert(!native_qwen4_scatter_encode(s,dev,d->bound[1],d->bound[1],jobs,8,4));
        b.contents=host+8*2048-1;
        assert(!RUN(8,4));
        b.contents=host+8*2048;
        if (@available(macOS 13.0,*)) {
            a.gpuAddress=4096;
            b.gpuAddress=8192;
            assert(!RUN(8,4));
            b.gpuAddress=4096+a.length;
        }
        assert(!d.starts && RUN(8,4) && d.ends==1);
        memset(jobs,0,sizeof(jobs));
        assert(d.count==8 && !memcmp(d->slots,indices,sizeof(indices)));
        jobs[0].scatter=7;
        assert(RUN(1,1) && d.ends==2 && d.count==1 && d->slots[0]==7);
        native_qwen4_scatter_destroy(s);
    }
    return 0;
}
