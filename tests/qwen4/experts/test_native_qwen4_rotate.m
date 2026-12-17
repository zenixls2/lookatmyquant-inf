#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_rotate.h"
#include <assert.h>
#include <string.h>

@interface Mock : NSObject {
@public
    void *args[3];
    uint64_t offsets[8];
    uint32_t mode;
}
@property(nonatomic,weak) id device;
@property NSUInteger length, maxTotalThreadsPerThreadgroup, count, starts, ends;
@property uint64_t gpuAddress;
@end
@implementation Mock
- (MTLStorageMode)storageMode { return MTLStorageModePrivate; }
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_rotate"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i<3 && !offset && args[i]==(__bridge void *)b);
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (i==3) {
        assert(n && n<=sizeof(offsets) && n%8==0);
        _count=n/8;
        memcpy(offsets,p,n);
    } else {
        assert(i==4 && n==sizeof(mode));
        memcpy(&mode,p,n);
    }
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.width==_count && t.width==256);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new], *x=[Mock new], *slab=[Mock new], *y=[Mock new];
        d.device=x.device=slab.device=y.device=d;
        d->args[0]=(__bridge void *)x;
        d->args[1]=(__bridge void *)slab;
        d->args[2]=(__bridge void *)y;
        void *dev=(__bridge void *)d;
        d.maxTotalThreadsPerThreadgroup=256;
        native_qwen4_rotate *s=native_qwen4_rotate_create(dev,"mock",NULL,0);
        assert(s);
        native_qwen4_route_job jobs[8]={0};
        for (unsigned i=0;i<8;++i) {
            jobs[i].scatter=31-i;
            jobs[i].token=3;
            jobs[i].gu.format_id=4+i%2;
            jobs[i].dn.format_id=6;
            jobs[i].gu.s_out_bits=(native_qwen4_part){16,128};
            jobs[i].dn.s_in_bits=(native_qwen4_part){144,64};
            jobs[i].dn.s_out_bits=(native_qwen4_part){208,256};
        }
#define RUN(m,n,mask) native_qwen4_rotate_encode(s,dev,m,jobs,n,mask, \
    d->args[0],d->args[1],d->args[2])
        slab.length=464;
        x.length=y.length=8*8192;
        assert(!RUN(3,1,0) && !RUN(0,0,0) && !RUN(0,9,0));
        assert(!RUN(1,1,64) && !RUN(0,1,64));
        jobs[0].dn.s_in_bits=(native_qwen4_part){0,0};
        assert(!RUN(1,1,0));
        jobs[0].dn.s_in_bits=jobs[1].dn.s_in_bits;
        jobs[0].dn.s_out_bits.offset=SIZE_MAX;
        assert(!RUN(2,1,0));
        jobs[0].dn.s_out_bits=jobs[1].dn.s_out_bits;
        --slab.length; assert(!RUN(2,1,0)); ++slab.length;
        jobs[0].scatter=30; assert(!RUN(0,2,0)); jobs[0].scatter=31;
        jobs[0].gu.format_id=32; assert(!RUN(0,1,0)); jobs[0].gu.format_id=4;
        x.gpuAddress=4096; y.gpuAddress=4100;
        assert(!RUN(2,1,0) && !d.starts);
        y.gpuAddress=1<<20;
        const unsigned in[]={4096,1024,8192}, out[]={2048,1024,8192};
        for (unsigned m=0;m<3;++m) {
            x.length=8*in[m]; y.length=8*out[m];
            --x.length; assert(!RUN(m,8,0)); ++x.length;
            --y.length; assert(!RUN(m,8,0)); ++y.length;
            assert(RUN(m,8,0) && d->mode==m && d.count==8);
            for (unsigned i=0;i<8;++i)
                assert(d->offsets[i]==(m==0 ? 16 : m==1 ? 144 : 208));
        }
        jobs[2].gu.s_out_bits=(native_qwen4_part){0,0};
        assert(RUN(0,3,1u<<5) && d.count==3);
        assert(d->offsets[0]==16 && d->offsets[1]==UINT64_MAX && d->offsets[2]==UINT64_MAX);
        assert(RUN(2,1,1u<<6) && d->offsets[0]==UINT64_MAX);
        assert(d.starts==5 && d.ends==5);
        native_qwen4_rotate_destroy(s);
    }
    return 0;
}
