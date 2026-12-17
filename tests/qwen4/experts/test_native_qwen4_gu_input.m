#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gu_input.h"
#include <assert.h>
#include <string.h>

@interface Mock : NSObject {
@public
    void *args[3];
    uint32_t groups[4];
}
@property(nonatomic,weak) id device;
@property NSUInteger length, maxTotalThreadsPerThreadgroup, count, starts, ends;
@property uint64_t gpuAddress;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property BOOL down;
@property void *contents;
@end
@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    _down=opts.preprocessorMacros[@"QWEN4_SHARED_DOWN_INPUT"]!=nil;
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:_down?@"qwen4_shared_down_input":@"qwen4_gu_input"]);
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
    assert(i==3 && n && n<=sizeof(groups) && n%4==0);
    _count=n/4;
    memcpy(groups,p,n);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.width==_count && t.width==256);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new], *x=[Mock new], *sign=[Mock new], *y=[Mock new];
        d.device=x.device=sign.device=y.device=d;
        d->args[0]=(__bridge void *)x;
        d->args[1]=(__bridge void *)sign;
        d->args[2]=(__bridge void *)y;
        void *dev=(__bridge void *)d;
        d.maxTotalThreadsPerThreadgroup=256;
        native_qwen4_gu_input *s=native_qwen4_gu_input_create(dev,"mock",NULL,0);
        assert(s);
        native_qwen4_route_job jobs[8]={0};
        unsigned slots[]={31,0,25,17,3,24,23,4};
        for (unsigned i=0;i<8;++i) {
            jobs[i].scatter=slots[i];
            jobs[i].token=slots[i]/8;
        }
#define RUN(n,r) native_qwen4_gu_input_encode(s,dev,jobs,n,r, \
    d->args[0],d->args[1],d->args[2])
        x.length=4*4096; sign.length=2048; y.length=8*4096;
        x.storageMode=sign.storageMode=y.storageMode=MTLStorageModePrivate;
        assert(!RUN(0,4) && !RUN(9,4) && !RUN(8,0) && !RUN(8,5) && !RUN(8,3));
        for (Mock *b in @[x,sign,y]) {
            --b.length; assert(!RUN(8,4)); ++b.length;
            b.device=x; assert(!RUN(8,4)); b.device=d;
        }
        jobs[0].scatter=24; assert(!RUN(8,4));
        jobs[0].scatter=UINT32_MAX; assert(!RUN(8,4));
        jobs[0].scatter=31; jobs[0].token=2; assert(!RUN(8,4)); jobs[0].token=3;
        x.gpuAddress=4096; y.gpuAddress=4096+x.length-1;
        assert(!RUN(8,4)); ++y.gpuAddress;
        sign.storageMode=y.storageMode=MTLStorageModeShared;
        unsigned char mem[2048+8*4096];
        sign.contents=mem; y.contents=mem+2047;
        assert(!RUN(8,4) && !d.starts);
        y.contents=mem+2048;
        assert(RUN(8,4) && d.count==3);
        assert(d->groups[0]==0x9200 && d->groups[1]==0x4802 && d->groups[2]==0x2503);
        for (unsigned i=0;i<8;++i) jobs[i].token=0, jobs[i].scatter=i;
        x.length=4096;
        assert(RUN(8,1) && d.count==1 && d->groups[0]==0xff00);
        assert(d.starts==2 && d.ends==2);
        x.hazardTrackingMode=sign.hazardTrackingMode=y.hazardTrackingMode=MTLHazardTrackingModeTracked;
#define SHARED(w,m) native_qwen4_shared_input_encode(s,dev,w,m,d->args[0],d->args[1],d->args[2])
        assert(SHARED(2048,1) && d->groups[0]==0x200);
        y.length=4096;
        assert(!SHARED(2048,1) && !SHARED(2048,2) && !SHARED(512,0));
        assert(SHARED(2048,0) && d->groups[0]==0x100);
        native_qwen4_gu_input_destroy(s);
        s=native_qwen4_shared_down_input_create(dev,"mock",NULL,0);
        assert(s && d.down && !RUN(1,1));
        x.length=y.length=1024; sign.length=512;
        assert(!SHARED(512,1) && SHARED(512,0) && d->groups[0]==0x100);
        --sign.length;
        assert(!SHARED(512,0));
        ++sign.length; y.hazardTrackingMode=MTLHazardTrackingModeUntracked;
        assert(!SHARED(512,0) && d.starts==5 && d.ends==5);
        native_qwen4_gu_input_destroy(s);
    }
}
