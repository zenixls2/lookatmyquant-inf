#import <Metal/Metal.h>
#include "native_qwen4_hc_project.h"
#include <assert.h>

// CPU-only stand-in for device, library, pipelines, command and buffers.
@interface HCMock : NSObject
@property(nonatomic,weak) HCMock *device;
@property(nonatomic,strong) NSMutableData *data;
@property NSUInteger length;
@property NSUInteger requested,live,failAt;
@property MTLStorageMode storageMode;
@property unsigned dispatches,n,fmt,bindings;
@property BOOL fail;
@end
@implementation HCMock
- (NSUInteger)maxThreadgroupMemoryLength { return 32768; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 256; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (uint64_t)gpuAddress { return 0; }
- (void *)contents { return self.data.mutableBytes; }
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e {
    assert(s && o && e); return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name hasPrefix:@"qwen4_hc_project_"]); return self;
}
- (id)newComputePipelineStateWithFunction:(id)f error:(NSError **)e {
    assert(f && e); return self;
}
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    if (self.failAt && self.live+1==self.failAt) return nil;
    self.requested+=n;
    self.live++;
    HCMock *b=[HCMock new];
    b.device=self;
    b.length=n;
    b.storageMode=o==MTLResourceStorageModePrivate ? MTLStorageModePrivate : MTLStorageModeShared;
    b.data=[NSMutableData dataWithLength:n];
    return b;
}
- (void)dealloc {
    if (_length) self.device.live--;
}
- (id)computeCommandEncoder { self.bindings=0; return self.fail ? nil : self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(HCMock *)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    assert(b.device==self && b.length && !o && i==self.bindings);
    self.bindings++;
}
- (void)setBytes:(const unsigned *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(n==8 && i==self.bindings);
    self.n=p[0]; self.fmt=p[1];
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    BOOL dot=self.dispatches%2;
    assert(self.bindings==(dot ? 6 : 3));
    assert(g.width==(dot ? (self.n==256 ? 8192 : 256) : 1));
    assert(t.width==(dot ? 32 : 256));
    self.dispatches++;
}
- (void)endEncoding {}
@end

#define ptr(x) ((__bridge void *)(x))
#ifndef HC_BANK_TEST
int main(int argc,char **argv) {
    @autoreleasepool {
        assert(argc==3);
        HCMock *dev=[HCMock new];
        dev.device=dev;
        native_qwen4_hc_project *p=native_qwen4_hc_project_create(ptr(dev),"mock",NULL,0);
        assert(p);
        int pairs=atoi(argv[2]);
        if (!pairs) assert(!native_qwen4_hc_project_open(p,argv[1],0,0));
        unsigned seen=0;
        for (int i=0;i<pairs;i++) @autoreleasepool {
            unsigned l=i/2;
            native_qwen4_hc_project_weights *w=native_qwen4_hc_project_open(p,argv[1],l,i%2);
            if (!w) { fprintf(stderr,"failed pair %d\n",i); return 1; }
            if (i==pairs-1) { native_qwen4_hc_project_destroy(p); p=NULL; }
            native_qwen4_hc_block b={0};
            assert(native_qwen4_hc_project_bind(w,&b) && b.project_context==w);
            assert(b.weight && b.inject_weight && b.down_rows==256);
            HCMock *x=[dev newBufferWithLength:16384 options:MTLResourceStorageModePrivate];
            HCMock *y=[dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
            dev.dispatches=0;
            assert(!b.down_project(w,ptr(dev),l+1,ptr(x),ptr(y),256));
            assert(!b.down_project(w,ptr(dev),l,ptr(x),ptr(y),260));
            assert(!b.up_project(w,ptr(dev),l,ptr(x),ptr(y),8192));
            assert(!b.down_project(w,ptr(dev),l,ptr(x),ptr(x),256));
            dev.fail=YES;
            assert(!b.down_project(w,ptr(dev),l,ptr(x),ptr(y),256));
            dev.fail=NO;
            assert(!dev.dispatches);
            assert(b.down_project(w,ptr(dev),l,ptr(x),ptr(y),256) && dev.n==8192);
            seen|=1u<<dev.fmt;
            assert(b.up_project(w,ptr(dev),l,ptr(y),ptr(x),8192) && dev.n==256);
            seen|=1u<<dev.fmt;
            assert(dev.dispatches==4);
            native_qwen4_hc_project_close(w);
        }
        if (pairs==80) assert(seen==((1<<12)|(1<<8)|(1<<6)|(1<<5)|(1<<4)|1));
        native_qwen4_hc_project_destroy(p);
    }
}
#endif
