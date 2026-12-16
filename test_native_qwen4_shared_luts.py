"""Offline Metal compilation and CPU mock only; no device or MLX required."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_shared_luts.h"
#include <assert.h>

struct native_qwen4_shared_store {
    native_qwen4_shared_stats stats;
    native_qwen4_shared_view layers[2];
};
const native_qwen4_shared_stats *native_qwen4_shared_store_stats(
    const native_qwen4_shared_store *s) { return &s->stats; }
const native_qwen4_shared_view *native_qwen4_shared_store_layer(
    const native_qwen4_shared_store *s,uint32_t i) { return i<2?&s->layers[i]:NULL; }

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger maxTotalThreadsPerThreadgroup,length;
@property MTLCommandBufferStatus status;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property uint64_t gpuAddress;
@property void *contents;
@property void **expected;
@property unsigned builds,starts,bindings,dispatches,ends;
@property BOOL failEncoder;
@end
@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    ++_builds;
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_shared_luts"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder {
    if (_failEncoder) return nil;
    ++_starts;
    _bindings=_dispatches=0;
    return self;
}
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bindings%2 && !offset && _bindings<8);
    assert((__bridge void *)b==_expected[_bindings++]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bindings==2*(++_dispatches));
    Mock *dst=(__bridge Mock *)_expected[_bindings-1];
    assert(g.width*64==dst.length/2 && t.width==64);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        d.maxTotalThreadsPerThreadgroup=63;
        char err[64]={0};
        assert(!native_qwen4_shared_luts_create(dev,"mock",err,sizeof(err)) && err[0]);
        d.maxTotalThreadsPerThreadgroup=64;
        native_qwen4_shared_luts *s=native_qwen4_shared_luts_create(dev,"mock",NULL,0);
        assert(s);
        static char host[8][16384];
        const unsigned entries[]={64,256,4096,4096};
        Mock *b[8];
        void *args[8];
        d.expected=args;
        for (unsigned i=0;i<8;++i) {
            b[i]=[Mock new];
            args[i]=(__bridge void *)b[i];
            b[i].device=d;
            b[i].storageMode=MTLStorageModeShared;
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            b[i].length=entries[i/2]*(i%2?2:4);
            b[i].contents=host[i];
            b[i].gpuAddress=16384*(i+1);
        }
        native_qwen4_shared_store store={.stats.layers=2};
        native_qwen4_shared_view *v=store.layers;
        v[0].gate.format=NATIVE_QWEN4_SHARED_LM8; v[0].gate.lut=args[2];
        v[0].up=v[0].down=v[0].gate;
        v[1].gate.format=NATIVE_QWEN4_SHARED_RTR4; v[1].gate.lut=args[6];
        v[1].up.format=NATIVE_QWEN4_SHARED_RTR3; v[1].up.lut=args[4];
        v[1].down.format=NATIVE_QWEN4_SHARED_LM6; v[1].down.lut=args[0];
        native_qwen4_shared_lut_buffers out={args[1],args[3],args[5],args[7]};
#define RUN() native_qwen4_shared_luts_encode(s,dev,&store,&out)
        for (unsigned i=0;i<8;++i) {
            --b[i].length; assert(!RUN()); ++b[i].length;
            ++b[i].length; assert(!RUN()); --b[i].length;
            b[i].device=nil; assert(!RUN()); b[i].device=d;
            b[i].storageMode=MTLStorageModePrivate; assert(!RUN());
            b[i].storageMode=MTLStorageModeShared;
            b[i].hazardTrackingMode=MTLHazardTrackingModeUntracked; assert(!RUN());
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            b[i].contents=NULL; assert(!RUN()); b[i].contents=host[i];
        }
        v[0].up.lut=args[0]; assert(!RUN()); v[0].up.lut=args[2];
        v[1].gate.lut=NULL; assert(!RUN()); v[1].gate.lut=args[6];
        out.rtr4=NULL; assert(!RUN());
        out.rtr4=out.rtr3; assert(!RUN()); out.rtr4=args[7];
        b[7].contents=host[0]+255; assert(!RUN()); b[7].contents=host[7];
        --b[7].gpuAddress; assert(!RUN()); ++b[7].gpuAddress;
        d.status=MTLCommandBufferStatusCommitted; assert(!RUN());
        d.status=MTLCommandBufferStatusNotEnqueued;
        d.failEncoder=YES; assert(!RUN()); d.failEncoder=NO;
        assert(!d.starts && RUN() && d.dispatches==4 && d.ends==1);
        out.lm6=out.rtr3=out.rtr4=NULL;
        d.expected=args+2;
        store.stats.layers=1;
        assert(RUN() && d.dispatches==1);
        v[0].gate.format=NATIVE_QWEN4_SHARED_LM5;
        v[0].up.format=NATIVE_QWEN4_SHARED_NVFP4R;
        v[0].up.lut=NULL;
        assert(RUN() && d.dispatches==1);
        v[0].down=v[0].up;
        assert(!RUN() && d.starts==3 && d.ends==3 && d.builds==2);
        native_qwen4_shared_luts_destroy(s);
    }
}
'''


class SharedLutTests(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "encoder"
            subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_shared_luts.m", "-x", "objective-c", "-", "-o", exe],
                           input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-c", "qwen4_shared_luts.metal", "-o", Path(tmp) / "luts.air"],
                           cwd=ROOT, check=True)
