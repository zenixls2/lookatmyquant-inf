"""CPU command mock with the production SwiGLU and shared-gate encoders."""
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
MOCK = r"""
#import <Metal/Metal.h>
#include "native_qwen4_shared_chain.h"
#include <assert.h>

enum { X, GU, MID, DOWN, W, OUT, N };
enum { GU_STEP=1, SWIGLU_STEP, DN_STEP, GATE_STEP };
static int step,fail_at;
static void *args[N],*command;

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger length,bound;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property uint64_t gpuAddress;
@property void *contents;
@property(nonatomic,copy) NSString *kernel;
@property BOOL encoding;
@end

@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(id)opts error:(NSError **)err {
    assert(text.length && opts && err);
    return self;
}
- (id)newFunctionWithName:(NSString *)name { return name; }
- (id)newComputePipelineStateWithFunction:(NSString *)name error:(NSError **)err {
    assert(err);
    Mock *p=[Mock new];
    p.device=self;
    p.kernel=name;
    return p;
}
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 512; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (id)computeCommandEncoder {
    assert((__bridge void *)self==command && !_encoding);
    ++step;
    assert(step==SWIGLU_STEP || step==GATE_STEP);
    if (step==fail_at) return nil;
    _encoding=YES;
    _bound=0;
    return self;
}
- (void)setComputePipelineState:(Mock *)p {
    assert([p.kernel isEqualToString:step==SWIGLU_STEP ? @"qwen4_swiglu" : @"qwen4_shared_gate"]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    int sw[]={GU,MID},gate[]={X,W,DOWN,OUT};
    assert(!offset && i==_bound++ && i<(step==SWIGLU_STEP ? 2u : 4u));
    assert((__bridge void *)b==args[step==SWIGLU_STEP ? sw[i] : gate[i]]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(step==SWIGLU_STEP ? (_bound==2 && g.width==2 && t.width==256)
                            : (_bound==4 && g.width==1 && t.width==512));
}
- (void)endEncoding { assert(_encoding); _encoding=NO; }
@end

static int gu(void *ctx,void *cb,uint32_t layer,void *x,void *out) {
    assert(ctx==args && cb==command && layer==1 && x==args[X] && out==args[GU]);
    assert(++step==GU_STEP);
    return step!=fail_at;
}
static int dn(void *ctx,void *cb,uint32_t layer,void *mid,void *out) {
    assert(ctx==args && cb==command && layer==1 && mid==args[MID] && out==args[DOWN]);
    assert(![(__bridge Mock *)cb encoding] && ++step==DN_STEP);
    return step!=fail_at;
}

int main(void) {
    @autoreleasepool {
        Mock *device=[Mock new],*cb=[Mock new],*buffers[N];
        cb.device=device;
        command=(__bridge void *)cb;
        void *dev=(__bridge void *)device;
        NSUInteger sizes[]={4096,2048,1024,4096,4096,4096};
        for (unsigned i=0;i<N;++i) {
            Mock *b=buffers[i]=[Mock new];
            b.device=device;
            b.length=sizes[i];
            b.gpuAddress=(i+1)*4096;
            b.storageMode=MTLStorageModePrivate;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
            args[i]=(__bridge void *)b;
        }
        void *weights[]={NULL,args[W]};
        native_qwen4_shared_chain s={
            .layers=2,.shared_gate_w=weights,.project_context=args,.encode_gu=gu,.encode_dn=dn,
            .swiglu=native_qwen4_swiglu_create(dev,"mock",NULL,0),
            .gate=native_qwen4_shared_gate_create(dev,"mock",NULL,0),
            .gu=args[GU],.mid=args[MID],.down=args[DOWN]};
        assert(s.swiglu && s.gate);
        native_qwen4_shared_encode_fn fn=native_qwen4_shared_chain_encode;
#define RUN(l) fn(&s,command,l,args[X],args[OUT])
        assert(!RUN(0) && !RUN(2));
        s.layers=41; assert(!RUN(1)); s.layers=2;
        s.encode_dn=NULL; assert(!RUN(1)); s.encode_dn=dn;
        s.down=args[X]; assert(!RUN(1)); s.down=args[DOWN];
        for (unsigned i=0;i<N;++i) {
            Mock *b=buffers[i];
            --b.length; assert(!RUN(1)); ++b.length;
            b.device=cb; assert(!RUN(1)); b.device=device;
            b.hazardTrackingMode=MTLHazardTrackingModeUntracked;
            assert(!RUN(1));
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
            uint64_t addr=b.gpuAddress;
            b.gpuAddress=buffers[(i+1)%N].gpuAddress+2;
            assert(!RUN(1)); b.gpuAddress=addr;
        }
        char host[4096];
        buffers[X].storageMode=buffers[MID].storageMode=MTLStorageModeShared;
        buffers[X].contents=host;
        buffers[MID].contents=host+2;
        assert(!RUN(1) && !step);
        buffers[MID].storageMode=MTLStorageModePrivate;
        for (fail_at=GATE_STEP;fail_at>=0;--fail_at) {
            step=0;
            assert(RUN(1)==!fail_at);
            assert(step==(fail_at ? fail_at : GATE_STEP) && !cb.encoding);
        }
        native_qwen4_swiglu_destroy(s.swiglu);
        native_qwen4_shared_gate_destroy(s.gate);
    }
}
"""


class SharedChain(unittest.TestCase):
    def test_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "mock"
            subprocess.run([
                "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-I.",
                "native_qwen4_shared_chain.m", "native_qwen4_swiglu.m",
                "native_qwen4_shared_gate.m", "-x", "objective-c", "-",
                "-framework", "Foundation", "-framework", "Metal", "-o", binary,
            ], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([binary], check=True)
