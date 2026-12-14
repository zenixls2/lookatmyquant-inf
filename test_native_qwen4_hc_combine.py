"""CPU-only encoder and scalar kernel mocks, plus offline Metal compilation."""
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
MOCK = r"""
#import <Metal/Metal.h>
#include "native_qwen4_hc_combine.h"
#include <assert.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger length,maxTotalThreadsPerThreadgroup;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property uint64_t gpuAddress;
@property void *contents;
@property(nonatomic,copy) NSString *name;
@end

static Mock *buf[4];
static unsigned count,starts,bound,dispatched,ends;
static BOOL fail;
@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name { return name; }
- (id)newComputePipelineStateWithFunction:(NSString *)name error:(NSError **)err {
    assert(err);
    Mock *p=[Mock new];
    p.device=self;
    p.name=name;
    p.maxTotalThreadsPerThreadgroup=_maxTotalThreadsPerThreadgroup;
    return p;
}
- (id)computeCommandEncoder {
    assert(!starts++);
    return fail ? nil : self;
}
- (void)setComputePipelineState:(Mock *)p {
    NSString *names[]={@"qwen4_hc_tile",@"qwen4_hc_add",@"qwen4_hc_combine"};
    assert([p.name isEqualToString:names[count-2]]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    assert(i==bound++ && i<count && !off && b==buf[i]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(bound==count && !dispatched++);
    assert(g.width==32 && t.width==256);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { assert(dispatched && !ends++); }
@end

static int run(native_qwen4_hc_combine *s,void *cb) {
    void *a[4];
    for (unsigned i=0;i<count;++i) a[i]=(__bridge void *)buf[i];
    if (count==2) return native_qwen4_hc_tile_encode(s,cb,a[0],a[1]);
    if (count==3) return native_qwen4_hc_add_encode(s,cb,a[0],a[1],a[2]);
    return native_qwen4_hc_combine_encode(s,cb,a[0],a[1],a[2],a[3]);
}

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new],*cb=[Mock new];
        void *dev=(__bridge void *)d,*cmd=(__bridge void *)cb;
        d.maxTotalThreadsPerThreadgroup=255;
        assert(!native_qwen4_hc_combine_create(dev,"mock",NULL,0));
        d.maxTotalThreadsPerThreadgroup=256;
        native_qwen4_hc_combine *s=native_qwen4_hc_combine_create(dev,"mock",NULL,0);
        assert(s);
        size_t sizes[][4]={{4096,16384},{16384,16384,16384},{16384,4096,8,16384}};
        char host[32768];
        for (count=2;count<=4;++count) {
            for (unsigned i=0;i<count;++i) {
                Mock *b=buf[i]=[Mock new];
                b.length=sizes[count-2][i];
                b.device=d;
                b.storageMode=MTLStorageModePrivate;
                b.hazardTrackingMode=MTLHazardTrackingModeTracked;
                b.gpuAddress=65536*(1+i);
            }
            cb.device=nil; assert(!run(s,cmd)); cb.device=d;
            for (unsigned i=0;i<count;++i) {
                Mock *b=buf[i];
                --b.length; assert(!run(s,cmd)); ++b.length;
                b.device=cb; assert(!run(s,cmd)); b.device=d;
                b.hazardTrackingMode=MTLHazardTrackingModeUntracked;
                assert(!run(s,cmd));
                b.hazardTrackingMode=MTLHazardTrackingModeTracked;
                uint64_t gpu=b.gpuAddress;
                b.gpuAddress=buf[(i+1)%count].gpuAddress+2;
                assert(!run(s,cmd)); b.gpuAddress=gpu;
            }
            buf[0].storageMode=buf[1].storageMode=MTLStorageModeShared;
            buf[0].contents=host; buf[1].contents=host+2;
            assert(!run(s,cmd));
            buf[1].contents=host+16384;
            assert(!starts);
            fail=YES; assert(!run(s,cmd) && starts && !ends);
            starts=0; fail=NO;
            assert(run(s,cmd) && starts && ends);
            starts=bound=dispatched=ends=0;
        }
        native_qwen4_hc_combine_destroy(s);
    }
}
"""

SCALAR = r"""
#include <cassert>
#include "qwen4_hc_combine.metal"
int main() {
    bfloat x[2048],h[8192],out[8192],inj[4]={1,2,3,4};
    for (uint i=0;i<2048;++i) x[i]=bfloat(i%17);
    for (uint i=0;i<8192;++i) {
        qwen4_hc_tile(x,h,i);
        assert(float(h[i])==(i%2048)%17);
        qwen4_hc_combine(h,x,inj,out,i);
        assert(float(out[i])==float(h[i])*(2+i/2048));
    }
    // Product 1 + 2^-6 + 2^-14 rounds before cancellation.
    x[0]=inj[0]=bfloat(1.0078125f);
    h[0]=bfloat(-1.015625f);
    qwen4_hc_combine(h,x,inj,out,0);
    assert(float(out[0])==0);
    // PLE: hidden + (gv + conv), with a BF16 tie at the inner sum.
    bfloat hidden[1]={-1},gv[1]={1},conv[1]={0.00390625f};
    qwen4_hc_add(gv,conv,h,0);
    qwen4_hc_add(hidden,h,out,0);
    assert(float(out[0])==0);
}
"""


class HCCombine(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "mock"
            subprocess.run([
                "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-I.",
                "native_qwen4_hc_combine.m", "-x", "objective-c", "-",
                "-framework", "Foundation", "-framework", "Metal", "-o", binary,
            ], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([binary], check=True, timeout=30)

    def test_scalar_kernel_bodies(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "scalar"
            (Path(tmp) / "metal_stdlib").write_text(
                "namespace metal { using bfloat=__bf16; using uint=unsigned; }\n"
                "#define kernel\n#define device\n"
            )
            subprocess.run([
                "clang++", "-std=c++17", "-Wno-unknown-attributes", "-I", tmp, "-I.",
                "-x", "c++", "-", "-o", binary,
            ], input=SCALAR, text=True, cwd=ROOT, check=True)
            subprocess.run([binary], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([
                "xcrun", "metal", "-std=metal3.1", "-fno-fast-math", "-Werror",
                "-c", ROOT / "qwen4_hc_combine.metal", "-o", Path(tmp) / "hc.air",
            ], check=True)


if __name__ == "__main__":
    unittest.main()
