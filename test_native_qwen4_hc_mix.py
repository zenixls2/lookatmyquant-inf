"""CPU command and SIMD mocks, plus offline compilation. No GPU parity claim."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r"""
#import <Metal/Metal.h>
#include "native_qwen4_hc_mix.h"
#include <assert.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger length,maxTotalThreadsPerThreadgroup,threadExecutionWidth;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property uint64_t gpuAddress;
@property void *contents;
@property(nonatomic,copy) NSString *name;
@end

typedef struct {
    const char *name;
    unsigned groups,threads,bytes[3],offset,dense_n;
} Case;
static const Case cases[]={
    {"norm",4,512,{16384,16384,16384},0,0},
    {"activate",1,256,{512,512,0},0,0},
    {"finish",8,256,{16384,16384,4096},0,0},
    {"inject",1,4,{8,8,0},0,0},
    {"inject",1,4,{520,8,0},512,0},
    {"dense",1,256,{16384,65536,8},0,8192},
    {"dense",64,256,{16384,4194304,512},0,8192},
    {"dense",256,256,{512,4194304,16384},0,256}
};
static Mock *buf[3];
static unsigned test,starts,bound,dispatches,ends;
static BOOL fail;
@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name { return name; }
- (id)newComputePipelineStateWithFunction:(NSString *)name error:(NSError **)err {
    assert(err);
    Mock *p=[Mock new];
    p.device=self;
    p.name=name;
    p.threadExecutionWidth=_threadExecutionWidth;
    p.maxTotalThreadsPerThreadgroup=_maxTotalThreadsPerThreadgroup;
    return p;
}
- (id)computeCommandEncoder {
    assert(!starts++);
    return fail ? nil : self;
}
- (void)setComputePipelineState:(Mock *)p {
    NSString *expected=[NSString stringWithFormat:@"qwen4_hc_mix_%s",cases[test].name];
    assert([p.name isEqualToString:expected]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    assert(i==bound++ && i<3 && b==buf[i] && off==(i ? 0 : cases[test].offset));
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(i==bound++ && i==3 && n==4 && *(const uint32_t *)bytes==cases[test].dense_n);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    Case c=cases[test];
    assert(bound==(c.dense_n ? 4u : c.bytes[2] ? 3u : 2u) && !dispatches++);
    assert(g.width==c.groups && t.width==c.threads);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
}
- (void)endEncoding { assert(dispatches && !ends++); }
@end

static int run(native_qwen4_hc_mix *s,void *cb) {
    void *x=(__bridge void *)buf[0],*y=(__bridge void *)buf[1],*z=(__bridge void *)buf[2];
    switch (test) {
        case 0: return native_qwen4_hc_mix_norm_encode(s,cb,x,y,z);
        case 1: return native_qwen4_hc_mix_activate_encode(s,cb,x,y);
        case 2: return native_qwen4_hc_mix_finish_encode(s,cb,x,y,z);
        case 3: case 4: return native_qwen4_hc_mix_inject_encode(s,cb,x,test==4 ? 256 : 0,y);
        default: return native_qwen4_hc_mix_dense_encode(s,cb,(native_qwen4_hc_dense_kind)(test-5),x,y,z);
    }
}

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new],*cb=[Mock new];
        void *dev=(__bridge void *)d,*cmd=(__bridge void *)cb;
        d.maxTotalThreadsPerThreadgroup=512;
        d.threadExecutionWidth=16;
        assert(!native_qwen4_hc_mix_create(dev,"mock",NULL,0));
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=511;
        assert(!native_qwen4_hc_mix_create(dev,"mock",NULL,0));
        d.maxTotalThreadsPerThreadgroup=512;
        native_qwen4_hc_mix *s=native_qwen4_hc_mix_create(dev,"mock",NULL,0);
        assert(s);
        for (test=0;test<sizeof(cases)/sizeof(*cases);++test) {
            unsigned count=cases[test].bytes[2] ? 3 : 2;
            for (unsigned i=0;i<count;++i) {
                Mock *b=buf[i]=[Mock new];
                b.length=cases[test].bytes[i];
                b.device=d;
                b.storageMode=MTLStorageModePrivate;
                b.hazardTrackingMode=MTLHazardTrackingModeTracked;
                b.gpuAddress=8388608*(1+i);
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
            if (test==4) assert(!native_qwen4_hc_mix_inject_encode(s,cmd,
                (__bridge void *)buf[0],255,(__bridge void *)buf[1]));
            buf[0].storageMode=buf[1].storageMode=MTLStorageModeShared;
            buf[0].contents=(void *)0x10000; buf[1].contents=(void *)0x10002;
            assert(!run(s,cmd));
            buf[1].contents=(void *)0x20000;
            assert(!starts);
            fail=YES; assert(!run(s,cmd) && starts && !ends);
            starts=0; fail=NO;
            assert(run(s,cmd) && starts && ends);
            starts=bound=dispatches=ends=0;
        }
        native_qwen4_hc_mix_destroy(s);
    }
}
"""

SHIM = r"""
#include <cassert>
#include <cmath>
#include <initializer_list>
#define kernel
#define device
#define constant const
#define threadgroup static
#define threadgroup_barrier(x) ((void)0)
namespace metal {
using bfloat=__bf16;
using uint=unsigned;
using ushort=unsigned short;
using std::abs;
namespace precise {
using std::exp;
float rsqrt(float x) { return 1.0f/std::sqrt(x); }
}
// Run lanes and groups in descending order so each shuffle source and
// each group partial is available before its consumer.
static uint lane,call;
static float values[20][32];
float simd_shuffle_down(float v,ushort d) {
    float *row=values[call++];
    row[lane]=v;
    return lane+d<32 ? row[lane+d] : v;
}
float simd_sum(float v) {
    float *row=values[call++];
    row[lane]=v;
    if (!lane) for (int i=1;i<32;++i) v+=row[i];
    return v;
}
}
"""

SCALAR = r"""
#include "qwen4_hc_mix.metal"
static bfloat x[8192],w[8192*256],out[8192];
int main() {
    // Only lane zero consumes either reduction. Test exact power-of-two rows.
    for (int i=0;i<8192;++i) {
        x[i]=bfloat(1 << (i/2048));
        w[i]=bfloat(i/2048);
    }
    for (int c=0;c<4;++c) {
        for (int t=511;t>=0;--t) {
            lane=t%32; call=0;
            qwen4_hc_mix_norm(x,w,out,t,c*512+t,t/32,lane);
        }
        for (int j=0;j<4;++j) assert(float(out[c*2048+j])==1+c);
    }
    // Tiny input distinguishes epsilon and FP32 normalization before weight.
    for (int i=0;i<2048;++i) { x[i]=bfloat(0.0009765625f); w[i]=bfloat(2); }
    for (int t=511;t>=0;--t) {
        lane=t%32; call=0;
        qwen4_hc_mix_norm(x,w,out,t,t,t/32,lane);
    }
    float a=float(x[0]);
    assert(out[0]==bfloat(3*a/std::sqrt(a*a+1e-6f)));
    x[0]=bfloat(0); x[1]=bfloat(-4); x[2]=bfloat(4); x[3]=bfloat(400);
    for (int i=0;i<4;++i) {
        qwen4_hc_mix_inject(x,out,i);
        qwen4_hc_mix_activate(x,w,i);
        assert(w[i]==bfloat(float(x[i])*0.125f*float(out[i])));
    }
    assert(float(out[0])==1 && float(out[1])==0.5390625f);
    assert(float(out[2])==1.4609375f && float(out[3])==2);
    for (int i=0;i<8192;++i) {
        float terms[]={512,2,-512,4};
        x[i]=bfloat(terms[i/2048]); w[i]=bfloat(0);
    }
    for (int i=0;i<2048;++i) {
        qwen4_hc_mix_finish(x,w,out,i);
        assert(float(out[i])==0.5f); // 256+1 ties to 256 in BF16
    }
    for (unsigned n : {8192u,256u}) {
        unsigned m=n==8192 ? 256 : 8192;
        for (uint j=0;j<n;++j) x[j]=bfloat(int(j%5)-2);
        for (uint i=0;i<m*n;++i) w[i]=bfloat(int(i%13)-6);
        for (uint g=0;g<m/(n==8192 ? 4 : 32);++g)
            for (int t=255;t>=0;--t) {
                lane=t%32; call=0;
                qwen4_hc_mix_dense(x,w,out,n,g,t/32,lane);
            }
        for (uint r=0;r<m;++r) {
            float ref=0;
            for (uint j=0;j<n;++j) ref+=float(x[j])*float(w[r*n+j]);
            assert(out[r]==bfloat(ref));
        }
    }
}
"""


class HCMix(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "mock"
            subprocess.run([
                "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-I.",
                "native_qwen4_hc_mix.m", "-x", "objective-c", "-",
                "-framework", "Foundation", "-framework", "Metal", "-o", binary,
            ], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([binary], check=True, timeout=30)

    def test_cpu_kernel_bodies(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "scalar"
            (Path(tmp) / "metal_stdlib").write_text(SHIM)
            subprocess.run([
                "clang++", "-std=c++17", "-Wno-unknown-attributes", "-I", tmp, "-I.",
                "-x", "c++", "-", "-o", binary,
            ], input=SCALAR, text=True, cwd=ROOT, check=True)
            subprocess.run([binary], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([
                "xcrun", "metal", "-std=metal3.1", "-fno-fast-math", "-Werror",
                "-c", ROOT / "qwen4_hc_mix.metal", "-o", Path(tmp) / "hc.air",
            ], check=True)


if __name__ == "__main__":
    unittest.main()
