"""Offline compilation and CPU Metal command mock; no numerical parity claim."""
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
MOCK = r"""
#import <Metal/Metal.h>
#include "native_qwen4_shared_nv.h"
#include <assert.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,copy) NSString *name;
@property NSUInteger length,maxTotalThreadsPerThreadgroup,threadExecutionWidth;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property uint64_t gpuAddress;
@property void *contents;
@end

enum { X,SIGNS,ROT,CODES,SCALES,OUTER,BASE,NBUF };
static Mock *buf[NBUF];
static void *arg(unsigned i) { return (__bridge void *)buf[i]; }
static unsigned starts,ends,dispatches,bound,fail_at;

@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err && opts.languageVersion==MTLLanguageVersion3_1);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name { return name; }
- (id)newComputePipelineStateWithFunction:(NSString *)name error:(NSError **)err {
    assert(err);
    Mock *pipe=[Mock new];
    pipe.device=self;
    pipe.name=name;
    pipe.maxTotalThreadsPerThreadgroup=_maxTotalThreadsPerThreadgroup;
    pipe.threadExecutionWidth=_threadExecutionWidth;
    return pipe;
}
- (id)computeCommandEncoder {
    assert(starts==ends && starts<2);
    bound=0;
    return ++starts==fail_at ? nil : self;
}
- (void)setComputePipelineState:(Mock *)pipe {
    assert([pipe.name isEqualToString:starts==1 ? @"qwen4_shared_nv_rotate" : @"qwen4_shared_nv_project"]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    unsigned rot[]={X,SIGNS,ROT},proj[]={ROT,CODES,SCALES,OUTER,BASE};
    assert(!offset && i==bound++ && i<(starts==1 ? 3u : 5u));
    assert(b==buf[starts==1 ? rot[i] : proj[i]]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
    assert(starts==1 ? (bound==3 && g.width==16 && t.width==32)
                     : (bound==5 && g.width==64 && t.width==256));
    ++dispatches;
}
- (void)endEncoding { assert(++ends==dispatches); }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new],*cb=[Mock new];
        cb.device=d;
        void *dev=(__bridge void *)d,*command=(__bridge void *)cb;
        d.maxTotalThreadsPerThreadgroup=256;
        d.threadExecutionWidth=16;
        assert(!native_qwen4_shared_nv_create(dev,"mock",NULL,0));
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=255;
        assert(!native_qwen4_shared_nv_create(dev,"mock",NULL,0));
        d.maxTotalThreadsPerThreadgroup=256;
        native_qwen4_shared_nv *s=native_qwen4_shared_nv_create(dev,"mock",NULL,0);
        assert(s);
        const NSUInteger sizes[]={4096,16,8192,524288,65536,4,2048};
        for (unsigned i=0;i<NBUF;++i) {
            Mock *b=buf[i]=[Mock new];
            b.device=d;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
            b.storageMode=MTLStorageModePrivate;
            b.gpuAddress=(i+1)*524288;
            b.length=sizes[i];
        }
        native_qwen4_shared_projection_view gate={.format=NATIVE_QWEN4_SHARED_NVFP4R,
            .m=512,.n=2048,.lora_rank=16,.codes=arg(CODES),.block_scales=arg(SCALES),
            .outer=arg(OUTER),.s_blk=arg(SIGNS)};
        native_qwen4_shared_nv_context ctx={s,arg(ROT)};
        assert(!native_qwen4_shared_nv_special(NULL,command,&gate,arg(X),arg(BASE)));
#define RUN() native_qwen4_shared_nv_special(&ctx,command,&gate,arg(X),arg(BASE))
        gate.format=NATIVE_QWEN4_SHARED_LM8; assert(!RUN());
        gate.format=NATIVE_QWEN4_SHARED_NVFP4R;
        --gate.n; assert(!RUN()); ++gate.n;
        --gate.m; assert(!RUN()); ++gate.m;
        gate.outer=NULL; assert(!RUN()); gate.outer=arg(OUTER);
        cb.device=cb; assert(!RUN()); cb.device=d;
        for (unsigned i=0;i<NBUF;++i) {
            Mock *b=buf[i];
            --b.length; assert(!RUN()); ++b.length;
            b.device=cb; assert(!RUN()); b.device=d;
            b.hazardTrackingMode=MTLHazardTrackingModeUntracked;
            assert(!RUN()); b.hazardTrackingMode=MTLHazardTrackingModeTracked;
            uint64_t addr=b.gpuAddress;
            b.gpuAddress=buf[(i+1)%NBUF].gpuAddress+2;
            assert(!RUN()); b.gpuAddress=addr;
        }
        char host[8192];
        buf[X].storageMode=buf[BASE].storageMode=MTLStorageModeShared;
        buf[X].contents=host;
        assert(!RUN());
        buf[BASE].contents=host+4095; assert(!RUN());
        buf[BASE].contents=host+4096;
        assert(!starts);
        for (fail_at=2;fail_at;--fail_at) {
            assert(!RUN() && starts==fail_at && ends==fail_at-1);
            starts=ends=dispatches=0;
        }
        assert(RUN() && starts==2 && ends==2);
        native_qwen4_shared_nv_destroy(s);
    }
}
"""


class SharedNV(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "mock"
            subprocess.run([
                "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-I.",
                "native_qwen4_shared_nv.m", "-x", "objective-c", "-",
                "-framework", "Foundation", "-framework", "Metal", "-o", binary,
            ], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([binary], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([
                "xcrun", "metal", "-std=metal3.1", "-fno-fast-math", "-Werror",
                "-c", ROOT / "qwen4_shared_nv.metal", "-o", Path(tmp) / "nv.air",
            ], check=True)


if __name__ == "__main__":
    unittest.main()
