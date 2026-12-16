"""CPU encoder mock and offline Metal compilation only; no bit-parity claim."""
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
MOCK = r"""
#import <Metal/Metal.h>
#include "native_qwen4_shared_post.h"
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

enum { X,A,DX,B,BASE,OUT,SCALE,NBUF };
static Mock *buf[NBUF];
static void *arg(unsigned i) { return (__bridge void *)buf[i]; }
static native_qwen4_shared_projection_view p;
static unsigned starts,ends,fail_at,bound,dispatches;
static size_t src,dst;

@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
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
    assert([pipe.name isEqualToString:starts==1 ? @"qwen4_shared_post_a" : @"qwen4_shared_post_b"]);
}
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    unsigned a[]={X,A,DX},second[]={DX,B,BASE,p.row_scale ? SCALE : B,OUT};
    assert(i==bound++ && i<(starts==1 ? 3u : 5u));
    assert(b==buf[starts==1 ? a[i] : second[i]]);
    assert(off==(b==buf[BASE] ? src*4 : b==buf[OUT] ? dst*2 : 0));
}
- (void)setBytes:(const void *)v length:(NSUInteger)len atIndex:(NSUInteger)i {
    assert(i==bound++ && len==4);
    assert(*(const uint32_t *)v==(starts==1 ? p.n : (uint32_t)!!p.row_scale));
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
    assert(starts==1 ? (bound==4 && g.width==2 && t.width==256)
                     : (bound==6 && g.width==p.m/8 && t.width==32));
    ++dispatches;
}
- (void)endEncoding { assert(++ends==dispatches); }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new],*cb=[Mock new];
        cb.device=d;
        void *dev=(__bridge void *)d,*command=(__bridge void *)cb;
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=255;
        assert(!native_qwen4_shared_post_create(dev,"mock",NULL,0));
        d.maxTotalThreadsPerThreadgroup=256;
        native_qwen4_shared_post *s=native_qwen4_shared_post_create(dev,"mock",NULL,0);
        assert(s);
        for (unsigned i=0;i<NBUF;++i) {
            Mock *b=buf[i]=[Mock new];
            b.device=d;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
            b.storageMode=MTLStorageModePrivate;
            b.gpuAddress=(i+1)*524288;
        }
#define RUN() native_qwen4_shared_post_encode(s,command,&p,arg(X),arg(BASE),src,arg(DX),arg(OUT),dst)
        p=(native_qwen4_shared_projection_view){.lora_rank=16,.lora_a=arg(A),.lora_b=arg(B)};
        for (unsigned test=0;test<7;++test) {
            p.m=(unsigned[]){512,512,512,2048,4096,8192,2048}[test];
            p.n=test==3 ? 512 : test==6 ? 4096 : 2048;
            src=test==1 ? 512 : 0;
            dst=test==1 || test==2 ? 512 : 0;
            p.row_scale=test>0 && test<4 ? arg(SCALE) : NULL;
            size_t sizes[]={2*p.n,32*p.n,64,32*p.m,4*(src+p.m),2*(dst+p.m),2*p.m};
            for (unsigned i=0;i<NBUF;++i) buf[i].length=sizes[i];
            for (unsigned i=0;i<(p.row_scale ? NBUF : SCALE);++i) {
                Mock *b=buf[i];
                --b.length; assert(!RUN()); ++b.length;
                b.device=cb; assert(!RUN()); b.device=d;
                b.hazardTrackingMode=MTLHazardTrackingModeUntracked;
                assert(!RUN());
                b.hazardTrackingMode=MTLHazardTrackingModeTracked;
                uint64_t addr=b.gpuAddress;
                b.gpuAddress=buf[(i+1)%SCALE].gpuAddress+2;
                assert(!RUN()); b.gpuAddress=addr;
            }
            char host[4096];
            buf[X].storageMode=buf[DX].storageMode=MTLStorageModeShared;
            buf[X].contents=host; buf[DX].contents=host+8;
            assert(!RUN());
            buf[DX].storageMode=MTLStorageModePrivate;
            --p.lora_rank; assert(!RUN()); ++p.lora_rank;
            --p.m; assert(!RUN()); ++p.m;
            ++src; assert(!RUN()); --src;
            ++dst; assert(!RUN()); --dst;
            assert(!starts);
            for (fail_at=0;fail_at<=2;++fail_at) {
                assert(RUN()==!fail_at);
                assert(starts==(fail_at ? fail_at : 2));
                assert(ends==(fail_at ? fail_at-1 : 2));
                starts=ends=dispatches=0;
            }
        }
        native_qwen4_shared_post_destroy(s);
    }
}
"""


class SharedPost(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "mock"
            subprocess.run([
                "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-I.",
                "native_qwen4_shared_post.m", "-x", "objective-c", "-",
                "-framework", "Foundation", "-framework", "Metal", "-o", binary,
            ], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([binary], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([
                "xcrun", "metal", "-std=metal3.1", "-fno-fast-math", "-Werror",
                "-c", ROOT / "qwen4_shared_post.metal", "-o", Path(tmp) / "post.air",
            ], check=True)


if __name__ == "__main__":
    unittest.main()
