"""Offline Metal compilation and CPU command mock only; no numerical parity claim."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_shared_gate.h"
#include <assert.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,strong) NSArray *buffers;
@property NSUInteger length, maxTotalThreadsPerThreadgroup, threadExecutionWidth;
@property NSUInteger starts, ends, bound, dispatches;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property uint64_t gpuAddress;
@property void *contents;
@end

@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_shared_gate"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; _bound=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bound++ && !offset && b==_buffers[i]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bound==4 && g.width==1 && t.width==512);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
    ++_dispatches;
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        d.maxTotalThreadsPerThreadgroup=512;
        d.threadExecutionWidth=16;
        assert(!native_qwen4_shared_gate_create(dev,"mock",NULL,0));
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=511;
        assert(!native_qwen4_shared_gate_create(dev,"mock",NULL,0));
        d.maxTotalThreadsPerThreadgroup=512;
        native_qwen4_shared_gate *s=native_qwen4_shared_gate_create(dev,"mock",NULL,0);
        assert(s);
        d.buffers=@[[Mock new],[Mock new],[Mock new],[Mock new]];
        void *p[4];
        for (unsigned i=0;i<4;++i) {
            Mock *b=d.buffers[i];
            p[i]=(__bridge void *)b;
            b.device=d;
            b.length=4096;
            b.gpuAddress=(i+1)*4096;
            b.storageMode=MTLStorageModePrivate;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
#define RUN() native_qwen4_shared_gate_encode(s,dev,p[0],p[1],p[2],p[3])
        assert(!native_qwen4_shared_gate_encode(s,dev,p[0],p[1],p[2],p[0]));
        for (Mock *b in d.buffers) {
            --b.length; assert(!RUN()); ++b.length;
            b.device=nil; assert(!RUN()); b.device=d;
            b.hazardTrackingMode=MTLHazardTrackingModeUntracked;
            assert(!RUN());
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
        Mock *a=d.buffers[0], *out=d.buffers[3];
        --out.gpuAddress; assert(!RUN()); ++out.gpuAddress;
        assert(!d.starts && RUN());
        static char host[8192];
        a.storageMode=out.storageMode=MTLStorageModeShared;
        a.contents=host;
        out.contents=host+4094;
        assert(!RUN());
        out.contents=host+4096;
        assert(RUN() && d.starts==2 && d.ends==2 && d.dispatches==2);
        native_qwen4_shared_gate_destroy(s);
    }
}
'''


class SharedGateTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'encoder'
            subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_shared_gate.m', '-x', 'objective-c', '-',
                            '-o', exe], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                            '-Werror', '-c', ROOT / 'qwen4_shared_gate.metal',
                            '-o', Path(tmp) / 'gate.air'], check=True)


if __name__ == '__main__':
    unittest.main()
