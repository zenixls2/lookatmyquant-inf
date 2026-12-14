"""Offline Metal compilation and CPU encoder mock; no device execution."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gdn_step.h"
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
    assert([name isEqualToString:@"qwen4_gdn_step"]);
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
    assert(_bound==8 && g.width==1 && g.height==128 && g.depth==32);
    assert(t.width==32 && t.height==1 && t.depth==1);
    ++_dispatches;
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        d.maxTotalThreadsPerThreadgroup=32;
        d.threadExecutionWidth=16;
        assert(!native_qwen4_gdn_step_create(dev,"mock",NULL,0));
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=31;
        assert(!native_qwen4_gdn_step_create(dev,"mock",NULL,0));
        d.maxTotalThreadsPerThreadgroup=32;
        native_qwen4_gdn_step *s=native_qwen4_gdn_step_create(dev,"mock",NULL,0);
        assert(s);
        NSMutableArray *buffers=[NSMutableArray array];
        d.buffers=buffers;
        const size_t sizes[]={32768,128,128,128,128,2097152,16384,2097152};
        void *p[8];
        for (unsigned i=0;i<8;++i) {
            Mock *b=[Mock new];
            [buffers addObject:b];
            p[i]=(__bridge void *)b;
            b.device=d;
            b.length=sizes[i];
            b.gpuAddress=(i+1)*2097152;
            b.storageMode=MTLStorageModePrivate;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
#define RUN() native_qwen4_gdn_step_encode(s,dev,p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7])
        for (Mock *b in buffers) {
            --b.length; assert(!RUN()); ++b.length;
            b.device=nil; assert(!RUN()); b.device=d;
            b.hazardTrackingMode=MTLHazardTrackingModeUntracked;
            assert(!RUN());
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
        Mock *in=buffers[5], *out=buffers[7];
        p[7]=p[5]; assert(!RUN()); p[7]=(__bridge void *)out;
        out.gpuAddress=in.gpuAddress-4;
        assert(!RUN());
        out.gpuAddress=8*2097152;
        assert(!d.starts && RUN());
        static char host[4194304];
        in.storageMode=out.storageMode=MTLStorageModeShared;
        in.contents=host;
        assert(!RUN());
        out.contents=host+in.length-4;
        assert(!RUN());
        out.contents=host+in.length;
        assert(RUN() && d.starts==2 && d.ends==2 && d.dispatches==2);
        native_qwen4_gdn_step_destroy(s);
    }
}
'''


class GdnStepTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'encoder'
            subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_gdn_step.m', '-x', 'objective-c', '-',
                            '-o', exe], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                            '-Werror', '-c', ROOT / 'qwen4_gdn_step.metal',
                            '-o', Path(tmp) / 'step.air'], check=True)


if __name__ == '__main__':
    unittest.main()
