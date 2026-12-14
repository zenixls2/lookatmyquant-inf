"""CPU encoder mock and offline Metal compilation only."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gdn_pre.h"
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
    assert([name isEqualToString:@"qwen4_gdn_pre"]);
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
    assert(_bound==5 && g.width==64 && t.width==128);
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
        d.maxTotalThreadsPerThreadgroup=128;
        d.threadExecutionWidth=16;
        assert(!native_qwen4_gdn_pre_create(dev,"mock",NULL,0));
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=127;
        assert(!native_qwen4_gdn_pre_create(dev,"mock",NULL,0));
        d.maxTotalThreadsPerThreadgroup=128;
        native_qwen4_gdn_pre *s=native_qwen4_gdn_pre_create(dev,"mock",NULL,0);
        assert(s);
        d.buffers=@[[Mock new],[Mock new],[Mock new],[Mock new],[Mock new]];
        void *p[5];
        const size_t bytes[]={32768,98304,131072,32768,98304};
        for (unsigned i=0;i<5;++i) {
            Mock *b=d.buffers[i];
            p[i]=(__bridge void *)b;
            b.device=d;
            b.length=bytes[i];
            b.gpuAddress=(i+1)*262144;
            b.storageMode=MTLStorageModePrivate;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
#define RUN() native_qwen4_gdn_pre_encode(s,dev,p[0],p[1],p[2],p[3],p[4])
        assert(!native_qwen4_gdn_pre_encode(s,dev,p[0],p[1],p[2],p[3],p[1]));
        for (Mock *b in d.buffers) {
            --b.length; assert(!RUN()); ++b.length;
            b.device=nil; assert(!RUN()); b.device=d;
            b.hazardTrackingMode=MTLHazardTrackingModeUntracked;
            assert(!RUN());
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
        Mock *prev=d.buffers[1], *next=d.buffers[4];
        next.gpuAddress=prev.gpuAddress+prev.length-4;
        assert(!RUN());
        next.gpuAddress+=4;
        assert(!d.starts && RUN());
        static float host[6*8192];
        prev.storageMode=next.storageMode=MTLStorageModeShared;
        prev.contents=host;
        next.contents=host+3*8192-1;
        assert(!RUN());
        next.contents=host+3*8192;
        assert(RUN() && d.starts==2 && d.ends==2 && d.dispatches==2);
        native_qwen4_gdn_pre_destroy(s);
    }
}
'''


class GDNPreTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'encoder'
            subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_gdn_pre.m', '-x', 'objective-c', '-',
                            '-o', exe], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                            '-Werror', '-c', ROOT / 'qwen4_gdn_pre.metal',
                            '-o', Path(tmp) / 'pre.air'], check=True)


if __name__ == '__main__':
    unittest.main()
