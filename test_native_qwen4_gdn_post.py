"""Offline Metal compilation and CPU command mock only; no numerical parity claim."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_gdn_post.h"
#include <assert.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,strong) NSArray *buffers;
@property(nonatomic,strong) Mock *bf16;
@property BOOL expectBF16;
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
    if ([name isEqualToString:@"qwen4_gdn_post_bf16"]) return _bf16;
    assert([name isEqualToString:@"qwen4_gdn_post"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert((fn==self || fn==_bf16) && err);
    return fn;
}
- (id)computeCommandEncoder { ++_starts; _bound=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==(_expectBF16 ? _bf16 : self)); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bound++ && !offset && b==_buffers[i]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bound==4 && g.width==32 && t.width==128);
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
        assert(!native_qwen4_gdn_post_create(dev,"mock",NULL,0));
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=127;
        assert(!native_qwen4_gdn_post_create(dev,"mock",NULL,0));
        d.maxTotalThreadsPerThreadgroup=128;
        d.bf16=[Mock new];
        d.bf16.device=d;
        d.bf16.threadExecutionWidth=32;
        d.bf16.maxTotalThreadsPerThreadgroup=127;
        assert(!native_qwen4_gdn_post_create(dev,"mock",NULL,0));
        d.bf16.maxTotalThreadsPerThreadgroup=128;
        native_qwen4_gdn_post *s=native_qwen4_gdn_post_create(dev,"mock",NULL,0);
        assert(s);
        d.buffers=@[[Mock new],[Mock new],[Mock new],[Mock new]];
        void *p[4];
        uint64_t address=16384;
        for (unsigned i=0;i<4;++i) {
            Mock *b=d.buffers[i];
            p[i]=(__bridge void *)b;
            b.device=d;
            b.length=i==2 ? 512 : 16384;
            b.gpuAddress=address;
            address+=b.length;
            b.storageMode=MTLStorageModePrivate;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
#define RUN() native_qwen4_gdn_post_encode(s,dev,p[0],p[1],p[2],p[3])
        assert(!native_qwen4_gdn_post_encode(s,dev,p[0],p[1],p[2],p[0]));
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
        static char host[32768];
        a.storageMode=out.storageMode=MTLStorageModeShared;
        a.contents=host;
        out.contents=host+16380;
        assert(!RUN());
        out.contents=host+16384;
        assert(RUN() && d.starts==2 && d.ends==2 && d.dispatches==2);
#define RUN_BF16() native_qwen4_gdn_post_bf16_encode(s,dev,p[0],p[1],p[2],p[3])
        d.expectBF16=YES;
        out.length=8192;
        assert(!RUN());
        for (Mock *b in d.buffers) {
            --b.length; assert(!RUN_BF16()); ++b.length;
        }
        assert(RUN_BF16() && d.starts==3 && d.ends==3 && d.dispatches==3);
        native_qwen4_gdn_post_destroy(s);
    }
}
'''


class GdnPostTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'encoder'
            subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_gdn_post.m', '-x', 'objective-c', '-',
                            '-o', exe], input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                            '-Werror', '-c', ROOT / 'qwen4_gdn_post.metal',
                            '-o', Path(tmp) / 'post.air'], check=True)


if __name__ == '__main__':
    unittest.main()
