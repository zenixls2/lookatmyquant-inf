"""Exercise standalone GDN selection and state bindings without a Metal device."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_gdn_chain.h"
#include <assert.h>

static unsigned reservations;
static native_qwen4_gdn_buffers state;
int native_qwen4_gdn_cache_next(native_qwen4_gdn_cache *cache,uint64_t pos,
    unsigned layer,native_qwen4_gdn_buffers *out) {
    assert(cache && pos==4 && layer==2);
    ++reservations;
    *out=state;
    return 1;
}

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property(nonatomic,strong) NSArray *args;
@property NSUInteger maxTotalThreadsPerThreadgroup, threadExecutionWidth, length;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLStorageMode storageMode;
@property uint64_t gpuAddress;
@property NSUInteger bound, starts, ends, dispatches, fused;
@end

@implementation Mock
- (id)newLibraryWithSource:(NSString *)src options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(src.length && opts.languageVersion==MTLLanguageVersion3_1 && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    if ([name isEqualToString:@"qwen4_gdn_fused"]) ++_fused;
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder { ++_starts; _bound=0; return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bound++ && !offset);
    if (_args) assert(_args[i]==b);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    if (_args) {
        assert(_bound==13 && g.width==32 && g.height==1 && g.depth==1);
        assert(t.width==1024 && t.height==1 && t.depth==1);
    } else assert(_bound==5 || _bound==8 || _bound==4);
    ++_dispatches;
}
- (void)endEncoding { ++_ends; }
@end

int main(int argc,char **argv) {
    @autoreleasepool {
        assert(argc==2);
        int enabled=atoi(argv[1]);
        Mock *d=[Mock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=1023;
        if (enabled) {
            char msg[128]={0};
            assert(!native_qwen4_gdn_step_create(dev,"mock",msg,sizeof(msg)));
            assert(strstr(msg,"qwen4_gdn_fused"));
            d.fused=0;
        }
        d.maxTotalThreadsPerThreadgroup=1024;
        native_qwen4_gdn_step *step=native_qwen4_gdn_step_create(dev,"mock",NULL,0);
        assert(step && native_qwen4_gdn_fused_enabled(step)==enabled && d.fused==(unsigned)enabled);
        NSMutableArray *args=[NSMutableArray array];
        size_t sizes[]={32768,16384,128,128,131072,128,128,512,98304,2097152,
                        98304,2097152,8192,32768,16384,16384};
        void *b[16];
        for (unsigned i=0;i<16;++i) {
            Mock *m=[Mock new];
            [args addObject:m];
            m.length=sizes[i];
            m.gpuAddress=(i+1)*2097152;
            m.device=d;
            m.storageMode=MTLStorageModePrivate;
            m.hazardTrackingMode=MTLHazardTrackingModeTracked;
            b[i]=(__bridge void *)m;
        }
        native_qwen4_gdn_inputs p={b[0],b[1],b[2],b[3],b[4],b[5],b[6],b[7]};
        state=(native_qwen4_gdn_buffers){b[8],b[10],b[9],b[11]};
        native_qwen4_gdn_chain c={dev,native_qwen4_gdn_pre_create(dev,"mock",NULL,0),
            step,native_qwen4_gdn_post_create(dev,"mock",NULL,0),b[13],b[14]};
#define RUN() native_qwen4_gdn_chain_reserved_encode(&c,dev,&state,&p,b[12])
        if (enabled) {
            d.args=args;
            for (unsigned i=0;i<13;++i) {
                Mock *m=args[i];
                --m.length; assert(!RUN()); ++m.length;
                m.hazardTrackingMode=MTLHazardTrackingModeUntracked;
                assert(!RUN());
                m.hazardTrackingMode=MTLHazardTrackingModeTracked;
            }
            Mock *out=args[11];
            out.gpuAddress=((Mock *)args[9]).gpuAddress+4;
            assert(!RUN());
            out.gpuAddress=12*2097152;
        }
        assert(!d.starts && RUN() && !reservations);
        assert(native_qwen4_gdn_chain_bf16_encode(&c,dev,4,2,&p,b[12]));
        assert(reservations==1 && d.dispatches==(enabled ? 2u : 6u));
        d.args=nil;
        assert(native_qwen4_gdn_chain_encode(&c,dev,4,2,&p,b[15]));
        assert(reservations==2 && d.dispatches==(enabled ? 5u : 9u));
        assert(d.starts==d.ends && d.ends==d.dispatches);
        native_qwen4_gdn_pre_destroy(c.pre);
        native_qwen4_gdn_step_destroy(step);
        native_qwen4_gdn_post_destroy(c.post);
    }
}
'''


class GdnFusedTest(unittest.TestCase):
    def test_standalone(self):
        flag = "NATIVE_QWEN4_FUSED_GDN"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "fused"
            subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-DNATIVE_QWEN4_STANDALONE=1", "-framework", "Foundation",
                            "-framework", "Metal", "native_qwen4_gdn_chain.c",
                            "native_qwen4_gdn_pre.m", "native_qwen4_gdn_step.m",
                            "native_qwen4_gdn_post.m", "-x", "objective-c", "-", "-o", exe],
                           input=MOCK, text=True, cwd=ROOT, check=True)
            for value in (None, "0", "01", "true", "1"):
                with self.subTest(value=value):
                    env = os.environ.copy()
                    env.pop(flag, None)
                    if value is not None:
                        env[flag] = value
                    enabled = int(value == "1")
                    run = subprocess.run([exe, str(enabled)], env=env, text=True,
                                         stderr=subprocess.PIPE, timeout=30)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stderr.count(flag + "=1"), enabled)
