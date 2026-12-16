"""CPU-only mock of shared DenseStage pipeline creation and encoding."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_shared_dense.h"
#include <assert.h>

@interface Mock : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger threadExecutionWidth, maxTotalThreadsPerThreadgroup, length;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLCommandBufferStatus status;
@property uint64_t gpuAddress;
@property void *contents;
@property void **expected;
@property unsigned builds, starts, bindings, dispatches, ends, threads;
@property BOOL failEncoder;
@end

@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(([text hasPrefix:@"// qwen4_shared_v1 "] || [text hasPrefix:@"// qwen4_attn_v1 "]) && err);
    if (@available(macOS 14.0,*)) assert(opts.languageVersion==MTLLanguageVersion3_1);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    ++_builds;
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqualToString:@"qwen4_shared"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)computeCommandEncoder {
    if (_failEncoder) return nil;
    ++_starts;
    _bindings=0;
    return self;
}
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    assert(i==_bindings++ && i<14 && !offset && (__bridge void *)b==_expected[i]);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bindings==14 && g.width==160 && t.width==_threads);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
    ++_dispatches;
}
- (void)endEncoding { ++_ends; }
@end

int main(void) {
    @autoreleasepool {
        Mock *d=[Mock new];
        d.device=d;
        d.threads=128;
        void *dev=(__bridge void *)d;
        char err[64]={0};
#define CREATE(src) native_qwen4_shared_dense_create(dev,src,err,sizeof(err))
        const char *gu="// qwen4_shared_v1 2048 2048 2\n";
        assert(!CREATE("bad") && err[0]);
        assert(!CREATE("// qwen4_shared_v1 512 2048 2\n"));
        assert(!CREATE("// qwen4_shared_v1 2048 128 1\n"));
        assert(!CREATE("// qwen4_shared_v1 2048 3072 1\n"));
        assert(!CREATE("// qwen4_shared_v1 2048 2048 2x\n"));
        assert(!CREATE("// qwen4_shared_v1 4096 2048 1\n"));
        assert(!CREATE("// qwen4_attn_v1 512 2048 2048\n"));
        assert(!CREATE("// qwen4_attn_v1 2048 4096 3072\n"));
        assert(!CREATE("// qwen4_attn_v1 4096 8192 32\n"));
        assert(!d.builds);
        d.maxTotalThreadsPerThreadgroup=128;
        d.threadExecutionWidth=16;
        assert(!CREATE(gu));
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=127;
        assert(!CREATE(gu));
        d.maxTotalThreadsPerThreadgroup=128;
        native_qwen4_shared_dense *s=CREATE(gu);
        assert(s);
        Mock *b[14];
        void *args[14];
        d.expected=args;
        uint32_t dims[]={11,512,512,0,0,0,0,0, 11,512,512,262144,512,256,512,1};
        uint32_t meta[]={1024,2,160};
        const size_t lengths[]={8192,2097152+16,2048,1024,64,2,2,2,2,2,2,2,12,4096};
        for (unsigned i=0;i<14;++i) {
            b[i]=[Mock new];
            b[i].device=d;
            b[i].length=lengths[i];
            b[i].gpuAddress=(i+1)*4194304;
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            b[i].storageMode=MTLStorageModePrivate;
            args[i]=(__bridge void *)b[i];
        }
        b[4].storageMode=b[12].storageMode=MTLStorageModeShared;
        b[4].contents=dims;
        b[12].contents=meta;
#define RUN() native_qwen4_shared_dense_encode(s,dev,args,args[13])
        for (unsigned i=0;i<14;++i) {
            void *saved=args[i];
            args[i]=NULL; assert(!RUN()); args[i]=saved;
            --b[i].length; assert(!RUN()); ++b[i].length;
            b[i].device=nil; assert(!RUN()); b[i].device=d;
            b[i].hazardTrackingMode=MTLHazardTrackingModeUntracked;
            assert(!RUN());
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
        for (unsigned i=0;i<16;++i) {
            dims[i]^=UINT32_MAX; assert(!RUN()); dims[i]^=UINT32_MAX;
        }
        for (unsigned i=0;i<3;++i) {
            ++meta[i]; assert(!RUN()); --meta[i];
        }
        b[4].storageMode=MTLStorageModePrivate; assert(!RUN());
        b[4].storageMode=MTLStorageModeShared;
        b[12].contents=NULL; assert(!RUN()); b[12].contents=meta;
        assert(!native_qwen4_shared_dense_encode(s,dev,args,args[0]));
        b[13].gpuAddress=b[1].gpuAddress+b[1].length-1; assert(!RUN());
        ++b[13].gpuAddress;
        b[13].storageMode=MTLStorageModeShared;
        b[13].contents=dims; assert(!RUN());
        b[13].storageMode=MTLStorageModePrivate;
        d.status=MTLCommandBufferStatusCommitted; assert(!RUN());
        d.status=MTLCommandBufferStatusNotEnqueued;
        d.failEncoder=YES; assert(!RUN()); d.failEncoder=NO;
        assert(!d.starts);
        for (unsigned i=6;i<=9;++i) args[i]=args[5];
        assert(RUN() && RUN() && d.builds==3);
        native_qwen4_shared_dense_destroy(s);

        s=CREATE("// qwen4_shared_v1 2048 1056 2\n");
        dims[0]=10; dims[2]=384;
        dims[8]=5; dims[10]=192; dims[11]=196608; dims[13]=64;
        b[1].length=4*(512*(384+192)+4);
        b[3].length=128;
        b[10].length=8191;
        assert(!RUN()); ++b[10].length; assert(RUN());
        native_qwen4_shared_dense_destroy(s);

        s=CREATE("// qwen4_shared_v1 512 2048 1\n");
        dims[0]=11; dims[1]=2048; dims[2]=128;
        meta[0]=2048; meta[1]=1;
        b[0].length=1024; b[1].length=1048576+16;
        b[2].length=4096; b[3].length=512; b[4].length=32;
        b[13].length=8192;
        assert(RUN());
        native_qwen4_shared_dense_destroy(s);
        s=CREATE("// qwen4_shared_v1 512 64 1\n");
        dims[0]=6; dims[2]=64;
        b[1].length=524288+16; b[3].length=1024;
        b[11].length=8191; assert(!RUN()); ++b[11].length;
        assert(RUN() && d.starts==5 && d.dispatches==5 && d.ends==5);
        native_qwen4_shared_dense_destroy(s);
        assert(!CREATE("// qwen4_attn_v1 2048 8192 64\n"));
        d.maxTotalThreadsPerThreadgroup=256;
        b[13].gpuAddress=14*4194304;
        for (unsigned m=512;m<=8192;m*=2) {
            if (m==1024) continue;
            unsigned n=m==2048?4096:2048;
            char header[64];
            snprintf(header,sizeof(header),"// qwen4_attn_v1 %u %u 64\n",n,m);
            s=CREATE(header);
            d.threads=m>=4096?256:128;
            dims[1]=meta[0]=m; dims[2]=n/8;
            b[0].length=2*n; b[1].length=m*n/2+16;
            b[2].length=2*m; b[13].length=4*m;
            assert(RUN());
            --b[13].length; assert(!RUN()); ++b[13].length;
            dims[1]=meta[0]=m/2; assert(!RUN());
            native_qwen4_shared_dense_destroy(s);
        }
    }
}
'''


class SharedDenseTests(unittest.TestCase):
    def test_mock_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "encoder"
            subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_shared_dense.m", "-x", "objective-c", "-", "-o", exe],
                           input=MOCK, text=True, cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)
