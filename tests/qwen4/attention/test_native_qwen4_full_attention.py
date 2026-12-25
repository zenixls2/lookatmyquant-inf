from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class FullAttention(unittest.TestCase):
    def test_offline(self):
        subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.1',
                        '-Wall', '-Werror', '-c', 'qwen4_full_attention.metal',
                        '-o', '/dev/null'], cwd=ROOT, check=True)

    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'test'
            subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Metal', '-framework', 'Foundation',
                            '-x', 'objective-c', '-', '-o', exe],
                           input=MOCK, text=True, cwd=ROOT, check=True)
            result = subprocess.run([exe], check=True, capture_output=True, text=True)
            events = [line for line in result.stderr.splitlines()
                      if line.startswith(('encoded ', 'NATIVE_QWEN4_'))]
            self.assertEqual(events, [
                'encoded 0', 'encoded 0',
                'encoded 1', 'NATIVE_QWEN4_GQA_TILED=1', 'encoded 1',
                'encoded 2', 'NATIVE_QWEN4_SDPA_2PASS=1', 'encoded 2',
            ])
            self.assertIn('mutually exclusive', result.stderr)


MOCK = r'''
#import "native_qwen4_full_attention.m"
#include <assert.h>
static int step,mode,failAlloc;
static unsigned pos;
static void *bound[11],*raw[11];
static void *scratch;
@interface Mock:NSObject
@property NSUInteger length;
@property id device;
@property NSString *name;
@end
@implementation Mock
-(id)newLibraryWithSource:(NSString *)src options:(id)opt error:(NSError **)err {
    assert(src && opt && !err); return self;
}
-(id)newFunctionWithName:(NSString *)name {
    Mock *f=[Mock new]; f.device=self; f.name=name; return f;
}
-(id)newComputePipelineStateWithFunction:(id)f error:(NSError **)err {
    assert(!err); return f;
}
-(NSUInteger)threadExecutionWidth { return 32; }
-(NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
-(BOOL)retainedReferences { return YES; }
-(id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts {
    assert(mode && !step && n==16*32*258*4 && opts==MTLResourceStorageModePrivate);
    if (failAlloc) return nil;
    Mock *b=[Mock new]; scratch=(__bridge void *)b; return b;
}
-(NSUInteger)status { return 0; }
-(NSUInteger)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
-(uint64_t)gpuAddress { return 0; }
-(id)computeCommandEncoder { assert(step==0); ++step; return self; }
-(void)setComputePipelineState:(Mock *)p {
    NSString *expected=step==1 ? @"q4_append" : step==5 ? @"q4_sdpa_merge" :
        mode==2 ? @"q4_sdpa_split" : mode==1 ? @"q4_gqa_tiled" : @"q4_attend";
    assert([p.name isEqualToString:expected]);
}
-(void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    assert(!o && i<10); bound[i]=(__bridge void *)b;
}
-(void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(n==4 && *(const unsigned *)p==pos && i==(step==1?10:mode?4:5));
}
-(void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(t.height==1 && t.depth==1 && g.depth==1);
    assert(g.height==((mode && step==3)?2:1));
    if (step==1) {
        assert(g.width==18 && t.width==32);
        for (int i=0;i<10;i++) assert(bound[i]==raw[i]);
    } else if (step==5) {
        assert(mode && g.width==16 && t.width==1024);
        assert(bound[0]==scratch && bound[1]==raw[0] && bound[2]==raw[10]);
    } else {
        assert(step==3 && g.width==(mode?32:16) && t.width==(mode?256:1024));
        unsigned indices[]={9,7,8,0,10};
        for (int i=0;i<(mode?3:5);i++) assert(bound[i]==raw[indices[i]]);
        if (mode) assert(bound[3]==scratch);
    }
    ++step;
}
-(void)memoryBarrierWithScope:(MTLBarrierScope)s {
    assert((step==2 || (mode && step==4)) && s==MTLBarrierScopeBuffers); ++step;
}
-(void)endEncoding {
    assert(step==(mode?6:4)); ++step;
    fprintf(stderr,"encoded %d\n",mode);
}
@end
int main(void) { @autoreleasepool {
    Mock *cmd=[Mock new], *buf[11];
    cmd.device=[Mock new];
    for (int i=0;i<11;i++) {
        buf[i]=[Mock new]; buf[i].length=2048*1024; buf[i].device=cmd.device;
        raw[i]=(__bridge void *)buf[i];
    }
    native_qwen4_full_io io;
    memcpy(&io,raw,sizeof(io));
    void *cb=(__bridge void *)cmd;
    void *dev=(__bridge void *)cmd.device;
    const char *tiled="NATIVE_QWEN4_GQA_TILED", *split="NATIVE_QWEN4_SDPA_2PASS";
    unsetenv(tiled); unsetenv(split);
    for (mode=0;mode<3;mode++) {
        if (mode==1) { setenv(tiled,"1",1); setenv(split,"true",1); }
        if (mode==2) { setenv(tiled,"10",1); setenv(split,"1",1); }
        for (int run=0;run<2;run++) {
            step=0; pos=run?2047:0;
            native_qwen4_full_attention *state=native_qwen4_full_attention_create(dev,"mock");
            assert(state);
            assert(!native_qwen4_full_attention_encode(state,cb,2048,&io));
            io.values=io.keys;
            assert(!native_qwen4_full_attention_encode(state,cb,2047,&io));
            io.values=raw[8]; --buf[8].length;
            assert(!native_qwen4_full_attention_encode(state,cb,2047,&io));
            ++buf[8].length;
            if (mode) {
                failAlloc=1;
                assert(!native_qwen4_full_attention_encode(state,cb,pos,&io));
                failAlloc=0;
            }
            assert(native_qwen4_full_attention_encode(state,cb,pos,&io));
            assert(step==(mode?7:5));
            native_qwen4_full_attention_destroy(state);
        }
    }
    setenv(tiled,"1",1);
    assert(!native_qwen4_full_attention_create(dev,"mock"));
    for (int i=0;i<11;i++) assert(buf[i].device==cmd.device);
} }
'''
