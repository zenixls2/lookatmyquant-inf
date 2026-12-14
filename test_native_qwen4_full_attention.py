from pathlib import Path
import subprocess
import tempfile
import unittest


class FullAttention(unittest.TestCase):
    def test_offline(self):
        subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.1',
                        '-Wall', '-Werror', '-c', 'qwen4_full_attention.metal',
                        '-o', '/dev/null'], cwd=Path(__file__).parent, check=True)

    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'test'
            subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Metal', '-framework', 'Foundation',
                            '-x', 'objective-c', '-', '-o', exe],
                           input=MOCK, text=True, cwd=Path(__file__).parent, check=True)
            subprocess.run([exe], check=True)


MOCK = r'''
#import "native_qwen4_full_attention.m"
#include <assert.h>
static int step;
static void *bound[11],*raw[11];
@interface Mock:NSObject
@property NSUInteger length;
@property id device;
@end
@implementation Mock
-(NSUInteger)status { return 0; }
-(NSUInteger)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
-(uint64_t)gpuAddress { return 0; }
-(id)computeCommandEncoder { assert(step==0); ++step; return self; }
-(void)setComputePipelineState:(id)p { assert(p); }
-(void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    assert(!o && i<10); bound[i]=(__bridge void *)b;
}
-(void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(n==4 && *(const unsigned *)p==2047 && i==(step==1?10:5));
}
-(void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    if (step==1) {
        assert(g.width==18 && t.width==32);
        for (int i=0;i<10;i++) assert(bound[i]==raw[i]);
    } else {
        assert(step==3 && g.width==16 && t.width==1024);
        unsigned indices[]={9,7,8,0,10};
        for (int i=0;i<5;i++) assert(bound[i]==raw[indices[i]]);
    }
    ++step;
}
-(void)memoryBarrierWithScope:(MTLBarrierScope)s {
    assert(step==2 && s==MTLBarrierScopeBuffers); ++step;
}
-(void)endEncoding { assert(step==4); ++step; }
@end
int main(void) { @autoreleasepool {
    Mock *cmd=[Mock new], *buf[11];
    cmd.device=[NSObject new];
    for (int i=0;i<11;i++) {
        buf[i]=[Mock new]; buf[i].length=2048*1024; buf[i].device=cmd.device;
        raw[i]=(__bridge void *)buf[i];
    }
    native_qwen4_full_attention state={(id)cmd,(id)cmd};
    native_qwen4_full_io io;
    memcpy(&io,raw,sizeof(io));
    void *cb=(__bridge void *)cmd;
    assert(!native_qwen4_full_attention_encode(&state,cb,2048,&io));
    io.values=io.keys;
    assert(!native_qwen4_full_attention_encode(&state,cb,2047,&io));
    io.values=raw[8]; --buf[8].length;
    assert(!native_qwen4_full_attention_encode(&state,cb,2047,&io));
    ++buf[8].length;
    assert(native_qwen4_full_attention_encode(&state,cb,2047,&io));
    assert(step==5);
    for (int i=0;i<11;i++) assert(buf[i].device==cmd.device);
} }
'''
