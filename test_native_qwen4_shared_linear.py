"""Check matrix order and scratch lifetimes without submitting GPU work."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class SharedLinear(unittest.TestCase):
    def test_fused_and_down_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"binding"
            subprocess.run(["clang", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_shared_linear.m", "-x", "objective-c", "-", "-o", exe],
                           cwd=Path(__file__).resolve().parent, input=MOCK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=10)


MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_shared_linear.h"
#include <assert.h>
@interface Dims : NSObject
@property size_t length;
@property MTLStorageMode storageMode;
@property void *contents;
@end
@implementation Dims
@end
static native_qwen4_shared_linear stage;
static unsigned calls,fail,down,single;
static char mem[32];
int native_qwen4_shared_input_encode(native_qwen4_gu_input *s,void *cb,
    unsigned width,unsigned i,void *x,void *signs,void *y) {
    assert(s==stage.rotation && cb==mem && x==mem+1 && y==stage.rotated);
    assert(i==calls && width==(down?512:2048) && signs==mem+(down?4:single?single:2+i));
    return ++calls!=fail;
}
int native_qwen4_shared_dense_encode(native_qwen4_shared_dense *s,void *cb,
    void *const inputs[13],void *y) {
    assert(cb==mem && s==stage.pipeline && y==stage.raw && calls==((down||single)?1:2));
    assert(inputs[0]==stage.rotated);
    for(unsigned i=0;i<12;++i) assert(inputs[i+1]==stage.packed[i]);
    return ++calls!=fail;
}
int main(void) {
    @autoreleasepool {
        Dims *d=[Dims new];
        uint32_t meta[16]={10,512,[8]=11,512};
        d.contents=meta; d.length=64; d.storageMode=MTLStorageModeShared;
        stage.rotation=(void *)(mem+5); stage.pipeline=(void *)(mem+6);
        stage.rotated=mem+7; stage.raw=mem+8;
        for(unsigned i=0;i<12;++i) stage.packed[i]=mem+9+i;
        stage.packed[3]=(__bridge void *)d;
        native_qwen4_shared_view v={0};
        v.gate=(native_qwen4_shared_projection_view){.format=NATIVE_QWEN4_SHARED_LM6,
            .m=512,.n=2048,.s_in=mem+2};
        v.up=v.gate; v.up.format=NATIVE_QWEN4_SHARED_LM8; v.up.s_in=mem+3;
        v.down=v.up; v.down.m=2048; v.down.n=512; v.down.s_in=mem+4;
#define RUN() native_qwen4_shared_linear_encode(&stage,mem,&v,down,mem+1)
        for(fail=0;fail<=3;fail++) {
            calls=0;
            assert(RUN()==!fail && calls==(fail?fail:3));
        }
        calls=fail=0;
        meta[8]=10; assert(!RUN() && !calls);
        meta[8]=11; v.up.format=NATIVE_QWEN4_SHARED_LM5; assert(!RUN() && !calls);
        assert(!native_qwen4_shared_single_encode(&stage,mem,&v.gate,mem+1) && !calls);
        d.length=32;
        single=2;
        assert(native_qwen4_shared_single_encode(&stage,mem,&v.gate,mem+1) && calls==2);
        calls=0; single=3; meta[0]=11;
        assert(!native_qwen4_shared_single_encode(&stage,mem,&v.up,mem+1) && !calls);
        v.up.format=NATIVE_QWEN4_SHARED_LM8;
        assert(native_qwen4_shared_single_encode(&stage,mem,&v.up,mem+1) && calls==2);
        calls=single=0; down=1; assert(!RUN() && !calls);
        d.length=32; meta[0]=11; meta[1]=2048;
        assert(RUN() && calls==2);
        calls=0; stage.rotated=stage.packed[2]; assert(!RUN() && !calls);
    }
}
'''
