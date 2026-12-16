"""Offline layer-8 LM5 shader build and CPU-only command recording."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
SHADER = ROOT / "qwen4_shared_lm5_t1.metal"
MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_shared_lm5.h"
#include <assert.h>

static void *bindings[7];
static unsigned rotations,starts,dispatches,ends,slot;
static size_t output_offset;
static BOOL fail_rotation,fail_encoder;

int native_qwen4_shared_input_encode(native_qwen4_gu_input *r,void *command,
    unsigned width,unsigned matrix,void *x,void *signs,void *out) {
    assert((void *)r==command && width==2048 && matrix==0);
    assert(x==bindings[5] && signs==bindings[6] && out==bindings[0]);
    ++rotations;
    return !fail_rotation;
}

@interface Fake : NSObject
@property(weak) id device;
@property NSUInteger length,threadExecutionWidth,maxTotalThreadsPerThreadgroup;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLCommandBufferStatus status;
@property uint64_t gpuAddress;
@property void *contents;
@end
@implementation Fake
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqual:@"qwen4_shared_lm5_t1"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)error {
    assert(fn==self && error);
    return self;
}
- (id)computeCommandEncoder {
    assert(rotations>starts);
    ++starts;
    slot=0;
    return fail_encoder?nil:self;
}
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    assert(slot++==i && i<5 && (__bridge void *)b==bindings[i]);
    assert(off==(i==4?output_offset*4:0));
}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    assert(slot==5 && groups.width==64 && threads.width==256);
    assert(groups.height==1 && groups.depth==1 && threads.height==1 && threads.depth==1);
    ++dispatches;
}
- (void)endEncoding { ++ends; }
@end

int main(void) {
    @autoreleasepool {
        Fake *d=[Fake new];
        d.device=d;
        d.threadExecutionWidth=32;
        d.maxTotalThreadsPerThreadgroup=256;
        void *cmd=(__bridge void *)d;
        char error[128]={0};
#define CREATE native_qwen4_shared_lm5_create(cmd,cmd,error,sizeof(error))
        unsetenv("NATIVE_QWEN4_LM5_T1");
        assert(!CREATE && strstr(error,"disabled"));
        setenv("NATIVE_QWEN4_LM5_T1","1",1);
        d.maxTotalThreadsPerThreadgroup=255;
        assert(!CREATE);
        d.maxTotalThreadsPerThreadgroup=256;
        d.threadExecutionWidth=16;
        assert(!CREATE);
        d.threadExecutionWidth=32;
        native_qwen4_shared_lm5 *s=CREATE;
        assert(s);
        size_t bytes[]={4096,655360,128,1024,2048,4096,2048};
        Fake *b[7];
        for (unsigned i=0;i<7;++i) {
            b[i]=[Fake new];
            b[i].device=d;
            b[i].length=bytes[i];
            b[i].storageMode=MTLStorageModeShared;
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
            b[i].gpuAddress=(i+1)*1048576;
            b[i].contents=(void *)(uintptr_t)b[i].gpuAddress;
            bindings[i]=(__bridge void *)b[i];
        }
        native_qwen4_shared_projection_view up={.format=NATIVE_QWEN4_SHARED_LM5,
            .m=512,.n=2048,.lora_rank=16,.codes=bindings[1],.lut=bindings[2],
            .scales=bindings[3],.s_in=bindings[6]};
#define RUN native_qwen4_shared_lm5_encode(s,cmd,&up,bindings[5],bindings[0],bindings[4],output_offset)
        up.format=NATIVE_QWEN4_SHARED_LM6; assert(!RUN);
        up.format=NATIVE_QWEN4_SHARED_LM5;
        up.m=8192; assert(!RUN); up.m=512;
        up.n=512; assert(!RUN); up.n=2048;
        up.row_scale=bindings[3]; assert(!RUN); up.row_scale=NULL;
        d.status=MTLCommandBufferStatusCommitted; assert(!RUN);
        d.status=MTLCommandBufferStatusNotEnqueued;
        for (unsigned i=0;i<7;++i) {
            b[i].length--; assert(!RUN); b[i].length++;
            b[i].device=nil; assert(!RUN); b[i].device=d;
            b[i].hazardTrackingMode=MTLHazardTrackingModeUntracked; assert(!RUN);
            b[i].hazardTrackingMode=MTLHazardTrackingModeTracked;
        }
        b[2].length=64; assert(!RUN); b[2].length=128;
        b[1].length+=16; assert(!RUN); b[1].length-=16;
        b[4].contents=b[1].contents; assert(!RUN);
        b[4].contents=(void *)(uintptr_t)b[4].gpuAddress;
        b[4].gpuAddress=b[3].gpuAddress+16; assert(!RUN);
        b[4].gpuAddress=5*1048576;
        output_offset=1; assert(!RUN);
        output_offset=512; assert(!RUN);
        assert(!rotations && !starts);
        output_offset=0;
        native_qwen4_shared_lm5_context ctx={s,bindings[0]};
        assert(!native_qwen4_shared_lm5_special(NULL,cmd,&up,bindings[5],bindings[4]));
        assert(native_qwen4_shared_lm5_special(&ctx,cmd,&up,bindings[5],bindings[4]));
        assert(rotations==1 && starts==1 && ends==1);
        b[4].length=4096; output_offset=512;
        assert(RUN && rotations==2 && starts==2 && dispatches==2 && ends==2);
        fail_rotation=YES;
        assert(!RUN && starts==2);
        fail_rotation=NO; fail_encoder=YES;
        assert(!RUN && starts==3 && dispatches==2 && ends==2);
        native_qwen4_shared_lm5_destroy(s);
        native_qwen4_shared_lm5_destroy(NULL);
    }
}
'''


class SharedLM5(unittest.TestCase):
    def test_lab_body_and_split(self):
        lab = (ROOT / "qwen4_lm5_t1.metal").read_bytes()
        self.assertEqual(hashlib.sha256(lab).hexdigest(),
                         "7ab89722bf9380276232cadeb765fc16c4050a655c28022b28fe14d5c43a7987")
        text = lab.decode()
        body = text[text.index("const uint base"):text.index("simdgroup_store(sum, activations, 8);")]
        shared = SHADER.read_text()
        self.assertIn(body.replace("tile = 0; tile < 64", "tile = split * 8; tile < split * 8 + 8"),
                      shared)
        # Pinned lamq.py: one logical split for 8192, eight for 512.
        for m, expected in ((8192, 1), (512, 8)):
            groups = m // (8 * 4)
            splits = min(2048 // 32 // 8, (160 + groups - 1) // groups)
            self.assertEqual(splits, expected)

    def test_offline_build_and_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-c", SHADER, "-o", path / "up.air"], check=True)
            subprocess.run(["xcrun", "metallib", path / "up.air", "-o", path / "up.metallib"],
                           check=True)
            subprocess.run(["clang", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                            "-framework", "Foundation", "native_qwen4_shared_lm5.m",
                            "native_qwen4_lm5.m", "-x", "objective-c", "-", "-o", path / "mock"],
                           cwd=ROOT, text=True, input=MOCK, check=True)
            subprocess.run([path / "mock"], check=True)


if __name__ == "__main__":
    unittest.main()
