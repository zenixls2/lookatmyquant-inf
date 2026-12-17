"""Run setup against CPU mocks and compile Metal offline. No Metal device."""
from array import array
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from tests import ROOT
from tests.qwen4.attention.test_native_qwen4_gdn_index import FILE, FIELDS, fixture, key, write

KERNEL = ROOT / "qwen4_gdn_store.metal"

MOCK = r'''
#import <Metal/Metal.h>
#include "native_qwen4_gdn_store.h"
#include <assert.h>
#include <math.h>
#include <unistd.h>

static float widen(uint32_t bits) {
    float f;
    memcpy(&f,&bits,4);
    return f;
}
// CPU translation of the kernel body for mock dispatches.
KERNEL_BODY

static size_t live;
@interface Buffer : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger length;
@property void *contents;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@end
@implementation Buffer
- (void)dealloc { live-=_length; free(_contents); }
@end

@interface Mock : NSObject {
    void *args[5];
}
@property(nonatomic,weak) id device;
@property NSUInteger maxBufferLength,maxTotalThreadsPerThreadgroup,allocations,fail;
@property NSUInteger dispatches,bound,ends;
@property MTLCommandBufferStatus status;
@end
@implementation Mock
- (id)newLibraryWithSource:(NSString *)text options:(MTLCompileOptions *)opts error:(NSError **)err {
    assert(text.length && opts && err);
    if (@available(macOS 15.0,*)) assert(opts.mathMode==MTLMathModeSafe);
    return self;
}
- (id)newFunctionWithName:(NSString *)name {
    assert([name isEqual:@"qwen4_gdn_store"]);
    return self;
}
- (id)newComputePipelineStateWithFunction:(id)fn error:(NSError **)err {
    assert(fn==self && err);
    return self;
}
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts {
    assert(opts==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    if (++_allocations==_fail) return nil;
    Buffer *b=[Buffer new];
    b.length=n;
    b.device=self;
    b.storageMode=MTLStorageModeShared;
    b.hazardTrackingMode=MTLHazardTrackingModeTracked;
    b.contents=calloc(n,1);
    live+=n;
    return b;
}
- (id)computeCommandEncoder { return self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(Buffer *)b offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    const size_t lengths[]={65920,131072,128,128,512};
    assert(i==_bound++ && i<5 && !offset && b.length==lengths[i]);
    args[i]=b.contents;
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    assert(_bound==5 && g.width*t.width==8192 && t.width<=128);
    assert(g.height==1 && g.depth==1 && t.height==1 && t.depth==1);
    for (uint i=0;i<8192;++i)
        qwen4_gdn_store(args[0],args[1],args[2],args[3],args[4],i);
    _bound=0;
    ++_dispatches;
}
- (void)endEncoding { ++_ends; }
@end

static void *data(void *p,size_t n) {
    Buffer *b=(__bridge Buffer *)p;
    assert(b.length==n);
    return b.contents;
}
static float expected(unsigned i,unsigned field,unsigned j) {
    return widen((0x3e00+i+field*64+j%53)<<16);
}
int main(int argc,char **argv) {
    @autoreleasepool {
        assert(argc==3);
        native_qwen4_gdn_index *index=native_qwen4_gdn_index_open(argv[1]);
        assert(index);
        Mock *d=[Mock new];
        d.device=d;
        void *dev=(__bridge void *)d;
        const size_t budget=30*(2*131072+65920+131072+128+128+512);
        char err[128]={0};
#define CREATE(n) native_qwen4_gdn_store_create(dev,index,n,"mock",err,sizeof err)
        d.maxBufferLength=131071;
        assert(!CREATE(budget) && errno==EFBIG);
        d.maxBufferLength++;
        assert(!CREATE(budget-1) && errno==EFBIG);
        assert(!CREATE(budget) && err[0] && !d.allocations);
        d.maxTotalThreadsPerThreadgroup=128;
        d.fail=13;
        assert(!CREATE(budget) && errno==ENOMEM && !live);
        native_qwen4_gdn_store *s=CREATE(budget);
        assert(s && live==budget);
        assert(!native_qwen4_gdn_store_layer(s,0) && !native_qwen4_gdn_store_finish(s));
        assert(!native_qwen4_gdn_store_encode(s,NULL));
        assert(!native_qwen4_gdn_store_encode(s,(__bridge void *)[Mock new]));
        assert(native_qwen4_gdn_store_encode(s,dev));
        d.status=MTLCommandBufferStatusError;
        assert(!native_qwen4_gdn_store_finish(s) && !native_qwen4_gdn_store_layer(s,0));
        native_qwen4_gdn_store_destroy(s);
        assert(!live);
        d.status=MTLCommandBufferStatusNotEnqueued;
        d.dispatches=d.ends=0;
        s=CREATE(budget);
        assert(s && live==budget);
        // Validated file shortened after open must fail closed on payload EOF.
        assert(!truncate(argv[2],0));
        assert(!CREATE(budget) && errno==EIO && live==budget);
        native_qwen4_gdn_index_destroy(index);
        assert(native_qwen4_gdn_store_encode(s,dev));
        assert(!native_qwen4_gdn_store_encode(s,dev));
        assert(d.dispatches==30 && d.ends==1 && !native_qwen4_gdn_store_finish(s));
        d.status=MTLCommandBufferStatusCompleted;
        assert(native_qwen4_gdn_store_finish(s));
        assert(live==NATIVE_QWEN4_GDN_RESIDENT_BYTES);
        d.status=MTLCommandBufferStatusNotEnqueued;
        assert(!native_qwen4_gdn_store_encode(s,dev));
        for (unsigned i=0;i<=40;++i) {
            native_qwen4_attn_block block={.layer=i};
            native_qwen4_gdn_inputs in={.qkv=&block,.z=&in,.a=dev,.b=s};
            const native_qwen4_gdn_view *v=native_qwen4_gdn_store_layer(s,i);
            int ok=native_qwen4_gdn_store_bind(s,&block,&in);
            if (i==40 || i%4==3) {
                assert(!v && !ok && !block.wa && !block.linear && !in.conv);
                continue;
            }
            assert(ok && v && block.wa==v->wa && block.wb==v->wb && block.linear==&in);
            assert(in.qkv==&block && in.z==&in && in.a==dev && in.b==s);
            uint16_t *a=data(block.wa,131072), *b=data(block.wb,131072);
            for (unsigned j=0;j<65536;++j) {
                assert(widen(a[j]<<16)==expected(i,0,j));
                assert(widen(b[j]<<16)==expected(i,1,j));
            }
            float *conv=data(in.conv,131072), *decay=data(in.a_exp_neg,128);
            float *bias=data(in.dt_bias,128), *norm=data(in.norm,512);
            for (unsigned j=0;j<32768;++j)
                assert(conv[j]==expected(i,2,(j%8192)*4+j/8192));
            for (unsigned j=0;j<32;++j) {
                assert(decay[j]==-expf(expected(i,3,j)));
                assert(bias[j]==expected(i,4,j));
            }
            for (unsigned j=0;j<128;++j) assert(norm[j]==expected(i,5,j));
        }
        native_qwen4_gdn_store_destroy(s);
        assert(!live);
    }
}
'''


class GDNStoreTest(unittest.TestCase):
    def test_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors, size = fixture()
            write(root, tensors, size)
            with (root / FILE).open("r+b") as f:
                base = 8 + int.from_bytes(f.read(8), "little")
                for i in range(40):
                    if i % 4 == 3:
                        continue
                    for field, (name, _) in enumerate(FIELDS.values()):
                        start, end = tensors[key(i, name)]["data_offsets"]
                        f.seek(base + start)
                        pattern = array("H", (0x3e00+i+field*64+j for j in range(53)))
                        f.write((pattern.tobytes()*((end-start)//106+1))[:end-start])

            kernel = KERNEL.read_text().split("kernel void", 1)[1]
            kernel = re.sub(r"\[\[.*?\]\]", "", "static void" + kernel)
            kernel = kernel.replace("device ", "").replace("as_type<float>", "widen")
            kernel = kernel.replace("uint(", "(uint)(").replace("exp(", "expf(")
            exe = root / "mock"
            subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_gdn_index.m", "native_qwen4_gdn_store.m",
                            "-x", "objective-c", "-", "-o", exe],
                           input=MOCK.replace("KERNEL_BODY", kernel), text=True,
                           cwd=ROOT, check=True)
            subprocess.run([exe, root, root / FILE], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-Werror", "-c", KERNEL, "-o", Path(tmp) / "store.air"],
                           check=True)


if __name__ == "__main__":
    unittest.main()
