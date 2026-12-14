"""CPU-only integration: real bank, binding and encoders against mock Metal."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class SharedRuntimeTest(unittest.TestCase):
    def test_runtime(self):
        modules = ("runtime pack linear chain dense post gate nv lm5").split()
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "runtime"
            subprocess.run([
                "clang", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                "native_qwen4_shared_bank.c", "native_qwen4_shared_apply.c",
                "native_qwen4_swiglu.m", "native_qwen4_gu_input.m", "native_qwen4_lm5.m",
                *(f"native_qwen4_shared_{m}.m" for m in modules),
                "-framework", "Metal", "-framework", "Foundation",
                "-x", "objective-c", "-", "-o", exe,
            ], cwd=Path(__file__).resolve().parent, input=DRIVER, text=True, check=True)
            subprocess.run([exe], check=True, timeout=20)


DRIVER = r'''
#import <Metal/Metal.h>
#include "native_qwen4_shared_runtime.h"
#include <assert.h>
#include <errno.h>

static size_t live,scratch;
static unsigned allocations,fail_at,dispatches,ends,lookups;
static int bad_source;
static BOOL fail_pipeline,fail_encoder;
@interface Buffer : NSObject
@property(strong) id device;
@property NSUInteger length;
@property void *contents;
@property MTLStorageMode storageMode;
@end
@implementation Buffer
- (uint64_t)gpuAddress { return 0; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (void)dealloc {
    live-=_length;
    if (_storageMode==MTLStorageModePrivate) scratch-=_length;
    free(_contents);
}
@end

// Only the methods needed for pipeline setup and command recording exist.
@interface Mock : NSObject
@end
@implementation Mock
- (id)device { return self; }
- (NSUInteger)maxBufferLength { return 1<<24; }
- (Buffer *)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts {
    assert(opts & MTLResourceHazardTrackingModeTracked);
    if (++allocations==fail_at) return nil;
    Buffer *b=[Buffer new];
    b.device=self;
    b.length=n;
    live+=n;
    if (opts & MTLResourceStorageModePrivate) {
        b.storageMode=MTLStorageModePrivate;
        scratch+=n;
    } else b.contents=calloc(n,1);
    return b;
}
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e {
    assert(s.length && o && e);
    return self;
}
- (id)newFunctionWithName:(NSString *)name { return name; }
- (id)newComputePipelineStateWithFunction:(NSString *)name error:(NSError **)e {
    assert(e);
    return fail_pipeline && [name isEqual:@"qwen4_shared"] ? nil : self;
}
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (MTLCommandBufferStatus)status { return MTLCommandBufferStatusNotEnqueued; }
- (id)computeCommandEncoder { return fail_encoder?nil:self; }
- (void)setComputePipelineState:(id)p { assert(p==self); }
- (void)setBuffer:(Buffer *)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    assert(b.device==self && o<b.length && i<14);
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    assert(p && n && i<14);
}
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)b {
    assert(a.width && b.width && dispatches==ends);
    ++dispatches;
}
- (void)endEncoding { assert(++ends==dispatches); }
@end

static Mock *dev;
static NSMutableArray *inputs;
static void *buf(size_t n) {
    Buffer *b=[dev newBufferWithLength:n options:MTLResourceHazardTrackingModeTracked];
    [inputs addObject:b];
    return (__bridge void *)b;
}
static native_qwen4_shared_projection_view projection(unsigned bits,BOOL down) {
    unsigned m=down?2048:512,n=down?512:2048;
    native_qwen4_shared_projection_view p={
        .m=m,.n=n,.lora_rank=16,.codes=buf(131072*bits),
        .lora_a=buf(32*n),.lora_b=buf(32*m)};
    if (bits==4) {
        p.format=NATIVE_QWEN4_SHARED_NVFP4R;
        p.block_scales=buf(65536); p.outer=buf(4); p.s_blk=buf(16); p.row_scale=buf(1024);
    } else {
        p.format=bits==5?NATIVE_QWEN4_SHARED_LM5:NATIVE_QWEN4_SHARED_LM8;
        p.lut=buf(4u<<bits); p.scales=buf(m*2); p.s_in=buf(n);
    }
    return p;
}
static native_qwen4_shared_view views[3];
const native_qwen4_shared_view *native_qwen4_shared_store_layer(
    const native_qwen4_shared_store *store,uint32_t i) {
    assert((const void *)store==views);
    return i<3?&views[i]:NULL;
}
static const char *resolve(void *ctx,uint32_t columns,uint32_t mask,uint32_t count) {
    static char text[80];
    assert(ctx==views && mask==2048);
    ++lookups;
    if (bad_source==1 && columns==512) return NULL;
    snprintf(text,sizeof(text),"// qwen4_shared_v1 %u %u %u\nmock",
             columns,mask,bad_source==2?1:count);
    return text;
}
static char diagnostic[256];
static native_qwen4_shared_sources src;
static native_qwen4_shared_pack_luts luts;
static native_qwen4_shared_runtime *create(size_t layers,size_t budget) {
    allocations=lookups=0;
    return native_qwen4_shared_runtime_create((__bridge void *)dev,(void *)views,
        layers,&luts,&src,budget,diagnostic,sizeof(diagnostic));
}
int main(void) {
    @autoreleasepool {
        dev=[Mock new];
        inputs=[NSMutableArray new];
        void *device=(__bridge void *)dev,*x=buf(4096),*out=buf(4096);
        for (unsigned i=0;i<3;++i)
            views[i]=(native_qwen4_shared_view){projection(i==1?4:8,NO),
                projection(i==2?5:8,NO),projection(8,YES),buf(4096)};
        luts.lm8=buf(512);
        src=(native_qwen4_shared_sources){"input","swiglu","post","gate",NULL,NULL,resolve,views};
        size_t baseline=live;
        assert(!create(0,SIZE_MAX) && errno==EINVAL);
        assert(!create(2,SIZE_MAX) && errno==EINVAL);
        assert(!create(1,0) && errno==EFBIG && !allocations);
        native_qwen4_shared_runtime *s=create(1,SIZE_MAX);
        assert(s && lookups==2 && scratch==28736);
        native_qwen4_shared_runtime_destroy(s);
        assert(live==baseline);
        src.shared_nv="nv";
        assert(!create(3,SIZE_MAX) && errno==EINVAL);
        src.lm5_library=device;
        unsetenv("NATIVE_QWEN4_LM5_T1");
        assert(!create(3,SIZE_MAX) && errno==EIO && strstr(diagnostic,"disabled"));
        assert(live==baseline);
        setenv("NATIVE_QWEN4_LM5_T1","1",1);
        s=create(3,SIZE_MAX);
        assert(s && !diagnostic[0] && lookups==3);
        const native_qwen4_shared_runtime_stats *stats=native_qwen4_shared_runtime_get_stats(s);
        assert(stats->layers==3 && stats->dense_pipelines==3);
        assert(stats->scratch_bytes==scratch && scratch==28736+8192+4096);
        size_t budget=stats->buffer_bytes;
        assert(budget==live-baseline && stats->bank_bytes==budget-scratch);
        unsigned total=allocations;
        native_qwen4_shared_encode_fn encode=native_qwen4_shared_runtime_encode;
        assert(!encode(NULL,device,0,x,out) && !encode(s,device,3,x,out));
        assert(!encode(s,device,0,x,x) && !dispatches);
        fail_encoder=YES;
        assert(!encode(s,device,1,x,out));
        fail_encoder=NO;
        for (unsigned i=0;i<3;++i) @autoreleasepool {
            dispatches=ends=0;
            assert(encode(s,device,i,x,out));
            assert(dispatches==(i?14:13) && ends==dispatches);
        }
        assert(allocations==total && lookups==3);
        native_qwen4_shared_runtime_destroy(s);
        assert(live==baseline && !scratch);
        assert(!create(3,budget-1) && errno==EFBIG && live==baseline);
        bad_source=1;
        assert(!create(3,budget) && errno==ENOENT && diagnostic[0] && live==baseline);
        bad_source=2;
        assert(!create(3,budget) && errno==EINVAL && live==baseline);
        bad_source=0;
        fail_pipeline=YES;
        assert(!create(3,budget) && errno==EIO && live==baseline);
        fail_pipeline=NO;
        for (fail_at=total-9;fail_at<=total;++fail_at)
            assert(!create(3,budget) && errno==ENOMEM && live==baseline);
        s=create(3,budget);
        assert(s && live==baseline+budget);
        native_qwen4_shared_runtime_destroy(s);
        assert(live==baseline);
        inputs=nil;
    }
    assert(!live);
}
'''
