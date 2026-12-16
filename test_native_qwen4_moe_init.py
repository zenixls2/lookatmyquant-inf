"""Offline MoE composition: CPU buffers and mock pipeline/store owners only."""
import json
import pathlib
import struct
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
MOCK = r"""
#import <Metal/Metal.h>
#include "native_qwen4_moe_init.h"
#include <assert.h>
#include <string.h>

static unsigned live,buffers;
static int blocked,fail_stage;
@interface Mock : NSObject
@property void *contents;
@property NSUInteger length;
@end
static Mock *dev;
@implementation Mock
- (id)device { return dev; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    assert(o==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    Mock *b=[Mock new];
    b.length=n; b.contents=malloc(n); buffers++;
    return b;
}
- (void)dealloc { if (_contents) { buffers--; free(_contents); } }
@end
static void *own(void) { live++; return malloc(1); }
static void drop(void *p) { if (p) { live--; free(p); } }
#define PIPE(t) \
native_qwen4_##t *native_qwen4_##t##_create(void *d,const char *src,char *e,size_t n) { \
    assert(d && src && *src && e && n); return own(); } \
void native_qwen4_##t##_destroy(native_qwen4_##t *p) { drop(p); }
PIPE(project)
PIPE(rotate)
PIPE(swiglu)
PIPE(scatter)
PIPE(gu_input)
PIPE(reduce)
PIPE(router)
#define INDEX(t) \
native_qwen4_##t *native_qwen4_##t##_open(const char *root,size_t n) { \
    assert(root && n==40); return own(); } \
void native_qwen4_##t##_destroy(native_qwen4_##t *p) { drop(p); }
INDEX(index)
INDEX(hot_index)
native_qwen4_hot_store *native_qwen4_hot_store_create(void *d,const native_qwen4_hot_index *i,
        size_t n,size_t budget) {
    assert(d && i && n==40 && budget>=(1u<<30)); return own();
}
void native_qwen4_hot_store_destroy(native_qwen4_hot_store *s) { drop(s); }
native_qwen4_router_store *native_qwen4_router_store_create_mode(void *d,const char *root,const char *mode,
        uint64_t mask,size_t budget) {
    assert(!strcmp(mode,fail_stage?"stock":"fast"));
    assert(d && root && mask==0xffffffffffULL && budget==40*NATIVE_QWEN4_GATE_BYTES);
    return own();
}
void native_qwen4_router_store_destroy(native_qwen4_router_store *s) { drop(s); }
native_qwen4_routed_moe *native_qwen4_routed_moe_create(void *q,native_qwen4_router *r,
        const native_qwen4_index *i,const native_qwen4_hot_store *s,size_t budget,unsigned k) {
    assert(q && r && i && s && budget==(256u<<20) && k);
    return fail_stage ? NULL : own();
}
int native_qwen4_routed_moe_destroy(native_qwen4_routed_moe *s) {
    if (blocked) return 0;
    drop(s); return 1;
}
int main(int argc,char **argv) {
    @autoreleasepool {
        assert(argc==3);
        dev=[Mock new];
        void *d=(__bridge void *)dev;
        native_qwen4_project_arena arenas[2]={0};
        native_qwen4_workspace w={.batch={.hot=arenas,.cold=arenas+1}};
        char error[128];
        fail_stage=1;
        assert(!native_qwen4_moe_init_create(d,d,argv[1],argv[1],&w,error,sizeof(error)));
        assert(!live && !buffers && !w.decode.queue && !w.batch.chain && !w.decode.moe);
        assert(strstr(error,argv[2]));
        if (strcmp(argv[2],"cold stage")) return 0;
        fail_stage=0;
        native_qwen4_moe_init *s=native_qwen4_moe_init_create_mode(d,d,argv[1],argv[1],"fast",&w,error,sizeof(error));
        assert(s && !*error && w.decode.queue==d && w.decode.router && w.decode.moe);
        assert(w.batch.hot==arenas && w.batch.cold==arenas+1 && w.batch.gu_input && w.batch.reduce);
        const native_qwen4_cold_chain *c=w.batch.chain;
        assert(c && c->gu && c->dn && c->rotate && c->swiglu && c->scatter && c->groups);
        for (unsigned side=0;side<2;side++) for (unsigned i=0;i<7;i++) {
            Mock *b=(__bridge Mock *)(side ? c->dn_luts[i] : c->gu_luts[i]);
            assert(b && b.contents);
            if (i<4) continue;
            unsigned k=i-2;
            unsigned count=k==4 ? 4096 : 2*(4096u<<k);
            assert(b.length==count*2);
            const _Float16 *v=b.contents;
            for (unsigned j=0;j<count;j++) {
                unsigned state=k==4 ? j : (j&1 ? ((j/2)&4095) : ((j/2)>>k));
                assert(v[j]==(_Float16)((int)state-2048+(int)k*0.125f));
            }
        }
        blocked=1;
        assert(!native_qwen4_moe_init_destroy(s) && live && buffers && w.batch.chain==c);
        blocked=0;
        assert(native_qwen4_moe_init_destroy(s) && !live && !buffers);
        assert(!w.batch.chain && !w.decode.router && !w.decode.moe && !w.batch.reduce && !w.batch.gu_input);
    }
}
"""


class TestMoEInit(unittest.TestCase):
    def test_offline(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "mock.m").write_text(MOCK)
            binary = root / "test"
            subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-I.",
                            "native_qwen4_moe_init.m", root / "mock.m", "-framework",
                            "Foundation", "-o", binary], cwd=ROOT, check=True)
            for name in ("rotate", "swiglu", "scatter", "gu_input", "reduce", "router"):
                file = f"qwen4_{name}.metal"
                (root / file).write_bytes((ROOT / file).read_bytes())
            (root / "project_gu.metal").write_text("// qwen4_project_v1 2048 48\n")
            dn = root / "project_dn.metal"
            dn.write_text("// qwen4_project_v1 512 48\n")
            subprocess.run([binary, root, dn.name], check=True)
            dn.write_text("// qwen4_project_v1 512 112\n")
            header, payload = {}, bytearray()
            for name in ("lm4", "lm5", "lm6", "lm8", "rtr1", "rtr2", "rtr3", "rtr4"):
                k = int(name[-1])
                count = 4096 if name.startswith("rtr") else 1 << k
                start = len(payload)
                payload.extend(struct.pack(f"<{count}f", *(i - 2048 + k / 8 for i in range(count))))
                header[name] = dict(dtype="F32", shape=[count], data_offsets=[start, len(payload)])
            raw = json.dumps(header).encode()
            raw += b" " * (-len(raw) % 8)
            lut = root / "luts.safetensors"
            data = struct.pack("<Q", len(raw)) + raw + payload
            lut.write_bytes(data)
            subprocess.run([binary, root, "cold stage"], check=True)
            for bad in (data[:-1], data[:-4] + struct.pack("<f", 1e10),
                        data.replace(b'"rtr3"', b'"rtr2"')):
                lut.write_bytes(bad)
                subprocess.run([binary, root, lut.name], check=True)
