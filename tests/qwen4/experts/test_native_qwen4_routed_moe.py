import pathlib
import subprocess
import tempfile
import unittest

from tests import ROOT


FLAGS = ["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-I."]

MOCK = r"""
#import <Metal/Metal.h>
#include "native_qwen4_routed_moe.h"
#include <assert.h>
#include <errno.h>
#include <string.h>

static uint32_t ids[8], next[8]={255,17,0,3,4,5,6,7};
static char trace[64];
static unsigned pos;
static int blocked, no_command, bad_encode, bad_submit, bad_destroy;
static MTLCommandBufferStatus result=MTLCommandBufferStatusCompleted;
static void event(char c) { trace[pos++]=c; }
static void expect(const char *s) {
    trace[pos]=0;
    assert(!strcmp(trace,s));
    pos=0;
}

@interface Mock : NSObject
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@property MTLCommandBufferStatus status;
@property uint64_t gpuAddress;
@property void *contents;
@property NSUInteger length;
@end
static Mock *queue,*command;
@implementation Mock
- (id)device { return queue; }
- (id)commandBuffer {
    event('Q');
    memset(ids,0xff,sizeof(ids));
    return command=no_command ? nil : [Mock new];
}
- (void)commit { event('C'); _status=MTLCommandBufferStatusCommitted; }
- (void)waitUntilCompleted {
    event('W');
    _status=result;
    if (result==MTLCommandBufferStatusCompleted) memcpy(ids,next,sizeof(ids));
}
@end

static Mock *buffers[48];
static void *arg(unsigned i) { return (__bridge void *)buffers[i]; }
static native_qwen4_moe_batch batch;
static native_qwen4_hot_view view;
static native_qwen4_hot_stats stats={.layers=1};
static void *tag;
const native_qwen4_hot_stats *native_qwen4_hot_store_stats(const native_qwen4_hot_store *s) {
    assert(s==tag); return &stats;
}
const native_qwen4_hot_view *native_qwen4_hot_store_layer(const native_qwen4_hot_store *s,uint32_t l) {
    assert(s==tag && !l); return &view;
}
native_qwen4_moe_submitter *native_qwen4_moe_submit_create(void *q,const native_qwen4_index *i,
        const native_qwen4_hot_store *s,size_t budget,unsigned workers) {
    assert(q==(__bridge void *)queue && i==tag && s==tag && budget==999 && workers==2);
    return tag;
}
int native_qwen4_moe_submit_stats(const native_qwen4_moe_submitter *s,native_qwen4_cold_stats *out) {
    assert(s==tag); out->hits=42; return 1;
}
int native_qwen4_moe_submit_drain(native_qwen4_moe_submitter *s) {
    assert(s==tag); event('D');
    if (blocked) { errno=EBUSY; return 0; }
    return 1;
}
int native_qwen4_moe_submit_destroy(native_qwen4_moe_submitter *s) {
    assert(s==tag); event('X');
    if (bad_destroy) { errno=EIO; return 0; }
    return 1;
}
int native_qwen4_router_encode(native_qwen4_router *s,void *cb,void *x,void *g,void *l,
                               void *p,void *i,void *w,int norm) {
    assert(s==tag && cb==(__bridge void *)command && x==arg(5) && g==arg(0) && l==arg(1));
    assert(p==arg(2) && i==arg(3) && w==arg(4) && norm==1);
    event('E'); return !bad_encode;
}
static int refuse;
static int prefix(void *ctx,void *cb,uint32_t layer,void *x) {
    assert(ctx==&bad_encode && cb==(__bridge void *)command && !layer && x==arg(5));
    assert(command.status==MTLCommandBufferStatusNotEnqueued);
    event('P'); return !refuse;
}
static int encode_shared(void *ctx,void *cb,uint32_t layer,void *x,void *shared) {
    assert(ctx==&refuse && cb==(__bridge void *)command && !layer);
    assert(command.status==MTLCommandBufferStatusNotEnqueued && ids[0]==UINT32_MAX);
    assert(x==arg(5) && shared==arg(6));
    event('S'); return !refuse;
}
int native_qwen4_moe_submit_run(native_qwen4_moe_submitter *s,uint32_t layer,
        const uint32_t *e,size_t count,size_t rows,const native_qwen4_moe_batch *b) {
    event('M');
    assert(command.status==MTLCommandBufferStatusCompleted && e!=ids && !memcmp(e,next,sizeof(ids)));
    assert(s==tag && !layer && count==8 && rows==1 && b==&batch);
    assert(b->x==arg(5) && b->shared==arg(6) && b->top_w==arg(4));
    if (bad_submit) { errno=ENOSPC; return 0; }
    return 1;
}

#ifdef NATIVE_QWEN4_STANDALONE
int q4_device_begin(native_qwen4_moe_submitter *s,uint32_t layer,void *i,
                    const native_qwen4_moe_batch *b) {
    assert(s==tag && !layer && b==&batch && i==arg(3));
    assert(command.status==MTLCommandBufferStatusCommitted && ids[0]==UINT32_MAX);
    event('H'); return !bad_submit;
}
int q4_device_finish(native_qwen4_moe_submitter *s,uint32_t layer,const uint32_t *e,
                     const native_qwen4_moe_batch *b) {
    event('F'); return native_qwen4_moe_submit_run(s,layer,e,8,1,b);
}
#endif
int main(void) {
    @autoreleasepool {
        queue=[Mock new];
        tag=&batch;
        for (unsigned i=0;i<48;++i) {
            Mock *b=buffers[i]=[Mock new];
            b.storageMode=MTLStorageModePrivate;
            b.hazardTrackingMode=MTLHazardTrackingModeTracked;
            b.gpuAddress=(i+1)*2097152;
            b.length=1048576;
        }
        Mock *ib=buffers[3];
        ib.storageMode=MTLStorageModeShared; ib.contents=ids; ib.length=32;
        native_qwen4_cold_chain chain={0};
        for (unsigned i=0;i<7;++i) {
            chain.gu_luts[i]=arg(16+i); chain.dn_luts[i]=arg(23+i);
        }
        view.gu_s_in=arg(30); view.slab=arg(31); view.slab_bytes=4096;
        native_qwen4_project_slot slots[2];
        for (unsigned i=0;i<10;++i) slots[i/5].buffers[i%5]=arg(32+i);
        native_qwen4_project_arena hot={slots,1,0},cold={slots+1,1,0};
        batch=(native_qwen4_moe_batch){.chain=&chain,.gu_input=tag,.reduce=tag,
            .hot=&hot,.cold=&cold,.top_w=arg(4),.x=arg(5),.shared=arg(6),.output=arg(7),
            .routes=arg(8),.gu_in=arg(9),.scratch={arg(10),arg(11),arg(12),arg(13),arg(14),arg(15)}};
        void *q=(__bridge void *)queue;
        assert(!native_qwen4_routed_moe_create(q,NULL,tag,tag,999,2));
        native_qwen4_routed_moe *s=native_qwen4_routed_moe_create(q,tag,tag,tag,999,2);
        assert(s);
        native_qwen4_cold_stats snapshot={0};
        assert(native_qwen4_routed_moe_stats(s,&snapshot) && snapshot.hits==42);
#define RUN() native_qwen4_routed_moe_run(s,0,&batch,arg(0),arg(1),arg(2),arg(3))
#define SHARED(fn) native_qwen4_routed_moe_run_with_shared(s,0,&batch,arg(0),arg(1),arg(2),arg(3),fn,&refuse)
        assert(RUN()); expect("DQECWM");
        assert(!SHARED(NULL) && errno==EINVAL); expect("");
        assert(SHARED(encode_shared)); expect("DQESCWM");
#define LAYER() native_qwen4_routed_moe_layer(s,0,&batch,arg(0),arg(1),arg(2),arg(3),prefix,&bad_encode,encode_shared,&refuse)
        assert(LAYER()); expect("DQPESCWM");
#ifdef NATIVE_QWEN4_STANDALONE
        setenv("NATIVE_QWEN4_DEVICE_MV","1",1);
        assert(LAYER()); expect("DQPESCHWFM");
        next[7]=256; assert(!RUN() && errno==EDOM); expect("DQECHW"); next[7]=7;
        bad_submit=1; assert(!RUN()); expect("DQECH"); bad_submit=0;
        assert(native_qwen4_routed_moe_drain(s)); expect("WD");
        setenv("NATIVE_QWEN4_GATHER_QMV","1",1);
        assert(!RUN() && errno==EINVAL); expect("D");
        unsetenv("NATIVE_QWEN4_GATHER_QMV");
        unsetenv("NATIVE_QWEN4_DEVICE_MV");
#endif
        refuse=1; assert(!LAYER() && errno==EIO); expect("DQP"); refuse=0;
        batch.x=batch.output; assert(!LAYER() && errno==EINVAL); expect("D"); batch.x=arg(5);
        bad_encode=1; assert(!SHARED(encode_shared)); expect("DQE"); bad_encode=0;
        refuse=1; assert(!SHARED(encode_shared) && errno==EIO); expect("DQES");
        assert(native_qwen4_routed_moe_drain(s)); expect("D"); refuse=0;
        for (unsigned i=0;i<42;++i) {
            if (i==6) continue;
            uint64_t addr=buffers[6].gpuAddress;
            buffers[6].gpuAddress=buffers[i].gpuAddress+4;
            assert(!SHARED(encode_shared) && errno==EINVAL); expect("D");
            buffers[6].gpuAddress=addr;
        }
        result=MTLCommandBufferStatusScheduled;
        assert(!SHARED(encode_shared) && errno==EBUSY); expect("DQESCW");
        assert(!SHARED(encode_shared) && errno==EBUSY); expect("W");
        result=MTLCommandBufferStatusCompleted;
        assert(native_qwen4_routed_moe_drain(s)); expect("WD");
        assert(RUN()); expect("DQECWM");
        ib.storageMode=MTLStorageModePrivate; assert(!RUN()); expect("D");
        ib.storageMode=MTLStorageModeShared; ib.contents=NULL; assert(!RUN()); expect("D");
        ib.contents=ids; ib.length=31; assert(!RUN()); expect("D"); ib.length=32;
        ib.hazardTrackingMode=MTLHazardTrackingModeUntracked; assert(!RUN()); expect("D");
        ib.hazardTrackingMode=MTLHazardTrackingModeTracked;
        for (unsigned i=5;i<42;++i) {
            uint64_t addr=buffers[i].gpuAddress;
            buffers[i].gpuAddress=buffers[i%5].gpuAddress+4;
            assert(!RUN() && errno==EINVAL); expect("D");
            buffers[i].gpuAddress=addr;
        }
        batch.shared=arg(4); assert(!RUN()); expect("D"); batch.shared=arg(6);
        no_command=1; assert(!RUN()); expect("DQ"); no_command=0;
        bad_encode=1; assert(!RUN()); expect("DQE"); bad_encode=0;
        next[7]=255; assert(!RUN() && errno==EDOM); expect("DQECW");
        next[7]=256; assert(!RUN() && errno==EDOM); expect("DQECW"); next[7]=7;
        result=MTLCommandBufferStatusScheduled;
        assert(!RUN() && errno==EBUSY); expect("DQECW");
        assert(!RUN()); expect("W");
        assert(!native_qwen4_routed_moe_destroy(s)); expect("W");
        result=MTLCommandBufferStatusError;
        assert(!RUN() && errno==EIO); expect("W");
        assert(!RUN() && errno==EIO); expect("DQECW");
        result=MTLCommandBufferStatusCompleted;
        bad_submit=1; assert(!RUN() && errno==ENOSPC); expect("DQECWM");
        blocked=1; assert(!RUN() && errno==EBUSY); expect("D");
        blocked=bad_submit=0; assert(RUN()); expect("DQECWM");
        bad_destroy=1; assert(!native_qwen4_routed_moe_destroy(s)); expect("DX");
        bad_destroy=0; assert(native_qwen4_routed_moe_destroy(s)); expect("DX");
    }
}
"""


class RoutedMoe(unittest.TestCase):
    def test_native_compile(self):
        subprocess.run(FLAGS + ["-fsyntax-only", "native_qwen4_routed_moe.m",
                                "native_qwen4_router.m", "native_qwen4_moe_submit.m"],
                       cwd=ROOT, check=True)

    def test_mock(self):
        self.exercise([])

    def test_device_submission_before_host_read(self):
        self.exercise(["-DNATIVE_QWEN4_STANDALONE=1"])

    def test_profile(self):
        self.exercise(["-DNATIVE_QWEN4_PROFILE=1"])

    def exercise(self, defines):
        with tempfile.TemporaryDirectory() as tmp:
            binary = pathlib.Path(tmp) / "mock"
            subprocess.run(FLAGS + defines + ["native_qwen4_routed_moe.m", "-x", "objective-c", "-",
                                    "-framework", "Foundation", "-framework", "Metal",
                                    "-o", binary], cwd=ROOT, input=MOCK, text=True, check=True)
            output = subprocess.run([binary], check=True, capture_output=True, text=True)
            lines = output.stderr.splitlines()
            if "-DNATIVE_QWEN4_PROFILE=1" not in defines:
                self.assertEqual(lines, [])
                return
            self.assertEqual(len(lines), 2)
            self.assertRegex(lines[0], r"^qwen4_t1_profile stage=router_pipeline_submit calls=11 host_ns=\d+$")
            self.assertRegex(lines[1], r"^qwen4_t1_profile stage=router_wait calls=16 host_ns=\d+$")
