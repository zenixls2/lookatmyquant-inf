"""Mock Metal objects and synthetic sparse files only."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tests.qwen4.experts.test_native_qwen4_shared_index import fixture, spans


DRIVER = r'''
#import <Metal/Metal.h>
#include <assert.h>
#include <errno.h>
#include <unistd.h>
#include "native_qwen4_shared_store.h"

static size_t live,allocations,fail_at,reads,bytes;
static BOOL bad_tracking,interrupt_once;
static int read_error;

@interface Buffer : NSObject
@property(strong) id device;
@property NSUInteger length;
@property void *contents;
@end
@implementation Buffer
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode {
    return bad_tracking ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
}
- (void)dealloc { --live; free(_contents); }
@end

@interface Device : NSObject
@property NSUInteger maxBufferLength;
@end
@implementation Device
- (Buffer *)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)options {
    assert(n && n<=_maxBufferLength);
    assert(options==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    if (++allocations==fail_at) return nil;
    Buffer *b=[Buffer new];
    b.device=self; b.length=n; b.contents=malloc(n);
    memset(b.contents,0xcd,n);
    ++live;
    return b;
}
@end

static ssize_t audited(int fd,void *dst,size_t n,off_t offset) {
    ++reads;
    if (interrupt_once) { interrupt_once=NO; errno=EINTR; return -1; }
    if (read_error && reads==5) {
        if (read_error==EIO) return 0;
        errno=read_error;
        return -1;
    }
    ssize_t got=pread(fd,dst,MIN(n,32768u),offset);
    if (got>0) bytes+=got;
    return got;
}
#define pread audited
#include "native_qwen4_shared_store.m"
#undef pread

static void match(void *buffer,int fd,native_qwen4_part p) {
    if (!p.bytes) { assert(!buffer); return; }
    Buffer *b=(__bridge Buffer *)buffer;
    assert(b.length==p.bytes);
    void *expected=malloc(p.bytes);
    assert(pread(fd,expected,p.bytes,p.offset)==(ssize_t)p.bytes);
    assert(!memcmp(expected,b.contents,p.bytes));
    free(expected);
}

static void check(const native_qwen4_shared_layer *l,const native_qwen4_shared_projection *p,
                  const native_qwen4_shared_projection_view *v) {
    assert(v->m==p->m && v->n==p->n && v->format==p->format && v->lora_rank==16);
    match(v->codes,l->fd,p->codes);
    match(v->scales,l->fd,p->scales);
    match(v->s_in,l->fd,p->s_in);
    match(v->outer,l->fd,p->outer);
    match(v->block_scales,l->fd,p->block_scales);
    match(v->s_blk,l->fd,p->s_blk);
    match(v->lut,l->luts_fd,p->lut);
    match(v->row_scale,l->steering_fd,p->row_scale);
    match(v->lora_a,l->steering_fd,p->lora_a);
    match(v->lora_b,l->steering_fd,p->lora_b);
}

int main(int argc,char **argv) {
    assert(argc==6);
    size_t packed=strtoull(argv[2],NULL,10),steering=strtoull(argv[3],NULL,10);
    size_t lut=strtoull(argv[4],NULL,10),count=strtoull(argv[5],NULL,10);
    size_t budget=packed+steering+lut;
    native_qwen4_shared_index *idx=native_qwen4_shared_index_open(argv[1],2);
    assert(idx);
    Device *device=[Device new];
    device.maxBufferLength=1048576;
    void *d=(__bridge void *)device;
    assert(!native_qwen4_shared_store_stats(NULL) && !native_qwen4_shared_store_layer(NULL,0));
    native_qwen4_shared_store_destroy(NULL);
    assert(!native_qwen4_shared_store_create(d,idx,3,budget) && errno==EINVAL);
    assert(!native_qwen4_shared_store_create(d,idx,0,budget) && errno==EINVAL);
    assert(!native_qwen4_shared_store_create(d,idx,2,budget-1) && errno==EFBIG);
    device.maxBufferLength--;
    assert(!native_qwen4_shared_store_create(d,idx,2,budget) && errno==EFBIG);
    assert(!reads && !allocations);
    device.maxBufferLength++;
    bad_tracking=YES;
    assert(!native_qwen4_shared_store_create(d,idx,2,budget) && errno==EINVAL && !live && !reads);
    bad_tracking=NO;
    fail_at=allocations+count;
    assert(!native_qwen4_shared_store_create(d,idx,2,budget) && errno==ENOMEM && !live);
    for (unsigned i=0;i<2;++i) {
        reads=0;
        read_error=i ? EBADF : EIO;
        assert(!native_qwen4_shared_store_create(d,idx,2,budget) && errno==read_error && !live);
    }
    read_error=0;
    reads=bytes=allocations=fail_at=0;
    interrupt_once=YES;
    native_qwen4_shared_store *s=native_qwen4_shared_store_create(d,idx,2,budget);
    assert(s && !native_qwen4_shared_store_layer(s,2));
    const native_qwen4_shared_stats *st=native_qwen4_shared_store_stats(s);
    assert(st->layers==2 && st->projections==6 && st->buffers==count);
    assert(st->buffer_bytes==budget && st->payload_bytes==budget && bytes==budget);
    assert(st->gate_bytes==8192 && st->packed_bytes==packed && st->steering_bytes==steering);
    assert(st->lut_bytes==lut && st->payload_preads==reads && reads>count+1);
    assert(allocations==count && live==count);
    for (unsigned i=0;i<2;++i) {
        const native_qwen4_shared_layer *l=native_qwen4_shared_index_layer(idx,i);
        const native_qwen4_shared_view *v=native_qwen4_shared_store_layer(s,i);
        check(l,&l->gate,&v->gate);
        check(l,&l->up,&v->up);
        check(l,&l->down,&v->down);
        match(v->shared_gate_w,l->steering_fd,l->shared_gate_w);
    }
    native_qwen4_shared_index_destroy(idx);
    const native_qwen4_shared_view *a=native_qwen4_shared_store_layer(s,0);
    const native_qwen4_shared_view *b=native_qwen4_shared_store_layer(s,1);
    assert(a->gate.lut==b->up.lut && !b->gate.lut && a->shared_gate_w!=b->shared_gate_w);
    assert([(__bridge Buffer *)b->shared_gate_w length]==4096 && live==count);
    native_qwen4_shared_store_destroy(s);
    assert(!live);
}
'''


class SharedStoreTest(unittest.TestCase):
    def test_preflight_residency_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            packed = steering = lut = count = 0
            for path in sorted(root.glob("*.safetensors")):
                fields = spans(path)
                total = sum(n for _, n in fields.values())
                if path.name.startswith("layer"):
                    packed += total
                elif path.name.startswith("steering"):
                    steering += total
                else:
                    lut += total
                with path.open("r+b") as f:
                    for offset, n in fields.values():
                        count += 1
                        for pos in (0, n // 2, n - 1):
                            f.seek(offset + pos)
                            f.write(bytes([(count * 7 + pos) % 255 + 1]))
            exe = root / "store"
            subprocess.run(["clang", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                            "-framework", "Foundation", "native_qwen4_shared_index.m",
                            "-x", "objective-c", "-", "-o", exe],
                           cwd=ROOT, input=DRIVER, text=True, check=True)
            subprocess.run([exe, root, *map(str, (packed, steering, lut, count))], check=True)


if __name__ == "__main__":
    unittest.main()
