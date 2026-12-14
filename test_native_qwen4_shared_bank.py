"""CPU-only store and packer doubles for persistent shared-bank ownership."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#include "native_qwen4_shared_bank.h"
#include <assert.h>
#include <errno.h>
#include <stdlib.h>

struct native_qwen4_shared_store {
    size_t count;
    native_qwen4_shared_view layers[40];
};
struct native_qwen4_shared_pack {
    native_qwen4_shared_pack_view view;
    const native_qwen4_shared_projection_view *first,*second;
};
static native_qwen4_shared_store store;
static native_qwen4_shared_pack_luts ready;
static int device;
static size_t live,fail_at,remaining;

const native_qwen4_shared_view *native_qwen4_shared_store_layer(
    const native_qwen4_shared_store *s,uint32_t i) {
    assert(s==&store);
    return i<s->count ? &s->layers[i] : NULL;
}
native_qwen4_shared_pack *native_qwen4_shared_pack_create(void *dev,
    const native_qwen4_shared_projection_view *const projections[],size_t count,
    const native_qwen4_shared_pack_luts *luts,size_t budget) {
    assert(dev==&device && luts==&ready && (count==1 || count==2));
    assert(budget==remaining);
    if (fail_at && live+1==fail_at) { errno=ENOMEM; return NULL; }
    size_t size=count==2?103:projections[0]->n==512?47:61;
    if (size>budget) { errno=EFBIG; return NULL; }
    remaining-=size;
    native_qwen4_shared_pack *p=calloc(1,sizeof(*p));
    assert(p);
    p->first=projections[0];
    p->second=count==2?projections[1]:NULL;
    p->view=(native_qwen4_shared_pack_view){.columns=p->first->n,.n_mats=count,
        .total_out=p->first->m*count,.buffer_bytes=size};
    ++live;
    return p;
}
const native_qwen4_shared_pack_view *native_qwen4_shared_pack_get(
    const native_qwen4_shared_pack *p) { return p?&p->view:NULL; }
void native_qwen4_shared_pack_destroy(native_qwen4_shared_pack *p) {
    if (!p) return;
    assert(live);
    --live;
    free(p);
    errno=EIO; // cleanup must preserve creation failure
}
static native_qwen4_shared_bank *build(size_t count,size_t budget) {
    assert(!live);
    remaining=budget;
    return native_qwen4_shared_bank_create(&device,&store,count,&ready,budget);
}
int main(void) {
    store.count=40;
    for (unsigned i=0;i<40;++i) {
        native_qwen4_shared_view *v=&store.layers[i];
        v->gate=(native_qwen4_shared_projection_view){
            .m=512,.n=2048,.format=NATIVE_QWEN4_SHARED_LM6,.lora_rank=16};
        v->up=v->gate;
        v->up.format=NATIVE_QWEN4_SHARED_LM8;
        v->down=(native_qwen4_shared_projection_view){
            .m=2048,.n=512,.format=NATIVE_QWEN4_SHARED_RTR4,.lora_rank=16};
    }
    store.layers[1].gate.format=NATIVE_QWEN4_SHARED_NVFP4R;
    store.layers[8].gate.format=NATIVE_QWEN4_SHARED_RTR3;
    store.layers[8].up.format=NATIVE_QWEN4_SHARED_LM5;
    const size_t total=38*150+2*108;
    native_qwen4_shared_bank *bank=build(40,total);
    assert(bank && live==80 && !remaining);
    const native_qwen4_shared_bank_stats *stats=native_qwen4_shared_bank_get_stats(bank);
    assert(stats->layers==40 && stats->buffer_bytes==total);
    for (unsigned i=0;i<40;++i) {
        const native_qwen4_shared_bank_view *v=native_qwen4_shared_bank_layer(bank,i);
        const native_qwen4_shared_view *src=&store.layers[i];
        assert(v && v==native_qwen4_shared_bank_layer(bank,i));
        assert(v->down->first==&src->down && !v->down->second);
        assert(v->gu->first==(i==1?&src->up:&src->gate));
        assert(v->gu->second==((i==1 || i==8)?NULL:&src->up));
        assert(v->mode==(i==1?NATIVE_QWEN4_SHARED_BANK_NV_GATE:
                         i==8?NATIVE_QWEN4_SHARED_BANK_LM5_UP:NATIVE_QWEN4_SHARED_BANK_FUSED));
        assert(v->gu->view.total_out==((i==1 || i==8)?512:1024));
    }
    assert(!native_qwen4_shared_bank_layer(bank,40));
    native_qwen4_shared_bank_destroy(bank);
    assert(!live);
    bank=build(1,SIZE_MAX);
    assert(bank && live==2 && !native_qwen4_shared_bank_layer(bank,1));
    assert(native_qwen4_shared_bank_get_stats(bank)->buffer_bytes==150);
    native_qwen4_shared_bank_destroy(bank);
    assert(!build(40,total-1) && errno==EFBIG && !live);
    assert(!build(1,0) && errno==EFBIG && !live);
    for (fail_at=1;fail_at<=80;++fail_at)
        assert(!build(40,total) && errno==ENOMEM && !live);
    fail_at=0;
    assert(!build(0,total) && errno==EINVAL);
    assert(!build(41,total) && errno==EINVAL);
    store.count=2;
    assert(!build(3,total) && errno==EINVAL);
    native_qwen4_shared_view *v=&store.layers[1];
    v->up.format=NATIVE_QWEN4_SHARED_LM5;
    assert(!build(2,total) && errno==ENOTSUP && !live);
    v->gate.format=NATIVE_QWEN4_SHARED_LM5;
    v->up.format=NATIVE_QWEN4_SHARED_LM8;
    assert(!build(2,total) && errno==ENOTSUP && !live);
    v->gate.format=NATIVE_QWEN4_SHARED_LM6;
    v->up.format=NATIVE_QWEN4_SHARED_NVFP4R;
    assert(!build(2,total) && errno==ENOTSUP && !live);
    v->up.format=NATIVE_QWEN4_SHARED_LM8;
    v->down.format=NATIVE_QWEN4_SHARED_LM5;
    assert(!build(2,total) && errno==ENOTSUP && !live);
    v->down=v->up;
    assert(!build(2,total) && errno==EINVAL && !live);
    assert(!native_qwen4_shared_bank_get_stats(NULL));
    assert(!native_qwen4_shared_bank_layer(NULL,0));
    native_qwen4_shared_bank_destroy(NULL);
}
'''


class SharedBankTests(unittest.TestCase):
    def test_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "bank"
            subprocess.run(["clang", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "native_qwen4_shared_bank.c", "-x", "c", "-", "-o", exe],
                           cwd=ROOT, input=MOCK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)
