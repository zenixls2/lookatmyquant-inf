"""CPU-only attention store, packer and pipeline doubles."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#include "native_qwen4_attn_bank.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct native_qwen4_attn_store { native_qwen4_attn_view layers[40]; };
struct native_qwen4_shared_pack {
    native_qwen4_shared_pack_view view;
    const native_qwen4_attn_projection_view *projection;
};
struct native_qwen4_shared_dense { unsigned n,m,mask; };
static native_qwen4_attn_store store;
static native_qwen4_shared_pack_luts ready;
static int device,context;
static char text[100],error[100];
static unsigned count=40,packs,pipelines,calls,fail_pack,fail_compile,bad_header,missing;
static size_t remaining;
static unsigned mask(unsigned f) {
    const unsigned ids[]={0,10,11,5,6};
    assert(f && f<5);
    return 1u<<ids[f];
}
const native_qwen4_attn_view *native_qwen4_attn_store_layer(
    const native_qwen4_attn_store *s,uint32_t i) {
    assert(s==&store);
    return i<count?&s->layers[i]:NULL;
}
native_qwen4_shared_pack *native_qwen4_attn_pack_create(void *dev,
    const native_qwen4_attn_projection_view *p,const native_qwen4_shared_pack_luts *luts,
    size_t budget) {
    assert(dev==&device && luts==&ready && remaining==budget);
    if (packs+1==fail_pack) { errno=ENOMEM; return NULL; }
    if (budget<p->m) { errno=EFBIG; return NULL; }
    remaining-=p->m;
    native_qwen4_shared_pack *pack=calloc(1,sizeof(*pack));
    assert(pack);
    pack->projection=p;
    pack->view=(native_qwen4_shared_pack_view){.columns=p->n,.total_out=p->m,
        .n_mats=1,.buffer_bytes=p->m,.fid_mask=mask(p->format)};
    ++packs;
    return pack;
}
const native_qwen4_shared_pack_view *native_qwen4_shared_pack_get(
    const native_qwen4_shared_pack *p) { return &p->view; }
void native_qwen4_shared_pack_destroy(native_qwen4_shared_pack *p) {
    if (!p) return;
    assert(packs);
    --packs;
    free(p);
    errno=EFAULT;
}
static const char *source(void *ctx,uint32_t n,uint32_t m,uint32_t fid_mask) {
    assert(ctx==&context);
    if (++calls==missing) return NULL;
    snprintf(text,sizeof(text),"// qwen4_attn_v1 %u %u %u\nshader",n,m+(calls==bad_header),fid_mask);
    return text;
}
native_qwen4_shared_dense *native_qwen4_shared_dense_create(void *dev,
    const char *src,char *err,size_t bytes) {
    assert(dev==&device && src==text && err==error && bytes==sizeof(error));
    if (calls==fail_compile) { snprintf(err,bytes,"compile"); return NULL; }
    native_qwen4_shared_dense *d=malloc(sizeof(*d));
    assert(d && sscanf(src,"// qwen4_attn_v1 %u %u %u",&d->n,&d->m,&d->mask)==3);
    ++pipelines;
    return d;
}
void native_qwen4_shared_dense_destroy(native_qwen4_shared_dense *d) {
    assert(d && pipelines);
    --pipelines;
    free(d);
    errno=EFAULT;
}
static native_qwen4_attn_bank *build(size_t layers,size_t budget) {
    assert(!packs && !pipelines);
    remaining=budget;
    calls=0;
    return native_qwen4_attn_bank_create(&device,&store,layers,&ready,source,&context,
                                         budget,error,sizeof(error));
}
int main(void) {
    // Checkpoint slot order, digits are shared_format enum values.
    const char *layout[]={
        "331","041","041","4220", "041","041","041","4221",
        "041","041","001","0222", "011","001","112","0221",
        "211","211","211","1222", "212","201","212","1222",
        "202","212","002","4120", "401","011","444","4221",
        "444","001","044","4224", "044","011","041","4221"
    };
    native_qwen4_attn_projection_view *slots[40][4]={0};
    size_t total=0;
    unsigned lm5=0;
    for (unsigned i=0;i<40;++i) {
        native_qwen4_attn_view *v=&store.layers[i];
        unsigned full=v->full_attention=i%4==3;
        slots[i][0]=full?&v->q_proj:&v->in_proj_qkv;
        slots[i][1]=full?&v->k_proj:&v->in_proj_z;
        slots[i][2]=full?&v->v_proj:&v->out_proj;
        if (full) slots[i][3]=&v->o_proj;
        for (unsigned j=0;j<3+full;++j) {
            native_qwen4_attn_projection_view *p=slots[i][j];
            p->format=layout[i][j]-'0';
            p->lora_rank=(j || full)?16:0;
            p->n=j==2+full?4096:2048;
            p->m=j==2+full?2048:!j?8192:full?512:4096;
            if (p->format) total+=p->m;
            else ++lm5;
        }
    }
    native_qwen4_attn_bank *bank=build(40,total);
    assert(bank && !remaining && !*error && packs+lm5==130);
    const native_qwen4_attn_bank_stats *stats=native_qwen4_attn_bank_get_stats(bank);
    assert(stats->layers==40 && stats->projections==130 && stats->buffer_bytes==total);
    assert(stats->lm5_projections==lm5 && stats->dense_pipelines==pipelines && calls==pipelines);
    native_qwen4_shared_dense *seen[5][5]={0};
    unsigned keys=0;
    native_qwen4_attn_block b={.x=&device};
    for (unsigned i=0;i<40;++i) {
        b.layer=i;
        assert(native_qwen4_attn_bank_bind(bank,&b) && b.x==&device && b.view==&store.layers[i]);
        for (unsigned j=0;j<4;++j) {
            native_qwen4_attn_projection_view *p=slots[i][j];
            native_qwen4_attn_stage s=b.stage[j];
            if (!p || !p->format) { assert(!s.dense && !s.pack); continue; }
            assert(((const native_qwen4_shared_pack *)s.pack)->projection==p);
            assert(s.dense->n==p->n && s.dense->m==p->m && s.dense->mask==mask(p->format));
            unsigned shape=p->m==512?0:p->m/2048;
            native_qwen4_shared_dense **key=&seen[shape][p->format];
            if (!*key) { *key=s.dense; ++keys; }
            assert(*key==s.dense);
        }
    }
    assert(keys==calls);
    b.layer=40;
    assert(!native_qwen4_attn_bank_bind(bank,&b) && b.view==&store.layers[39]);
    assert(!native_qwen4_attn_bank_bind(bank,NULL));
    native_qwen4_attn_bank_destroy(bank);
    bank=build(1,SIZE_MAX);
    assert(bank && packs==3 && pipelines==3 && !native_qwen4_attn_bank_layer(bank,1));
    native_qwen4_attn_bank_destroy(bank);
    assert(!build(40,total-1) && errno==EFBIG);
    assert(!build(1,0) && errno==EFBIG);
    for (fail_pack=1;fail_pack<=130-lm5;++fail_pack)
        assert(!build(40,total) && errno==ENOMEM);
    fail_pack=0;
    for (fail_compile=1;fail_compile<=keys;++fail_compile)
        assert(!build(40,total) && errno==EIO && !strcmp(error,"compile"));
    fail_compile=0;
    missing=keys;
    assert(!build(40,total) && errno==ENOENT && *error);
    missing=0;
    bad_header=2;
    assert(!build(40,total) && errno==EINVAL && calls==2 && *error);
    bad_header=0;
    assert(!build(0,total) && errno==EINVAL);
    assert(!build(41,total) && errno==EINVAL);
    count=4;
    assert(!build(5,total) && errno==EINVAL && !calls);
    slots[3][1]->format=NATIVE_QWEN4_SHARED_LM5;
    assert(!build(4,total) && errno==ENOTSUP);
    slots[3][1]->format=NATIVE_QWEN4_SHARED_NVFP4R;
    assert(!build(4,total) && errno==ENOTSUP);
    slots[3][0]->lora_rank=0;
    assert(!build(4,total) && errno==EINVAL);
    slots[1][0]->m=4096;
    assert(!build(2,total) && errno==EINVAL);
    store.layers[0].full_attention=1;
    assert(!build(1,total) && errno==EINVAL);
    assert(!packs && !pipelines && !native_qwen4_attn_bank_get_stats(NULL));
    assert(!native_qwen4_attn_bank_layer(NULL,0));
    native_qwen4_attn_bank_destroy(NULL);
}
'''


class AttentionBankTests(unittest.TestCase):
    def test_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "bank"
            subprocess.run(["clang", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "native_qwen4_attn_bank.c", "-x", "c", "-", "-o", exe],
                           cwd=ROOT, input=MOCK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)
