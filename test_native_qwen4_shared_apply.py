"""Offline layer selection, gate/up offsets and partial-command rejection."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class ApplyTest(unittest.TestCase):
    def test_bindings(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d)/'test'
            subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-std=c11',
                            'native_qwen4_shared_apply.c', '-x', 'c', '-', '-o', exe],
                           cwd=Path(__file__).resolve().parent, check=True, input=SOURCE, text=True)
            subprocess.run([exe], check=True, timeout=10)


SOURCE = r'''
#include "native_qwen4_shared_bind.h"
#include <assert.h>
static char mem[32];
static native_qwen4_shared_pair pairs[2];
static native_qwen4_shared_view view;
static native_qwen4_shared_block block;
static int count,fail,split;
static native_qwen4_shared_pack_view gu={.columns=2048,.n_mats=2,.total_out=1024};
static native_qwen4_shared_pack_view dn={.columns=512,.n_mats=1,.total_out=2048};
static native_qwen4_shared_bank_view layers[40];
const native_qwen4_shared_bank_stats *native_qwen4_shared_bank_get_stats(
    const native_qwen4_shared_bank *bank) {
    return (const native_qwen4_shared_bank_stats *)bank;
}
const native_qwen4_shared_bank_view *native_qwen4_shared_bank_layer(
    const native_qwen4_shared_bank *bank,uint32_t i) {
    assert(bank && i<40);
    return &layers[i];
}
int native_qwen4_shared_nv_special(void *ctx,void *cb,
    const native_qwen4_shared_projection_view *p,void *x,void *raw) {
    return ctx && cb && p && x && raw;
}
int native_qwen4_shared_lm5_special(void *ctx,void *cb,
    const native_qwen4_shared_projection_view *p,void *x,void *raw) {
    return ctx && cb && p && x && raw;
}
const native_qwen4_shared_pack_view *native_qwen4_shared_pack_get(
    const native_qwen4_shared_pack *pack) {
    return (const native_qwen4_shared_pack_view *)pack;
}
const native_qwen4_shared_view *native_qwen4_shared_store_layer(
    const native_qwen4_shared_store *store,uint32_t layer) {
    assert(store==block.apply.store && layer==1);
    return &view;
}
int native_qwen4_shared_chain_encode(void *ctx,void *cb,uint32_t layer,void *x,void *shared) {
    native_qwen4_shared_chain *chain=ctx;
    assert(layer==1 && cb==mem && x==mem+1 && shared==mem+2);
    assert(chain->layers==2 && chain->shared_gate_w[layer]==mem+3);
    return chain->encode_gu(chain->project_context,cb,layer,x,mem+4) &&
           chain->encode_dn(chain->project_context,cb,layer,mem+5,mem+6);
}
int native_qwen4_shared_linear_encode(const native_qwen4_shared_linear *stage,
    void *cb,const native_qwen4_shared_view *v,int down,void *x) {
    assert(cb==mem && v==&view && count==(down?(split?4:3):0));
    assert(stage==(down?&pairs[1].down:&pairs[1].gu) && x==mem+(down?5:1));
    return ++count!=fail;
}
static int special(void *ctx,void *cb,const native_qwen4_shared_projection_view *p,
                   void *x,void *raw) {
    assert(ctx==mem+12 && cb==mem && x==mem+1 && raw==mem+7);
    assert(p==(split==1?&view.gate:&view.up) && count==(split==1?0:2));
    return ++count!=fail;
}
int native_qwen4_shared_single_encode(const native_qwen4_shared_linear *s,void *cb,
    const native_qwen4_shared_projection_view *p,void *x) {
    assert(s==&pairs[1].gu && cb==mem && x==mem+1);
    assert(p==(split==1?&view.up:&view.gate) && count==(split==1?2:0));
    return ++count!=fail;
}
int native_qwen4_shared_post_encode(native_qwen4_shared_post *post,void *cb,
    const native_qwen4_shared_projection_view *p,void *x,void *base,
    size_t bo,void *dx,void *out,size_t oo) {
    int down=count==(split?5:4),up=count==(split?3:2);
    assert(post==block.apply.post && cb==mem && dx==block.apply.dx);
    assert(p==(down?&view.down:up?&view.up:&view.gate));
    assert(base==mem+(down?8:7) && bo==(split?0:oo) && oo==(up?512:0));
    assert(x==mem+(down?5:1) && out==mem+(down?6:4));
    return ++count!=fail;
}
int main(void) {
    for(int i=1;i<13;++i) { gu.inputs[i]=mem+i; dn.inputs[i]=mem+13+i; }
    assert(!native_qwen4_shared_pair_bind(&pairs[1],(void *)&dn,(void *)&gu));
    assert(native_qwen4_shared_pair_bind(&pairs[1],(void *)&gu,(void *)&dn));
    gu.inputs[1]=mem; dn.inputs[12]=0;
    assert(!native_qwen4_shared_pair_bind(&pairs[1],(void *)&gu,(void *)&dn));
    assert(pairs[1].gu.packed[0]==mem+1 && pairs[1].down.packed[11]==mem+25);
    view.shared_gate_w=mem+3;
    pairs[1].gu.raw=mem+7; pairs[1].down.raw=mem+8;
    block.apply=(native_qwen4_shared_apply){(void *)(mem+9),pairs,2,(void *)(mem+10),mem+11};
    native_qwen4_shared_encode_fn fn=native_qwen4_shared_block_encode;
    assert(!fn(&block,mem,2,mem+1,mem+2));
    for(fail=0;fail<=5;++fail) {
        count=0;
        assert(fn(&block,mem,1,mem+1,mem+2)==!fail);
        assert(count==(fail?fail:5));
    }
    dn.inputs[12]=mem+25;
    pairs[1].special=special; pairs[1].special_context=mem+12;
    assert(!native_qwen4_shared_pair_bind(&pairs[1],(void *)&gu,(void *)&dn));
    gu.n_mats=1; gu.total_out=512;
    assert(native_qwen4_shared_pair_bind(&pairs[1],(void *)&gu,(void *)&dn));
    for(split=1;split<=2;++split) {
        view.gate.format=split==1?NATIVE_QWEN4_SHARED_NVFP4R:NATIVE_QWEN4_SHARED_LM8;
        view.up.format=split==1?NATIVE_QWEN4_SHARED_LM6:NATIVE_QWEN4_SHARED_LM5;
        for(fail=0;fail<=6;++fail) {
            count=0;
            assert(fn(&block,mem,1,mem+1,mem+2)==!fail);
            assert(count==(fail?fail:6));
        }
    }
    count=0; view.gate.format=NATIVE_QWEN4_SHARED_NVFP4R;
    assert(!fn(&block,mem,1,mem+1,mem+2) && !count);
    native_qwen4_shared_pair all[40]={0};
    native_qwen4_shared_bank_stats stats={40,0};
    native_qwen4_shared_nv_context nv={(void *)mem,mem+1};
    native_qwen4_shared_lm5_context lm={(void *)mem,mem+2};
    native_qwen4_shared_pack_view fused=gu;
    fused.n_mats=2; fused.total_out=1024;
    for(int i=0;i<40;i++) {
        layers[i].gu=(void *)((i==1||i==8)?&gu:&fused);
        layers[i].down=(void *)&dn;
    }
    layers[1].mode=NATIVE_QWEN4_SHARED_BANK_NV_GATE;
    layers[8].mode=NATIVE_QWEN4_SHARED_BANK_LM5_UP;
    assert(!native_qwen4_shared_bind(all,40,(void *)&stats,&nv,NULL));
    layers[39].down=NULL;
    assert(!native_qwen4_shared_bind(all,40,(void *)&stats,&nv,&lm));
    assert(!all[0].gu.packed[0] && !all[1].special && !all[8].special);
    layers[39].down=(void *)&dn;
    assert(native_qwen4_shared_bind(all,40,(void *)&stats,&nv,&lm));
    assert(all[1].special==native_qwen4_shared_nv_special && all[1].special_context==&nv);
    assert(all[8].special==native_qwen4_shared_lm5_special && all[8].special_context==&lm);
    assert(!all[39].special && all[39].down.packed[11]==mem+25);
}
'''
