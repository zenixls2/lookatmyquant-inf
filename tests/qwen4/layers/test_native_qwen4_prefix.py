from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class Prefix(unittest.TestCase):
    def test_carry_and_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'prefix'
            subprocess.run(['clang', '-Wall', '-Werror', 'native_qwen4_prefix.c',
                            '-x', 'c', '-', '-o', exe], cwd=ROOT,
                           input=MOCK, text=True, check=True)
            subprocess.run([exe], check=True)


MOCK = r'''
#include "native_qwen4_prefix.h"
#include <assert.h>
static int hidden,hyper,inj,delta,core,moe,x,stop;
static unsigned cmd;
int native_qwen4_embed_encode(native_qwen4_embed *e,void *c,uint32_t t,void *h) {
    assert(c==&cmd && cmd==0 && h==&hidden && t==29); hidden=0; return 1;
}
int native_qwen4_hc_combine_encode(native_qwen4_hc_combine *hc,void *c,void *h,
    void *d,void *i,void *out) {
    assert(c==&cmd && h==&hyper && i==&inj && out==&hidden);
    assert(d==(inj==1?(void *)&delta:(void *)&moe));
    hidden=hyper+inj*(*(int *)d); return 1;
}
static int input(void *ctx,void *c,unsigned l,unsigned pos,void *h,void *hy,void *i) {
    assert(c==&cmd && l==cmd && pos==63 && h==&hidden && hy==&hyper && i==&inj);
    assert(hidden==(int)l*7); hyper=hidden; inj=1; return 1;
}
int native_qwen4_attention_encode(native_qwen4_token_cache *s,const native_qwen4_gdn_chain *g,
    native_qwen4_full_attention *a,void *c,unsigned pos,unsigned l,
    const native_qwen4_gdn_inputs *p,const native_qwen4_full_io *f,void *out) {
    assert(c==&cmd && l==cmd && pos==63 && out==&core);
    core=1; return !stop;
}
static int output(void *ctx,void *c,unsigned l,void *in,void *out) {
    assert(!stop && c==&cmd && l==cmd && in==&core && out==&delta);
    delta=core; return 1;
}
static int mixer(void *ctx,void *c,unsigned l,void *h,void *out,void *hy,void *i) {
    assert(c==&cmd && l==cmd && h==&hidden && out==&x && hy==&hyper && i==&inj);
    assert(hidden==(int)l*7+1); hyper=hidden; inj=2; x=hidden; return 1;
}
int main(void) {
    native_qwen4_prefix p={.position=63,.token=29,.hidden=&hidden,.hyper=&hyper,
        .inj=&inj,.core=&core,.delta=&delta,.moe_output=&moe};
    for (cmd=0;cmd<40;cmd++) {
        p.layers[cmd]=(native_qwen4_prefix_layer){.input=input,.output=output,.mixer=mixer};
        assert(!native_qwen4_prefix_encode(&p,&cmd,cmd,&moe));
        assert(native_qwen4_prefix_encode(&p,&cmd,cmd,&x));
        moe=3;
    }
    assert(native_qwen4_prefix_final(&p,&cmd) && hidden==280);
    cmd=0; stop=1;
    assert(!native_qwen4_prefix_encode(&p,&cmd,cmd,&x));
}
'''
