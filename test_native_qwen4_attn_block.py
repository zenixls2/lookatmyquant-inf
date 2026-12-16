"""T1 callback integration; mocked encoders, no Metal device."""
from pathlib import Path
import tempfile
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent
MOCK = r'''
#include "native_qwen4_attn_block.h"
#include <assert.h>
#include <string.h>
static native_qwen4_attn_block s;
static int handles[32];
#define H(i) (&handles[i])
static char events[64];
static unsigned length;
static void event(char c) {events[length++]=c; events[length]=0;}
static int ple(void *ctx,void *cmd,unsigned pos,void *hidden) {
    assert(cmd==H(0) && pos==15 && hidden==H(1)); event('P'); return 1;
}
int native_qwen4_hc_block_encode(void *ctx,void *cmd,unsigned layer,void *hidden,
    void *x,void *hyper,void *inj) {
    assert(cmd==H(0) && layer==s.layer && hidden==H(1) && hyper==H(2) && inj==H(3));
    assert(ctx==&s.attn ? x==s.x : ctx==&s.mlp && x==H(6));
    event(ctx==&s.attn?'H':'M'); return 1;
}
int native_qwen4_shared_input_encode(native_qwen4_gu_input *r,void *cmd,unsigned n,
    unsigned slot,void *x,void *signs,void *rot) {
    assert(cmd==H(0) && !slot && rot==s.rotated);
    assert(n==2048 ? r==s.rotation && x==s.x : n==4096 && r==s.out_rotation && x==H(4));
    event('r'); return 1;
}
int native_qwen4_shared_dense_encode(native_qwen4_shared_dense *d,void *cmd,void *const in[13],void *out) {
    assert(cmd==H(0) && in[0]==s.rotated && out==s.raw); event('D'); return 1;
}
int native_qwen4_attn_lm5_encode(native_qwen4_attn_lm5 *l,void *cmd,
    const native_qwen4_shared_projection_view *p,void *rot,void *raw) {
    assert(cmd==H(0) && raw==s.raw && rot==s.rotated && p==&s.view->in_proj_qkv);
    event('L'); return 1;
}
int native_qwen4_shared_post_encode(native_qwen4_shared_post *post,void *cmd,
    const native_qwen4_shared_projection_view *p,void *x,void *base,size_t i,
    void *dx,void *out,size_t j) {
    assert(!i && !j && base==s.raw && dx==s.dx && cmd==H(0));
    event(out==s.z?'Z':out==H(5)?'O':out==H(13)?'Q':out==H(14)?'K':out==H(15)?'V':'?');
    return 1;
}
int native_qwen4_attn_bridge_encode(native_qwen4_attn_bridge *b,void *cmd,void *x,
    void *wa,void *wb,void *raw,void *z,const native_qwen4_gdn_inputs *p) {
    assert(cmd==H(0) && raw==s.raw && z==s.z && x==s.x && p==s.linear);
    event('B'); return 1;
}
int main(void) {
    native_qwen4_gdn_inputs g={0};
    native_qwen4_full_io f={.q_gate=H(13),.k=H(14),.v=H(15),.q_norm=H(16),.k_norm=H(17)};
    for (unsigned layer=0;layer<40;layer++) {
        unsigned full=layer%4==3;
        native_qwen4_attn_view v={.full_attention=full,.q_norm=f.q_norm,.k_norm=f.k_norm};
        s=(native_qwen4_attn_block){.layer=layer,.view=&v,.x=H(7),.raw=H(8),.dx=H(9),
            .rotated=H(10),.z=H(11),.post=(void*)H(18),.rotation=(void*)H(19),
            .out_rotation=(void*)H(20),.linear=full?NULL:&g,.full=full?&f:NULL,
            .bridge=(void*)H(21),.wa=H(22),.wb=H(23)};
        native_qwen4_prefix_layer dst;
        if (layer==1) { assert(!native_qwen4_attn_block_bind(&dst,&s)); s.ple=ple; }
        native_qwen4_shared_pack_view packs[4]={0};
        native_qwen4_attn_projection_view *p[]={full?&v.q_proj:&v.in_proj_qkv,
            full?&v.k_proj:&v.in_proj_z,full?&v.v_proj:&v.out_proj,&v.o_proj};
        for(unsigned i=0;i<3+full;i++){
            int output=i==2+full;
            p[i]->n=output?4096:2048;
            p[i]->m=output?2048:!i?8192:full?512:4096;
            if (!full && !i) continue;
            p[i]->format=NATIVE_QWEN4_SHARED_LM6; p[i]->lora_rank=16;
            packs[i]=(native_qwen4_shared_pack_view){p[i]->n,1<<10,1,p[i]->m,0,{0}};
            s.stage[i].pack=&packs[i];
        }
        assert(native_qwen4_attn_block_bind(&dst,&s)); length=0;
        assert(!dst.input(&s,H(0),layer+1,15,H(1),H(2),H(3)));
        assert(dst.input(&s,H(0),layer,15,H(1),H(2),H(3)));
        assert(dst.output(&s,H(0),layer,H(4),H(5)));
        assert(dst.mixer(&s,H(0),layer,H(1),H(6),H(2),H(3)));
        assert(!strcmp(events,full?"HrDQrDKrDVrDOM":layer==1?"PHrDZrLBrDOM":"HrDZrLBrDOM"));
        packs[1].total_out++;
        assert(!dst.input(&s,H(0),layer,15,H(1),H(2),H(3)));
    }
}
'''


class Block(unittest.TestCase):
    def test_prefix_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'test'
            subprocess.run(['clang', '-Wall', '-Werror', '-I.', 'native_qwen4_attn_block.c',
                            '-x', 'c', '-', '-o', exe], input=MOCK, text=True, check=True, cwd=ROOT)
            subprocess.run([exe], check=True)
