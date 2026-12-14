from pathlib import Path
import subprocess
import tempfile
import unittest


class Tail(unittest.TestCase):
    def test_chain_and_failure(self):
        mock = r'''
#include "native_qwen4_tail.h"
#include <assert.h>
static int h[20],step,stop;
#define H(i) ((void*)&h[i])
#define NEXT(k) do {assert(++step==(k) && cmd==H(19));return step!=stop;} while(0)
int native_qwen4_prefix_final(native_qwen4_prefix *p,void *cmd){NEXT(1);}
int native_qwen4_hc_mix_norm_encode(native_qwen4_hc_mix *s,void *cmd,void *x,void *w,void *y){
    assert(x==H(0) && w==H(4) && y==H(7)); NEXT(2);
}
int native_qwen4_hc_mix_dense_encode(native_qwen4_hc_mix *s,void *cmd,
    native_qwen4_hc_dense_kind kind,void *x,void *w,void *y){
    if(kind==NATIVE_QWEN4_HC_FINAL_DOWN){assert(x==H(7)&&w==H(5)&&y==H(8));NEXT(3);}
    assert(kind==NATIVE_QWEN4_HC_FINAL_UP && x==H(9)&&w==H(6)&&y==H(10));NEXT(5);
}
int native_qwen4_hc_mix_activate_encode(native_qwen4_hc_mix *s,void *cmd,void *x,void *y){
    assert(x==H(8)&&y==H(9));NEXT(4);
}
int native_qwen4_hc_mix_finish_encode(native_qwen4_hc_mix *s,void *cmd,void *x,void *w,void *y){
    assert(x==H(7)&&w==H(10)&&y==H(11));NEXT(6);
}
int native_qwen4_head_encode(void *context,void *cmd,void *x,void *y){
    assert(context==H(17)&&x==H(11)&&y==H(12));NEXT(7);
}
int native_qwen4_vocab_encode(native_qwen4_vocab *s,void *cmd,void *x,void *y,void *token){
    assert(s==H(16)&&x==H(12)&&y==H(13)&&token==H(14));NEXT(8);
}
int main(void){
    native_qwen4_prefix p={.hidden=H(0),.hyper=H(1),.inj=H(2),.moe_output=H(3)};
    native_qwen4_tail t={H(15),H(16),H(4),H(5),H(6),H(7),H(8),H(9),H(10),H(11),H(12),H(13),H(14),0,0};
    assert(!native_qwen4_tail_encode(&t,&p,H(19)));
    native_qwen4_tail_bind_head(&t,H(17));
    for(stop=0;stop<=8;stop++){
        step=0;
        assert(native_qwen4_tail_encode(&t,&p,H(19))==!stop);
        assert(step==(stop?stop:8));
    }
    t.logits=t.packed;
    assert(!native_qwen4_tail_encode(&t,&p,H(19)));
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'mock'
            subprocess.run(['clang', '-Wall', '-Werror', '-I.', 'native_qwen4_tail.c', '-x',
                            'c', '-', '-o', exe], input=mock, text=True, check=True,
                           cwd=Path(__file__).resolve().parent)
            subprocess.run([exe], check=True)
