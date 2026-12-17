"""Offline allocation and workspace binding tests with mock Metal objects."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tests.qwen4.layers.test_native_qwen4_hc_project import write_tensors


MOCK = r'''
#define HC_BANK_TEST
#include "tests/qwen4/layers/test_native_qwen4_hc_project.m"
#include "native_qwen4_hc_bank.h"
#include <errno.h>

int main(int argc,char **argv) {
    @autoreleasepool {
        assert(argc==2);
        HCMock *dev=[HCMock new];
        dev.device=dev;
        native_qwen4_hc_project *p=native_qwen4_hc_project_create(ptr(dev),"mock",NULL,0);
        assert(p);
        size_t n=native_qwen4_hc_bank_required_bytes(argv[1]);
        assert(n && !dev.requested);
        assert(!native_qwen4_hc_bank_create(p,argv[1],n-1));
        assert(errno==EFBIG && !dev.requested);
        dev.failAt=24;
        assert(!native_qwen4_hc_bank_create(p,argv[1],n));
        assert(!dev.live);
        dev.failAt=dev.requested=0;
        native_qwen4_hc_bank *bank=native_qwen4_hc_bank_create(p,argv[1],n);
        assert(bank && native_qwen4_hc_bank_bytes(bank)==n && dev.requested==n);
        native_qwen4_hc_project_destroy(p);
        native_qwen4_workspace *w=calloc(1,sizeof(*w));
        int scratch[5];
        w->inject_raw=&scratch[4];
        native_qwen4_hc_mix *mix=(void *)scratch;
        for (unsigned i=0;i<40;i++) {
            w->blocks[i].layer=i;
            w->blocks[i].attn=(native_qwen4_hc_block){
                .norm=scratch,.down=scratch+1,.mix_w=scratch+2,.up=scratch+3};
            w->blocks[i].mlp=w->blocks[i].attn;
        }
        w->blocks[39].mlp.up=NULL;
        assert(!native_qwen4_hc_bank_bind(bank,w,mix));
        assert(!w->blocks[0].attn.project_context && !w->blocks[39].attn.raw);
        w->blocks[39].mlp.up=scratch+3;
        assert(native_qwen4_hc_bank_bind(bank,w,mix));
        void *contexts[80];
        for (unsigned i=0;i<80;i++) {
            native_qwen4_attn_block *a=&w->blocks[i/2];
            native_qwen4_hc_block *b=i%2 ? &a->mlp : &a->attn;
            assert(b->norm==scratch && b->down==scratch+1 && b->mix_w==scratch+2 &&
                   b->up==scratch+3 && b->raw==w->inject_raw && b->mix==mix);
            assert(b->project_context && b->weight && b->inject_weight && b->down_rows==256);
            assert(b->up_project==native_qwen4_hc_project_up &&
                   b->down_project==native_qwen4_hc_project_down);
            contexts[i]=b->project_context;
            for (unsigned j=0;j<i;j++) assert(contexts[i]!=contexts[j]);
        }
        free(w);
        native_qwen4_hc_bank_destroy(bank);
        assert(!dev.live);
        printf("%zu\n",n);
    }
}
'''


class HCBank(unittest.TestCase):
    def test_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / 'check'
            (root / 'mock.m').write_text(MOCK)
            subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                            '-I.', 'native_qwen4_hc_project.m', 'native_qwen4_hc_bank.m',
                            root / 'mock.m', '-framework', 'Metal', '-framework', 'Foundation',
                            '-o', exe], cwd=ROOT, check=True)
            specs, lines, steering = [], {}, []
            for side in ['attn_hyper_connection', 'mlp_hyper_connection']:
                for i in range(40):
                    prefix = f'model.language_model.layers.{i}.{side}'
                    steering.extend([(prefix + '.hc_norm.weight', 'BF16', [8192]),
                                     (prefix + '.block_inject_weight.weight', 'BF16', [4, 8192])])
                for suffix, m, n in [('down', 256, 8192), ('up', 8192, 256)]:
                    sub = side + '.input_mix_weight_' + suffix
                    lines[sub] = dict(fmt='lm4', shape=[m, n], out_rot=False)
                    base = 'lin.' + sub
                    specs.extend([(base + '.codes', 'U8', [m, n // 2]),
                                  (base + '.scales', 'F16', [m]), (base + '.s_in', 'I8', [n])])
            write_tensors(root / 'steering.safetensors', steering)
            write_tensors(root / 'luts.safetensors', [('lm4', 'F32', [16])])
            write_tensors(root / 'weights', specs)
            for i in range(40):
                os.link(root / 'weights', root / f'layer_{i:02}_packed.safetensors')
                (root / f'layer_{i:02}_meta.json').write_text(json.dumps(dict(linears=lines)))
            subprocess.run([exe, root], check=True)
            if os.getenv('QWEN4_SPLIT_MODEL'):
                subprocess.run([exe, os.environ['QWEN4_SPLIT_MODEL']], check=True)
