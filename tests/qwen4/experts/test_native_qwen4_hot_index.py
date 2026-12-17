"""Header-only checks. Set QWEN4_SPLIT_MODEL for the installed split archive."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tests.qwen4.experts.test_native_qwen4_index import record


DRIVER = r'''
#include "native_qwen4_hot_index.h"
#include <assert.h>
#include <fcntl.h>
#include <string.h>

int main(int argc,char **argv) {
    assert(argc==3);
    int installed=!strcmp(argv[2],"installed");
    unsigned layers=installed ? 40 : 1;
    native_qwen4_hot_index *s=native_qwen4_hot_index_open(argv[1],layers);
    if (!strcmp(argv[2],"reject")) { assert(!s); return 0; }
    assert(s && !native_qwen4_hot_index_layer(s,layers));
    native_qwen4_index *cold=native_qwen4_index_open(argv[1],layers);
    assert(cold);
    size_t totals[2][3]={0},hot=0;
    int fd=-1;
    for (unsigned i=0;i<layers;++i) {
        const native_qwen4_hot_layer *l=native_qwen4_hot_index_layer(s,i);
        assert(l && l->gu_s_in.bytes==2048 && l->gu_s_in.offset>=l->data_offset);
        fd=l->fd;
        assert((fcntl(fd,F_GETFL)&O_ACCMODE)==O_RDONLY);
        unsigned count=0;
        for (unsigned j=0;j<256;++j) {
            native_qwen4_expert e;
            assert(l->hot[j]+native_qwen4_index_lookup(cold,i,j,&e)==1);
            count+=l->hot[j];
        }
        assert(count==l->count);
        hot+=count;
        if (!installed) {
            assert(count==254 && !l->hot[1] && !l->hot[254]);
            assert(l->dn.disabled==64 && l->gu.disabled==0);
            assert(l->gu.hot_slot.offset==l->data_offset);
        }
        for (unsigned dn=0;dn<2;++dn) {
            const native_qwen4_hot_side *side=dn ? &l->dn : &l->gu;
            assert(side->hot_slot.bytes==1024 && side->fmt.bytes==256);
            unsigned sum=0;
            for (unsigned k=0;k<3;++k) {
                const native_qwen4_hot_format *f=&side->formats[k];
                unsigned bits=k+2;
                totals[dn][k]+=f->count;
                sum+=f->count;
                native_qwen4_packed_projection w={.rtr_bits=99};
                native_qwen4_part eid={0,99};
                assert(!native_qwen4_hot_index_slot(s,i,dn,bits,f->count,&w,&eid));
                assert(w.rtr_bits==99 && eid.bytes==99);
                for (unsigned j=0;j<f->count;++j) {
                    assert(native_qwen4_hot_index_slot(s,i,dn,bits,j,&w,&eid));
                    assert(f->codec_id==bits-1 && f->kernel_id==bits+2);
                    assert(w.rtr_bits==bits && w.codes.bytes==bits*(dn?131072:262144));
                    assert(w.codes.offset==f->weights.codes.offset+j*w.codes.bytes);
                    assert(w.scales.bytes==(dn?4096:2048) && w.s_in_bits.bytes==(dn?64:0));
                    assert(w.s_out_bits.bytes==(dn?256:128));
                    assert(eid.bytes==4 && eid.offset==f->eids.offset+4*j);
                    assert(eid.offset+4<=l->file_bytes);
                }
            }
            assert(sum==count);
        }
    }
    assert(hot+native_qwen4_index_archive(cold)->count==layers*256);
    if (installed) {
        assert(hot==1345 && totals[0][0]==966 && totals[0][1]==379 && !totals[0][2]);
        assert(totals[1][0]==745 && totals[1][1]==593 && totals[1][2]==7);
    }
    native_qwen4_index_destroy(cold);
    native_qwen4_hot_index_destroy(s);
    assert(fcntl(fd,F_GETFD)==-1);
}
'''


class HotIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / 'hot'
        subprocess.run(['clang', '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                        '-framework', 'Foundation', 'native_qwen4_index.m',
                        'native_qwen4_hot_index.m', '-x', 'c', '-', '-o', cls.exe],
                       input=DRIVER, text=True, check=True, cwd=ROOT)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / 'layer_00_packed.safetensors'
        first = record(0, 2, 2)
        stride = (first['nbytes'] + 4095) & ~4095
        cold = self.root / 'layer_00_cold.bin'
        with cold.open('wb') as f:
            f.truncate(2*stride)
        self.e = dict(hidden_size=2048, intermediate_size=512, num_experts=256,
                      hot_count=254, cold_count=2, cold_file=cold.name,
                      cold_index={'1': first, '254': record(stride, 2, 2)})
        self.h = {}
        self.size = 0

        def tensor(name, dtype, *shape):
            start = self.size
            self.size += math.prod(shape) * (int(dtype[1:]) // 8)
            self.h['exp.' + name] = dict(dtype=dtype, shape=list(shape),
                                         data_offsets=[start, self.size])

        for side, bits, rows in [('gu', 3, 1024), ('dn', 4, 2048)]:
            self.e[side+'_formats'] = {f'rtr{bits}': dict(count=254, out_rot=side == 'gu')}
            tensor(side+'.hot_slot', 'I32', 256)
            tensor(side+'.fmt', 'U8', 256)
            prefix = f'{side}.rtr{bits}.'
            tensor(prefix+'codes', 'I32', 254, rows, bits*(64 if side == 'gu' else 16))
            tensor(prefix+'eids', 'I32', 254)
            tensor(prefix+'scales', 'F16', 254, rows)
            tensor(prefix+'s_out_bits', 'U8', 254, rows//8)
            if side == 'dn':
                tensor(prefix+'s_in_bits', 'U8', 254, 64)
        tensor('gu.s_in', 'I8', 2048)

    def write(self, header=None, prefix=None):
        meta = dict(layer_idx=0, is_split=True, experts=self.e)
        (self.root/'layer_00_meta.json').write_text(json.dumps(meta))
        raw = (header or json.dumps(self.h)).encode()
        raw += b' ' * (-len(raw) % 8)
        with self.file.open('wb') as f:
            f.write((len(raw) if prefix is None else prefix).to_bytes(8, 'little'))
            f.write(raw)
            f.truncate(f.tell()+self.size)  # sparse; deliberately no slot values

    def check(self, mode='reject'):
        subprocess.run([self.exe, self.root, mode], check=True)

    def test_valid(self):
        self.write()
        self.check('valid')

    def test_malformed_tensors(self):
        original = self.h
        for name, field, value in [
            ('gu.s_in', 'dtype', 'U8'), ('dn.rtr4.eids', 'dtype', 'F32'),
            ('gu.hot_slot', 'shape', [128, 2]), ('dn.fmt', 'shape', [True, 256]),
            ('dn.rtr4.codes', 'shape', [254, 64, 2048]),
            ('gu.rtr3.scales', 'shape', [254, 1024.0]),
            ('dn.rtr4.s_in_bits', 'shape', [127, 128]),
            ('gu.rtr3.s_out_bits', 'shape', [2**63, 2**63]),
            ('gu.hot_slot', 'data_offsets', [4, 1028]),
            ('dn.fmt', 'data_offsets', [-1, 255]),
            ('gu.s_in', 'data_offsets', [self.size, self.size+2048]),
        ]:
            with self.subTest(name=name, field=field):
                self.h = copy.deepcopy(original)
                self.h['exp.'+name][field] = value
                self.write()
                self.check()
        self.h = original
        self.h['exp.gu.rtr4.codes'] = self.h.pop('exp.gu.rtr3.codes')
        self.write()
        self.check()

    def test_partition(self):
        self.e['dn_formats']['rtr4']['count'] = 253
        self.write()
        self.check()
        self.e['dn_formats']['rtr4']['count'] = 254
        self.e['cold_index']['256'] = self.e['cold_index'].pop('254')
        self.write()
        self.check()

    def test_header_bounds(self):
        for length in [0, 2**64-1, 8*1024*1024+8]:
            self.write(prefix=length)
            self.check()
        self.write(header='{"exp.gu.s_in": {},' + json.dumps(self.h)[1:])
        self.check()
        self.write()
        os.truncate(self.file, self.file.stat().st_size-1)
        self.check()

    @unittest.skipUnless(os.getenv('QWEN4_SPLIT_MODEL'), 'optional installed split checkpoint')
    def test_installed(self):
        subprocess.run([self.exe, os.environ['QWEN4_SPLIT_MODEL'], 'installed'], check=True)


if __name__ == '__main__':
    unittest.main()
