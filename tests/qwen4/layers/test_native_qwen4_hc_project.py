"""Offline HC checks. No Metal device creation or MLX."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT

METAL = ROOT / 'qwen4_hc_project.metal'


def write_tensors(path, specs):
    header, data = {}, bytearray()
    for key, dtype, shape in specs:
        start = len(data)
        size = dict(F32=4, F16=2, BF16=2, I8=1, U8=1)[dtype]
        for dim in shape:
            size *= dim
        data.extend(bytes([1 if dtype == 'I8' else 0]) * size)
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
    h = json.dumps(header).encode()
    h += b' ' * (-len(h) % 8)
    path.write_bytes(len(h).to_bytes(8, 'little') + h + data)


class HCProject(unittest.TestCase):
    def test_loader_and_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            exe = folder / 'check'
            subprocess.run(['clang', '-I', str(ROOT), '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                            'native_qwen4_hc_project.m', 'tests/qwen4/layers/test_native_qwen4_hc_project.m',
                            '-framework', 'Metal', '-framework', 'Foundation', '-o', exe],
                           cwd=ROOT, check=True)
            side = 'attn_hyper_connection'
            prefix = 'model.language_model.layers.0.' + side
            write_tensors(folder / 'steering.safetensors', [
                (prefix + '.hc_norm.weight', 'BF16', [8192]),
                (prefix + '.block_inject_weight.weight', 'BF16', [4, 8192])])
            write_tensors(folder / 'luts.safetensors', [('lm6', 'F32', [64])])
            specs, lines = [], {}
            for suffix, m, n in [('down', 256, 8192), ('up', 8192, 256)]:
                sub = side + '.input_mix_weight_' + suffix
                lines[sub] = dict(fmt='lm6', shape=[m, n], out_rot=False)
                base = 'lin.' + sub
                specs.extend([(base + '.codes', 'U8', [m, n * 6 // 8]),
                              (base + '.scales', 'F16', [m]), (base + '.s_in', 'I8', [n])])
            packed = folder / 'layer_00_packed.safetensors'
            write_tensors(packed, specs)
            (folder / 'layer_00_meta.json').write_text(json.dumps(dict(linears=lines)))
            subprocess.run([exe, folder, '1'], check=True)
            with packed.open('r+b') as f:
                f.seek(-1, 2)
                f.write(b'\0')  # invalid sign
            subprocess.run([exe, folder, '0'], check=True)
            if os.getenv('QWEN4_SPLIT_MODEL'):
                subprocess.run([exe, os.environ['QWEN4_SPLIT_MODEL'], '80'], check=True)

    def test_decode(self):
        text = METAL.read_text()
        helpers = text[text.index('inline uint hc_index'):text.index('// One SIMD')]
        cpu = r'''
#include <cassert>
#include <cmath>
#include <cstring>
using uint=unsigned;
#define device
#define constant constexpr
template<class T> T as_type(uint x) { T y; memcpy(&y,&x,4); return y; }
''' + helpers + r'''
int main() {
    for (uint fmt=4;fmt<=12;++fmt) {
        if (fmt==7 || (fmt>8 && fmt<12)) continue;
        for (uint n=256;n<=8192;n*=32) {
            const uint bits=fmt==12 ? 4 : fmt;
            uint *words=new uint[n*bits/32]();
            uint expected[8192],state=0;
            for (uint i=0;i<n;i++) {
                uint v=(i*173+31) % (1u<<bits);
                state=((state<<bits)|v)&4095;
                expected[i]=fmt==12 ? state : v;
                for (uint j=0;j<bits;j++) {
                    uint pos=(fmt==12 ? n-1-i : i)*bits+j;
                    words[pos/32]|=((v>>j)&1)<<(pos%32);
                }
            }
            for (uint i=0;i<n;i++) assert(hc_index(words,n,fmt,i)==expected[i]);
            delete[] words;
        }
    }
    for (uint i=0;i<256;i++) {
        int e=(i>>3)&15;
        float f=e ? ldexpf(1.f+(i&7)/8.f,e-7) : (i&7)/512.f;
        if ((i&127)==127) f=0;
        assert(hc_e4m3(i)==(i>=128 ? -f : f));
    }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'check'
            subprocess.run(['clang++', '-std=c++17', '-x', 'c++', '-', '-o', exe],
                           input=cpu, check=True, text=True)
            subprocess.run([exe], check=True)

    def test_offline_metal(self):
        subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.1',
                        '-fno-fast-math', '-Werror', '-c', METAL, '-o', os.devnull], check=True)
