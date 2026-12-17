"""CPU-only encoding, offline Metal compilation and serialized shader math."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT

SHADER = ROOT / 'qwen4_gu_input.metal'


class GUInputTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'encoder'
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_gu_input.m', 'tests/qwen4/experts/test_native_qwen4_gu_input.m',
                            '-o', exe], cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            for flags in ([], ['-DQWEN4_SHARED_DOWN_INPUT=1']):
                subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                                *flags, '-Werror', '-c', SHADER, '-o', Path(tmp) / 'gu.air'],
                               check=True)

    def test_sparse_tokens(self):
        shader = SHADER.read_text()
        body = shader[shader.index('#pragma clang fp'):].replace('+= 256', '+= 1')
        source = r'''
#include <cassert>
#include <cmath>
using uint=unsigned;
using bfloat=__bf16;
using half=_Float16;
#define threadgroup
#define threadgroup_barrier(x)
#define ctz __builtin_ctz
float rsqrt(float x) { return 1.f/std::sqrt(x); }
void rotate(const bfloat *x,const signed char *signs,half *out,const uint *groups,
            uint row,uint lane=0) {
''' + body + r'''
int main() {
    constexpr uint n=Q4_WIDTH;
    bfloat x[4*n]={};
    signed char signs[n];
    for (auto &s: signs) s=1;
    signs[13]=-1;
    x[3*n+13]=1.5f; x[3*n+n/2]=0.25f; x[7]=2.f;
    half out[8*n]={};
    uint groups[]={0x0200,0x8503};
    rotate(x,signs,out,groups,0);
    rotate(x,signs,out,groups,1);
    for (uint i=0;i<n;++i) {
        auto h=[i](uint k) { return __builtin_parity(i&k) ? -1.f : 1.f; };
        half a=half((-1.5f*h(13)+0.25f*h(n/2))*rsqrt(n));
        assert(out[i]==a && out[2*n+i]==a && out[7*n+i]==a);
        assert(out[n+i]==half(2.f*h(7)*rsqrt(n)));
        for (uint j=3;j<7;++j) assert(out[j*n+i]==0);
    }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'math'
            for width in (2048, 512):
                subprocess.run(['clang++', '-std=c++17', f'-DQ4_WIDTH={width}', '-x', 'c++', '-', '-o', exe],
                               input=source, text=True, check=True)
                subprocess.run([exe], check=True, timeout=30)
