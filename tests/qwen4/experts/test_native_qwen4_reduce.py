"""Host-only encoder, scalar rounding probes and offline Metal compilation."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT

SHADER = ROOT / 'qwen4_reduce.metal'


class ReduceTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'encoder'
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_reduce.m', 'tests/qwen4/experts/test_native_qwen4_reduce.m',
                            '-o', exe], cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                            '-Werror', '-c', SHADER, '-o', Path(tmp) / 'reduce.air'],
                           check=True)

    def test_scalar_rounding(self):
        # Compile the actual kernel body as scalar C++ with host BF16.
        body = SHADER.read_text().split('[[thread_position_in_grid]])', 1)[1]
        source = r'''
#include <cassert>
using uint = unsigned;
using bfloat = __bf16;
#define device
#define LAMQ_HOST_TEST
#include "lamq_moe.metalh"
void reduce(const float *routes, const float *top_w, const bfloat *gated,
            bfloat *out, uint i)
''' + body + r'''
int main() {
    static float x[32][2048], w[32];
    static bfloat sh[8192], out[8192];
    for (auto &weight : w) weight = 1;
    // Left fold yields 1; adjacent pairwise sums yield 0.
    x[0][0]=0x1p26f; x[1][0]=1; x[2][0]=-0x1p26f; x[3][0]=1;
    // BF16 tie rounds to 1 before the shared branch cancels it.
    x[8][1]=1.00390625f; sh[2049]=-1;
    // Separate product rounds to 1. Fused multiply-add gives -2^-26.
    x[16][2]=-1; x[17][2]=1+0x1p-13f; w[17]=1-0x1p-13f;
    // Last slot and last column. BF16 rounds again after adding shared.
    x[31][2047]=2; w[31]=0.5f; sh[8191]=0.01171875f;
    for (uint i=0;i<8192;++i) reduce(&x[0][0],w,sh,out,i);
    for (uint i=0;i<8192;++i)
        assert(float(out[i])==(i==0 ? 1.f : i==8191 ? 1.015625f : 0.f));
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'probe'
            subprocess.run(['clang++', '-std=c++17', '-I', ROOT, '-O2', '-fno-fast-math',
                            '-ffp-contract=off', '-x', 'c++', '-', '-o', exe],
                           input=source, text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)
