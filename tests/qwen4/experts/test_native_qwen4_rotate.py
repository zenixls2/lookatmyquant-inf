"""Mock encoder and offline Metal compilation; no device or model."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT

SHADER = ROOT / 'qwen4_rotate.metal'


class RotateTest(unittest.TestCase):
    def test_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'rotate'
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_rotate.m', 'tests/qwen4/experts/test_native_qwen4_rotate.m',
                            '-o', exe], cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)

    def test_offline_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            for flags in ([], ['-DQ4_DEVICE_ROTATE=1']):
                subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math',
                                *flags, '-Werror', '-c', SHADER, '-o', Path(tmp) / 'rotate.air'],
                               check=True)

    def test_synthetic_basis(self):
        # Serialize each butterfly stage into one host lane; compare a basis
        # vector against the Sylvester parity formula, including both casts.
        shader = SHADER.read_text()
        sign = shader[shader.index('inline float'):shader.index('kernel void')]
        body = shader[shader.index('#pragma clang fp'):]
        source = r'''
#include <cassert>
#include <cmath>
using uchar=unsigned char;
using uint=unsigned;
using ulong=unsigned long;
using bfloat=__bf16;
using half=_Float16;
#define device
#define threadgroup
#define threadgroup_barrier(x)
float rsqrt(float x) { return 1.f/std::sqrt(x); }
''' + sign + r'''
void rotate(const uchar *src,const uchar *slab,uchar *dst,const ulong *offsets,
            uint mode,uint row,uint lane=0) {
''' + body.replace('+= 256', '+= 1') + r'''
int main() {
    uchar slab[272]={};
    for (uint i=16;i<272;++i) slab[i]=0x81;
    for (uint mode=0;mode<3;++mode) {
        uint n=mode==0 ? 1024 : mode==1 ? 512 : 2048;
        float x[4096]={}, y[4096]={};
        bfloat mid[1024]={}, gu[2048]={};
        half dn[1024]={};
        const uint k=13;
        if (mode==1) mid[n+k]=1; else x[n+k]=1;
        ulong offsets[]={0,16};
        const uchar *src=mode==1 ? (uchar *)mid : (uchar *)x;
        uchar *dst=mode==0 ? (uchar *)gu : mode==1 ? (uchar *)dn : (uchar *)y;
        rotate(src,slab,dst,offsets,mode,1);
        for (uint i=0;i<n;++i) {
            float sign=mode==1 ? -1.f : (i%8==0 || i%8==7 ? 1.f : -1.f);
            float expected=(__builtin_parity(i&k) ? -sign : sign)*rsqrt(n);
            if (mode==0) assert(gu[n+i]==bfloat(expected));
            if (mode==1) assert(dn[n+i]==half(expected));
            if (mode==2) assert(y[n+i]==expected);
        }
        if (mode!=1) {
            offsets[1]=~0ul;
            rotate(src,slab,dst,offsets,mode,1);
            for (uint i=0;i<n;++i)
                assert((mode==0 ? float(gu[n+i]) : y[n+i])==float(i==k));
        }
    }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'basis'
            subprocess.run(['clang++', '-std=c++17', '-fno-fast-math', '-x', 'c++',
                            '-', '-o', exe], input=source, text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)
