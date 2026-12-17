"""CPU execution of shader arithmetic and opt-in Metal parity (--gpu)."""
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tests import ROOT
from tests.inkling.test_conv_forward import ConvForwardTests, fixture, ptr, tensor


class Config(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in
                'tokens channels kernel capacity old heads hidden residual'.split()] + [
                    ('scale', C.c_float), ('ring_rows', C.c_uint32)]


def build(directory, gpu=False):
    lib = directory/'conv.dylib'
    if gpu:
        subprocess.run(['clang', '-I', str(ROOT),'-shared','-fobjc-arc','-framework','Metal','-framework','Foundation',
                        str(ROOT/'native_conv_metal.m'),str(ROOT/'tests/inkling/test_native_conv_metal_gpu.m'),
                        '-o',str(lib)],check=True)
    else:
        # Execute scalar shader bodies and shared chunk4 arithmetic as C++.
        (directory/'metal_stdlib').write_text('namespace metal {};\nusing uint=unsigned;\n'
                                            '#define device\n#define constant const\n#define kernel\n')
        wrapper = directory/'wrapper.cpp'
        wrapper.write_text('''
#include "native_conv_metal.h"
#include <cstdlib>
#include <cstring>
static_assert(sizeof(native_conv_config)==40,"ABI");
// Include after the C header, where kernel is a legal field name.
#include "native_conv_metal.metal"
extern "C" int run_native_conv(const char *, native_conv_config config, int commit, float **p) {
    size_t sizes[NC_BUFFER_COUNT];
    if (!native_conv_sizes(&config,commit,sizes)) return 0;
    ConvConfig c;
    __builtin_memcpy(&c,&config,sizeof(c));
    const char *setting = std::getenv("NATIVE_METAL_CONV_FUSED_APPEND");
    uint fused_append = commit && setting && !std::strcmp(setting,"1");
    int mode = native_conv_project_mode(std::getenv("NATIVE_METAL_CONV_PROJECT_SIMD"));
    for (uint i=0;i<sizes[NC_DYN_TAPS]/4;++i) {
        if (mode<2) {
            native_conv_project(p[3],p[4],p[5],c,i);
            continue;
        }
        uint rows=c.heads*c.tap_count, partitions=mode==3 ? 8 : 1;
        float total=0;
        for (uint part=0;part<partitions;++part) {
            float values[32];
            for (uint lane=0;lane<32;++lane)
                values[lane]=native_conv_project_chunk4(p[3]+i/rows*c.hidden,
                    p[4]+i%rows*c.hidden,c.hidden,lane,part,partitions);
            for (uint offset=16;offset>=1;offset>>=1)
                for (uint lane=0;lane<offset;++lane)
                    values[lane]+=values[lane+offset];
            total=part ? total+values[0] : values[0];
        }
        p[5][i]=total;
    }
    // Reverse lane order on the fused path to exercise suffix writes before
    // other lanes consume their convolution inputs.
    uint count = sizes[NC_OUTPUT]/4;
    for (uint lane=0;lane<count;++lane) {
        uint i = fused_append ? count-1-lane : lane;
        native_conv_apply(p[0],p[1],p[2],p[5],p[6],p[7],c,fused_append,i);
    }
    if (commit && !fused_append)
        for (uint i=0;i<sizes[NC_INPUT]/4;++i) native_conv_append(p[0],p[1],c,i);
    return 1;
}
extern "C" int transaction_test() {
    native_conv_transaction tx[2]={};
    native_conv_config view;
    for (auto &slot:tx) slot.committed={1,6,3,7,0,0,0,0,0,0};
    if (!native_conv_group_begin(tx,2,7) || native_conv_group_begin(tx,2,1)) return 0;
    if (!native_conv_visit(tx,4,0,&view) || view.old!=0 ||
        !native_conv_stage(tx,4) || !native_conv_visit(tx,2,1,&view) || view.old!=4 ||
        native_conv_group_finish(tx,2,2) || !native_conv_stage(tx+1,4) ||
        !native_conv_group_finish(tx,2,2)) return 0;
    if (!native_conv_group_begin(tx,2,5) || !native_conv_visit(tx,5,1,&view) ||
        view.old!=2 || native_conv_visit(tx,6,1,&view) ||
        !native_conv_visit(tx,6,0,&view) || !native_conv_stage(tx,5) ||
        !native_conv_group_finish(tx,2,0)) return 0;
    return tx[0].committed.old==2 && tx[1].committed.old==2 &&
        !native_conv_group_begin(tx,2,6) && !tx[0].active;
}
''')
        subprocess.run(['clang++','-shared','-std=c++17','-ffp-contract=off','-Wno-unknown-attributes',
                        '-I',str(ROOT),'-I',str(directory),str(wrapper),'-o',str(lib)],check=True)
    library = C.CDLL(str(lib))
    library.run_native_conv.argtypes = [C.c_char_p,Config,C.c_int,C.POINTER(C.c_void_p)]
    return library


def parity(test, library):
    rng = np.random.default_rng(98)
    outputs = []
    for kernel in (1,3,8):
        x,d,w,p = fixture(kernel)
        residual = rng.normal(size=x.shape).astype(np.float32)
        for dynamic,add in ((False,False),(False,True),(True,False)):
            history = np.full((9,6),np.nan,np.float32)
            cpu = test.history(kernel)
            old = 0
            # Encode a rejected visit physically, then reuse its prefix address
            # with a shorter chunk; stale suffix bytes must never be read.
            for start,n,commit,accept in ((0,2,1,1),(2,4,0,0),(2,4,1,0),
                                          (2,3,1,1),(5,2,1,1)):
                a,b,r = x[start:start+n],d[start:start+n],residual[start:start+n]
                if commit and not accept:
                    a = a + np.float32(10)
                out = np.empty_like(a)
                taps = np.empty((n,2*kernel),np.float32)
                data = [a,history,w,b,p,taps,r,out]
                before = history.copy()
                config = Config(n,6,kernel,9,old,2 if dynamic else 0,5 if dynamic else 0,int(add))
                test.assertTrue(library.run_native_conv(str(ROOT/'native_conv_metal.metal').encode(),
                    config,commit,(C.c_void_p*8)(*(v.ctypes.data for v in data))))
                if add:
                    target = np.empty_like(a)
                    test.assertEqual(test.lib.short_conv_forward_add(C.byref(cpu),C.byref(tensor(w)),
                        ptr(a),n,accept,ptr(r),ptr(target)),0)
                else:
                    status,target = test.call(cpu,a,b,w,p,dynamic,accept)
                    test.assertEqual(status,0)
                np.testing.assert_allclose(out,target,rtol=2e-6,atol=2e-6)
                if commit:
                    before[old:old+n] = a
                if accept:
                    old += n
                np.testing.assert_array_equal(history,before)
                outputs.append(out.copy())
    return outputs


def compare_append_paths(test, library):
    with patch.dict(os.environ, {"NATIVE_METAL_CONV_FUSED_APPEND": "0"}):
        baseline = parity(test, library)
    with patch.dict(os.environ, {"NATIVE_METAL_CONV_FUSED_APPEND": "1"}):
        fused = parity(test, library)
    for a,b in zip(baseline,fused):
        np.testing.assert_array_equal(a.view(np.uint32),b.view(np.uint32))

def ring_parity(test, library):
    rng = np.random.default_rng(45)
    for dynamic in (False, True):
        width, kernel, capacity = 8, 4, 64
        histories = [np.zeros((capacity,6),np.float32),
                     np.zeros((kernel-1+width,6),np.float32)]
        w = rng.normal(size=(kernel,6)).astype(np.float32)
        p = rng.normal(size=(2*kernel,5)).astype(np.float32)
        old = 0
        for n,accepted in ((8,8),(8,0),(3,3),(8,2),(8,8),(8,8),(4,4)):
            a = rng.normal(size=(n,6)).astype(np.float32)
            b = rng.normal(size=(n,5)).astype(np.float32)
            outputs = []
            for history in histories:
                taps = np.empty((n,2*kernel),np.float32)
                out = np.empty_like(a)
                config = Config(n,6,kernel,capacity,old,2 if dynamic else 0,
                                5 if dynamic else 0,0,0,
                                len(history) if len(history)!=capacity else 0)
                data = [a,history,w,b,p,taps,a,out]
                test.assertTrue(library.run_native_conv(str(ROOT/'native_conv_metal.metal').encode(),
                    config,1,(C.c_void_p*8)(*(v.ctypes.data for v in data))))
                outputs.append(out)
            np.testing.assert_array_equal(outputs[0].view(np.uint32),outputs[1].view(np.uint32))
            old += accepted


def wide_projection(test, library):
    rng = np.random.default_rng(173)
    kernel, heads, channels = 4, 8, 1024
    for hidden in (1, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025, 2304, 2305):
        with test.subTest(hidden=hidden):
            history = np.full((12,channels),np.nan,np.float32)
            w = rng.normal(size=(kernel,channels)).astype(np.float32)
            p = (rng.normal(size=(heads*kernel,hidden))/np.sqrt(hidden)).astype(np.float32)
            old = 0
            # Reject a physical append, retry its address, then fill capacity.
            for n,commit,accept in ((1,1,1),(8,0,0),(8,1,0),(3,1,1),(8,1,1)):
                a = rng.normal(size=(n,channels)).astype(np.float32)
                b = rng.normal(size=(n,hidden)).astype(np.float32)
                taps = np.empty((n,heads*kernel),np.float32)
                out = np.empty_like(a)
                data = [a,history,w,b,p,taps,a,out]
                before = history.copy()
                config = Config(n,channels,kernel,len(history),old,heads,hidden,0)
                test.assertTrue(library.run_native_conv(str(ROOT/'native_conv_metal.metal').encode(),
                    config,commit,(C.c_void_p*8)(*(v.ctypes.data for v in data))))
                expected_taps = b.astype(np.float64) @ p.astype(np.float64).T
                np.testing.assert_allclose(taps,expected_taps,rtol=2e-5,atol=2e-5)
                live = np.concatenate((before[:old],a)).astype(np.float64)
                expected = a.astype(np.float64)
                for t in range(n):
                    for k in range(min(kernel,old+t+1)):
                        dyn = np.repeat(expected_taps[t,k::kernel],channels//heads)
                        expected[t] += live[old+t-k]*(w[k]+dyn)
                expected /= np.sqrt(2*kernel+1)
                np.testing.assert_allclose(out,expected,rtol=3e-5,atol=3e-5)
                if commit:
                    before[old:old+n] = a
                np.testing.assert_array_equal(history,before)
                if accept:
                    old += n


def reduction_order(test, library, mode):
    # Cancellation separates the descending shuffle tree from a sequential
    # lane fold, and the split partition fold from a single SIMD stripe loop.
    for positions, expected in (((0,4,64),1), ((0,128,1024),int(mode==3))):
        hidden = 1025
        a = np.ones((1,1),np.float32)
        history = np.full((1,1),np.nan,np.float32)
        w = np.zeros((1,1),np.float32)
        b = np.zeros((1,hidden),np.float32)
        p = np.ones((1,hidden),np.float32)
        b[0,list(positions)] = [1e8,1,-1e8]
        taps = np.empty((1,1),np.float32)
        out = np.empty_like(a)
        config = Config(1,1,1,1,0,1,hidden,0)
        data = [a,history,w,b,p,taps,a,out]
        test.assertTrue(library.run_native_conv(str(ROOT/'native_conv_metal.metal').encode(),
            config,0,(C.c_void_p*8)(*(v.ctypes.data for v in data))))
        test.assertEqual(taps.item(),expected)
        test.assertTrue(np.isnan(history).all())


class OfflineTest(ConvForwardTests):
    def test_native_shader(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = build(Path(tmp))
            self.assertTrue(lib.transaction_test())
            for mode in (0,2,3):
                with patch.dict(os.environ, {"NATIVE_METAL_CONV_PROJECT_SIMD": str(mode)}):
                    compare_append_paths(self,lib)
                    wide_projection(self,lib)
                    for fused in (0,1):
                        with patch.dict(os.environ, {"NATIVE_METAL_CONV_FUSED_APPEND": str(fused)}):
                            ring_parity(self,lib)
                    if mode>=2:
                        reduction_order(self,lib,mode)

    def test_encoder_dispatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = build(Path(tmp), gpu=True)
            lib.check_conv_dispatches.argtypes = [C.c_int]*4
            for fused in (0,1):
                with patch.dict(os.environ, {"NATIVE_METAL_CONV_FUSED_APPEND": str(fused)}):
                    for dynamic in (0,1):
                        for commit in (0,1):
                            for simd in (0,1,2,3):
                                self.assertTrue(lib.check_conv_dispatches(dynamic,commit,fused,simd))

    def test_native_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['xcrun','-sdk','macosx','metal','-c','-fno-fast-math',
                            str(ROOT/'native_conv_metal.metal'),'-o',str(Path(tmp)/'conv.air')],check=True)
            subprocess.run(['clang', '-I', str(ROOT),'-fobjc-arc','-fsyntax-only',str(ROOT/'native_conv_metal.m'),
                            str(ROOT/'tests/inkling/test_native_conv_metal_gpu.m')],check=True)

    def test_native_gpu(self):
        if '--gpu' not in sys.argv:
            self.skipTest('explicit --gpu required')
        with tempfile.TemporaryDirectory() as tmp:
            lib = build(Path(tmp),gpu=True)
            for simd in (0,1,2,3):
                with patch.dict(os.environ, {"NATIVE_METAL_CONV_PROJECT_SIMD": str(simd)}):
                    compare_append_paths(self,lib)
                    for fused in (0,1):
                        with patch.dict(os.environ, {"NATIVE_METAL_CONV_FUSED_APPEND": str(fused)}):
                            wide_projection(self,lib)
                            ring_parity(self,lib)
                            if simd>=2:
                                reduction_order(self,lib,simd)


if __name__ == '__main__':
    if '--gpu' in sys.argv:
        unittest.main(argv=[sys.argv[0],'OfflineTest.test_native_gpu'])
    else:
        unittest.main(argv=[sys.argv[0],*sys.argv[1:]])
