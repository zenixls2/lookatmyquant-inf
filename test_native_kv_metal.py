"""CPU/offline validation; no Metal device is created."""
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).parent


class Config(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in (
        'tokens heads kv_heads dim capacity origin old position0 window rel_extent rel_dim'.split()
    )] + [('scale', C.c_float), ('align_rows', C.c_uint32)]


def stream(q, cache_k, cache_v, tail_k, tail_v, sink, relative, weight, c):
    """CPU model of chronological loads, finite mask and online recurrence."""
    out = np.empty_like(q)
    for t in range(c.tokens):
        for h in range(c.heads):
            kh = h // (c.heads // c.kv_heads)
            maximum, total = np.float32(-np.inf), np.float32(0)
            numerator = np.zeros(c.dim, np.float32)
            for j in range(c.old + c.tokens):
                if j < c.old:
                    index = (c.origin + j) % c.capacity
                    k, v = cache_k[kh, index], cache_v[kh, index]
                else:
                    k, v = tail_k[j-c.old, kh], tail_v[j-c.old, kh]
                distance = c.old + t - j
                score = np.float32(-1e9)
                if distance >= 0 and (not c.window or distance < c.window):
                    score = np.dot(q[t, h], k.astype(np.float32)) * np.float32(c.scale)
                    if distance < c.rel_extent:
                        score += np.dot(relative[t, h], weight[distance])
                next_max = max(maximum, score)
                factor = np.exp(maximum-next_max)
                p = np.exp(score-next_max)
                numerator = numerator*factor + v.astype(np.float32)*p
                total = total*factor + p
                maximum = next_max
            final_max = max(maximum, sink[t, h])
            factor = np.exp(maximum-final_max)
            out[t, h] = numerator*factor/(np.exp(sink[t, h]-final_max)+total*factor)
    return out


class NativeKVMetalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        wrapper = tmp/'wrapper.c'
        wrapper.write_text('#include "native_kv_metal.h"\n'
                           '_Static_assert(sizeof(native_kv_config)==52,"ABI");\n'
                           'int sizes(native_kv_config *c,int commit,size_t *b) '
                           '{return native_kv_sizes(c,commit,b);}\n'
                           'native_kv_config compact(native_kv_config c) {return native_kv_compact_view(c);}\n'
                           'uint32_t splits(native_kv_config c) {return native_kv_ordered_splits(c);}\n'
                           'int compact_rows(native_kv_config c) {return native_kv_ordered_has_compact_rows(c);}\n'
                           'size_t scratch(native_kv_config c) {return native_kv_ordered_bytes(c);}\n'
                           'int group_test(void) {\n'
                           ' native_kv_transaction s[2]={0};\n'
                           ' s[0].committed=(native_kv_config){1,24,8,128,32,20,16,100,0,0,0,0,0};\n'
                           ' s[1].committed=s[0].committed;\n'
                           ' s[1].committed.capacity=20; s[1].committed.origin=0;\n'
                           ' if(native_kv_group_begin(s,2,8)||s[0].active||s[1].active) return 1;\n'
                           ' s[1].committed.capacity=32;\n'
                           ' if(!native_kv_group_begin(s,2,8)||!native_kv_stage(&s[0],8)) return 2;\n'
                           ' if(native_kv_group_finish(s,2,3)||s[0].committed.old!=16) return 3;\n'
                           ' if(!native_kv_stage(&s[1],8)||!native_kv_group_finish(s,2,3)) return 4;\n'
                           ' if(s[0].committed.old!=19||s[1].committed.position0!=103) return 5;\n'
                           ' if(!native_kv_group_begin(s,2,8)||!native_kv_stage(&s[0],8)) return 6;\n'
                           ' if(!native_kv_group_finish(s,2,0)||s[0].committed.old!=19||s[1].active) return 7;\n'
                           ' return 0;\n}\n')
        library = tmp/'reference.dylib'
        subprocess.run(['clang', '-shared', '-I', str(ROOT), '-ffp-contract=off',
                        str(wrapper), str(ROOT/'native_gqa_reference.c'), '-o', str(library)], check=True)
        cls.lib = C.CDLL(str(library))
        cls.lib.sizes.argtypes = [C.POINTER(Config), C.c_int, C.POINTER(C.c_size_t)]
        cls.lib.compact.argtypes = cls.lib.splits.argtypes = cls.lib.scratch.argtypes = [Config]
        cls.lib.compact.restype = Config
        cls.lib.compact_rows.argtypes = [Config]
        cls.lib.splits.restype = C.c_uint32
        cls.lib.scratch.restype = C.c_size_t
        fp = C.POINTER(C.c_float)
        cls.lib.native_gqa_attention.argtypes = [fp]*5 + [C.POINTER(C.c_int32)] + [C.c_size_t]*7 + [C.c_int32, C.c_size_t, fp]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_guards(self):
        c = Config(3, 8, 2, 64, 6, 4, 3, 20, 0, 5, 7)
        b = (C.c_size_t*9)()
        self.assertEqual(self.lib.sizes(C.byref(c), 1, b), 1)
        self.assertEqual(list(b), [6144, 1536, 1536, 768, 768, 96, 672, 140, 6144])
        c.tokens = 4
        self.assertEqual(self.lib.sizes(C.byref(c), 1, b), 0)
        self.assertEqual(self.lib.sizes(C.byref(c), 0, b), 1)
        for field, value in [('origin',6), ('old',7), ('position0',2), ('heads',7),
                             ('dim',32), ('position0',2**31-2), ('rel_dim',0), ('heads',2**32-2)]:
            old = getattr(c, field)
            setattr(c, field, value)
            self.assertEqual(self.lib.sizes(C.byref(c), 0, b), 0, field)
            setattr(c, field, old)

    def test_coordinated_transaction(self):
        self.assertEqual(self.lib.group_test(), 0)

    def test_compact_view_and_ordered_geometry(self):
        c = Config(3, 24, 8, 128, 2048, 1900, 1200, 1600, 1024, 1024, 16)
        view = self.lib.compact(c)
        self.assertEqual((view.origin, view.old, view.position0), (29, 1023, 1600))
        self.assertEqual((c.origin, c.old), (1900, 1200))
        self.assertEqual((view.origin+view.old)%view.capacity, (c.origin+c.old)%c.capacity)
        self.assertEqual(self.lib.splits(c), 4)
        self.assertEqual(self.lib.scratch(c), 4*3*24*130*4)
        c.window = 62
        self.assertEqual(self.lib.splits(c), 0)
        c.window = 63
        self.assertEqual(self.lib.splits(c), 4)
        c.window = 1
        view = self.lib.compact(c)
        self.assertEqual((view.old, view.origin), (0, (1900+1200)%2048))

    def test_aligned_row_threshold(self):
        c = Config(8, 24, 8, 128, 2048, 1900, 60, 1600, 0, 1024, 16, 0, 1)
        self.assertEqual(self.lib.splits(c), 4)
        self.assertEqual(self.lib.compact_rows(c), 1)
        c.old = 64
        self.assertEqual(self.lib.compact_rows(c), 0)
        c.window = 64
        self.assertEqual(self.lib.splits(c), 0)
        self.assertEqual(self.lib.compact_rows(c), 1)
        c.window = 65
        self.assertEqual(self.lib.splits(c), 4)
        self.assertEqual(self.lib.compact_rows(c), 0)

    def test_stream_against_reference(self):
        rng = np.random.default_rng(218)
        f32 = lambda shape: rng.normal(size=shape).astype(np.float32)
        for dim in (64, 128):
            for old, origin, window in ((0, 0, 0), (3, 4, 0), (3, 4, 2)):
                c = Config(3, 4, 2, dim, 6, origin, old, 17, window, 4, 35)
                self.assertTrue(self.lib.sizes(C.byref(c), 1, (C.c_size_t*9)()))
                q = f32((3,4,dim))
                ck, cv = [f32((2,6,dim)).astype(np.float16) for _ in range(2)]
                tk, tv = [f32((3,2,dim)).astype(np.float16) for _ in range(2)]
                sink, rel, weight = f32((3,4)), f32((3,4,35)), f32((4,35))
                actual = stream(q, ck, cv, tk, tv, sink, rel, weight, c)
                index = [(origin+j)%6 for j in range(old)]
                k, v = [np.ascontiguousarray(np.concatenate((cache[:,index], tail.transpose(1,0,2)), axis=1), dtype=np.float32)
                        for cache, tail in ((ck,tk),(cv,tv))]
                logits = np.ascontiguousarray(rel @ weight.T)
                expected = np.empty_like(q)
                pos = np.arange(17,20,dtype=np.int32)
                ptr = lambda x: x.ctypes.data_as(C.POINTER(C.c_float))
                self.assertTrue(self.lib.native_gqa_attention(*map(ptr,(q,k,v,logits,sink)),
                    pos.ctypes.data_as(C.POINTER(C.c_int32)), 3,4,old+3,2,old+3,dim,4,17-old,window,ptr(expected)))
                np.testing.assert_allclose(actual, expected, atol=4e-6, rtol=4e-5)
                # A commit writes only the free chronological suffix, wrapping if needed.
                for t in range(3):
                    ck[:,(origin+old+t)%6] = tk[t]
                    cv[:,(origin+old+t)%6] = tv[t]
                full_index = [(origin+j)%6 for j in range(old+3)]
                np.testing.assert_array_equal(ck[:,full_index], k)
                np.testing.assert_array_equal(cv[:,full_index], v)

    def test_segmented_split_addresses(self):
        # Compile the actual shader run planner as CPU C++, including its
        # original physical wrap helper. Check the complete ordered sequence
        # (including finite-masked keys, which still load values).
        shader = (ROOT/'native_kv_metal.metal').read_text()
        config = shader[shader.index('struct Config'):shader.index('kernel void native_kv_append')]
        helper = shader[shader.index('struct OrderedRun'):shader.index('// Both slab layouts')]
        source = Path(self.tmp.name)/'ordered_run.cpp'
        source.write_text("""
#include <algorithm>
using uint = unsigned int;
using std::min;
#define constant const
""" + config + helper + """
int main() {
    for (uint capacity : {1u, 3u, 7u, 64u, 129u})
    for (uint origin=0; origin<capacity; ++origin)
    for (uint old=0; old<=capacity; ++old)
    for (uint tokens : {1u, 3u, 65u})
    for (uint dim : {64u, 128u})
    for (uint kh : {0u, 2u})
    for (uint offset : {0u, dim-1, dim-dim/32})
    for (uint split=0; split<4; ++split) {
        Config c={tokens,9,3,dim,capacity,origin,old,old,0,0,0,1.0f};
        uint expected_j=split;
        for (uint j=split; j<c.old+c.tokens;) {
            OrderedRun run=ordered_run(j,4,kh,offset,c);
            bool prefix=j<c.old;
            if (run.end<=j) return 1;
            for (; j<run.end; j+=4,run.address+=run.stride) {
                uint expected=(j<c.old ? kh*capacity+(origin+j)%capacity :
                    (j-old)*c.kv_heads+kh)*dim+offset;
                if (prefix!=(j<c.old) || j!=expected_j || run.address!=expected) return 2;
                uint width=dim/32;
                if (offset%width==0 && (run.address%width ||
                    run.address+width>(prefix?3*capacity:tokens*c.kv_heads)*dim)) return 4;
                expected_j+=4;
            }
        }
        if (expected_j<c.old+c.tokens) return 3;
    }
    return 0;
}
""")
        executable = source.with_suffix('')
        subprocess.run(['clang++', '-std=c++17', '-O2', str(source),
                        '-o', str(executable)], check=True)
        subprocess.run([str(executable)], check=True)

    def test_offline_compile(self):
        subprocess.run(['xcrun','-sdk','macosx','metal','-c','-fno-fast-math',
                        str(ROOT/'native_kv_metal.metal'), '-o',str(Path(self.tmp.name)/'kv.air')], check=True)
        subprocess.run(['clang','-fobjc-arc','-Wall','-Wextra','-Werror','-fsyntax-only',
                         str(ROOT/'native_kv_metal.m')], check=True)

    def test_fp8_mapping(self):
        # Compile the actual shader decode expressions (one component for
        # the vector template) with CPU equivalents of Metal select and
        # as_type, then compare all 256 output bit patterns.
        shader = (ROOT/'native_kv_metal.metal').read_text()
        start = shader.index('inline float decode_tier_fp8_bits(')
        end = shader.index('template<uint width>', start)
        source = Path(self.tmp.name)/'fp8.cpp'
        source.write_text('''
#include <cmath>
#include <cstring>
using uint = unsigned int;
using uchar = unsigned char;
using ushort = unsigned short;
template<class T, class U> T as_type(U x) {
    static_assert(sizeof(T)==sizeof(U));
    T result;
    std::memcpy(&result, &x, sizeof(result));
    return result;
}
template<class T> T select(T a, T b, bool condition) { return condition ? b : a; }
''' + shader[start:end] + '''
int main() {
    for (uint c=0; c<256; ++c) {
        if (as_type<uint>(decode_tier_fp8<false>(uchar(c))) !=
            as_type<uint>(decode_tier_fp8<true>(uchar(c)))) return 1;
        if (as_type<uint>(decode_tier_fp8<false>(uchar(c))) !=
            as_type<uint>(decode_tier_fp8_vector<uchar,ushort,_Float16,float>(uchar(c)))) return 2;
    }
    return 0;
}
''')
        executable = source.with_suffix('')
        subprocess.run(['clang++', '-std=c++17', '-O2', '-fno-fast-math',
                        str(source), '-o', str(executable)], check=True)
        subprocess.run([str(executable)], check=True)


if __name__ == '__main__':
    unittest.main()
