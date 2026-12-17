"""Offline Metal build, CPU mock bindings and real packed projection samples."""
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

from tests import ROOT

MODEL = ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
SHADER = ROOT / "qwen4_ple_project.metal"


def tensors(path):
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()
        result = {}
        for name, spec in header.items():
            if name.startswith("lin.ple.") or name in ("lm8", "rtr2"):
                lo, hi = spec["data_offsets"]
                f.seek(base+lo)
                result[name] = f.read(hi-lo)
        return result


def cast(fmt, x):
    return struct.unpack(fmt, struct.pack(fmt, x))[0]


def reference():
    data = tensors(MODEL/"layer_01_packed.safetensors")
    tables = tensors(MODEL/"luts.safetensors")
    for name, fmt, rows, stride in (("key", "rtr2", 8192, 512), ("value", "lm8", 2048, 2048)):
        prefix = f"lin.ple.{name}_proj."
        signs = struct.unpack("2048b", data[prefix+"s_in"])
        x = [(i % 13 - 6)*s for i, s in enumerate(signs)]
        for stage in range(11):
            h = 1 << stage
            for i in range(2048):
                if not i & h:
                    x[i], x[i+h] = x[i]+x[i+h], x[i]-x[i+h]
        x = [cast("e", v/math.sqrt(2048)) for v in x]
        levels = [cast("e", v) for v, in struct.iter_unpack("f", tables[fmt])]
        for row in (0, rows//2, rows-1):
            codes = data[prefix+"codes"][row*stride:(row+1)*stride]
            bits = int.from_bytes(codes, "little")
            acc = [[0.0]*4 for _ in range(16)]
            for i, v in enumerate(x):
                idx = (bits >> (2*(2047-i))) & 4095 if name == "key" else codes[i]
                a = acc[(i//16)%16]
                a[i%4] = cast("f", a[i%4]+levels[idx]*v)
            y = [cast("f", cast("f", a+b)+cast("f", c+d)) for a,b,c,d in acc]
            for h in (8,4,2,1):
                y = [cast("f", y[i]+y[i+h]) for i in range(h)]
            scale = struct.unpack_from("e", data[prefix+"scales"], row*2)[0]
            word, = struct.unpack("I", struct.pack("f", y[0]*scale))
            yield (word+32767+((word >> 16) & 1)) >> 16


SHIM = r"""
#include <cmath>
#include <cstdio>
using uint=unsigned; using uchar=unsigned char; using half=_Float16; using bfloat=__bf16;
typedef float float4 __attribute__((ext_vector_type(4)));
typedef half half4 __attribute__((ext_vector_type(4)));
template<class T> half dot(T,T) { return 0; } // only Apple10 arithmetic here
float4 fma(float4 w,float4 x,float4 a) {
    for (int i=0;i<4;++i) a[i]=std::fma(w[i],x[i],a[i]);
    return a;
}
float rsqrt(float x) { return 1/std::sqrt(x); }
float lanes[16];
#define device
#define constant const
#define kernel
#define threadgroup
#define threadgroup_barrier(x)
"""
MAIN = r"""
int main() {
    alignas(16) static uchar data[8413184];
    float lut[4352];
    if (fread(data,1,sizeof(data),stdin)!=sizeof(data) ||
        fread(lut,1,sizeof(lut),stdin)!=sizeof(lut)) return 1;
    bfloat x[2048], k[8192], v[2048];
    alignas(16) half rot[4096];
    for (int i=0;i<2048;++i) x[i]=float(i%13-6);
    for (uint g=0;g<2;++g) qwen4_ple_project_prepare(data,rot,x,g,0);
    uint rows[]={0,4096,8191,8192,9216,10239};
    for (uint row:rows) {
        for (int i=15;i>=0;--i) qwen4_ple_project(data,lut,rot,k,v,1,row*16+i);
        fwrite(row<8192 ? k+row : v+(row-8192),2,1,stdout);
    }
}
"""


class PleProjectTests(unittest.TestCase):
    def test_offline_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-c", SHADER, "-o", Path(tmp)/"ple.air"], check=True)

    def test_mock_and_packed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"mock"
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_ple_project.m", "tests/qwen4/layers/test_native_qwen4_ple_project.m",
                            "-o", exe], cwd=ROOT, check=True)
            (Path(tmp)/"luts.safetensors").write_bytes(bytes(67528))
            subprocess.run([exe, tmp], check=True)
            if not MODEL.is_dir():
                self.skipTest("installed Qwen4 pack required for arithmetic")
            payload = subprocess.check_output([exe, MODEL, "m5"])
            # Serialize the barriers and the SIMD reduction in the actual shader.
            src = SHADER.read_text().split("using namespace metal;")[1]
            src = re.sub(r"\[\[.*?\]\]", "", src).replace("+=256", "+=1")
            for var in ("w", "a"):
                src = src.replace(f"float4({var})", f"__builtin_convertvector({var},float4)")
            src = re.sub(r"v\+=simd_shuffle.*?if \(!sub\)", """
                lanes[sub]=v;
                if (sub) return;
                for(int h=8;h;h/=2) for(int i=0;i<h;++i) lanes[i]+=lanes[i+h];
                v=lanes[0];
            """, src, flags=re.S)
            cpu = Path(tmp)/"cpu"
            subprocess.run(["clang++", "-std=c++17", "-x", "c++", "-", "-o", cpu],
                           input=SHIM+src+MAIN, text=True, check=True)
            got = subprocess.check_output([cpu], input=payload)
            self.assertEqual(struct.unpack("6H", got), tuple(reference()))
