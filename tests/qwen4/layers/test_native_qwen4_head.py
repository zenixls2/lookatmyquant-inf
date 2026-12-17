"""Offline Metal compilation, CPU mock device and real pack arithmetic checks."""
import json
import math
import mmap
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

from tests import ROOT

MODEL = ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
SHADER = ROOT / "qwen4_head.metal"


def offsets(data):
    end = 8 + struct.unpack_from("<Q", data)[0]
    return {k: end + v["data_offsets"][0] for k, v in json.loads(data[8:end]).items()}


def cast(fmt, v):
    return struct.unpack(fmt, struct.pack(fmt, v))[0]


def reference(data, lut, meta):
    """Decode using tensor names and Python big integers; M5 T=1 order."""
    loc, tables = offsets(data), offsets(lut)
    for bucket in meta["buckets"][1:]:
        prefix = f'b{bucket["bucket"]}.'
        fmt = bucket["fmt"]
        bits = int(fmt[-1])
        signs = struct.unpack_from("2048b", data, loc[prefix+"s_in"])
        x = [(i % 13 - 6) * sign for i, sign in enumerate(signs)]
        for stage in range(11):
            h = 1 << stage
            for i in range(2048):
                if not i & h:
                    x[i], x[i+h] = x[i]+x[i+h], x[i]-x[i+h]
        x = [cast("e", v/math.sqrt(2048)) for v in x]
        mask = 4095 if bits <= 4 else (1 << bits)-1
        levels = [cast("e", v) for v in struct.unpack_from(f"{mask+1}f", lut, tables[fmt])]
        for row in (0, bucket["rows"]-1):
            start = loc[prefix+"codes"] + row*bits*256
            codes = int.from_bytes(data[start:start+bits*256], "little")
            scale = struct.unpack_from("<e", data, loc[prefix+"scales"] + row*2)[0]
            acc = [[0.0]*4 for _ in range(8)]
            for i, v in enumerate(x):
                pos = (2047-i if bits <= 4 else i)*bits
                a = acc[(i//16)%8]
                a[i%4] = cast("f", a[i%4] + v*levels[(codes >> pos) & mask])
            y = [cast("f", cast("f", a+b)+cast("f", c+d)) for a,b,c,d in acc]
            for h in (4,2,1):
                y = [cast("f", y[i]+y[i+h]) for i in range(h)]
            yield cast("f", y[0]*scale)


SHIM = r"""
#include <cmath>
#include <cstdio>
using uint=unsigned; using uchar=unsigned char; using half=_Float16; using bfloat=float;
typedef float float4 __attribute__((ext_vector_type(4)));
typedef half half4 __attribute__((ext_vector_type(4)));
template<class T> half dot(T,T) { return 0; } // non-M5 path excluded
float4 fma(float4 w,float4 x,float4 a) {
    for (int i=0;i<4;++i) a[i]=std::fma(w[i],x[i],a[i]);
    return a;
}
float rsqrt(float x) { return 1/std::sqrt(x); }
#define device
#define constant const
#define kernel
#define threadgroup
#define threadgroup_barrier(x)
"""
MAIN = r"""
int main(int argc,char **argv) {
    static uchar data[190833318],lut[67528];
    if (fread(data,1,sizeof(data),fopen(argv[1],"rb"))!=sizeof(data) ||
        fread(lut,1,sizeof(lut),fopen(argv[2],"rb"))!=sizeof(lut)) return 1;
    float x[2048], y[8];
    half rot[11*2048];
    for (int i=0;i<2048;++i) x[i]=i%13-6;
    for (uint g=0;g<11;++g) {
        qwen4_head_prepare(data,rot,x,y,g,0);
        uint end=g==10 ? 248320 : buckets[g+1].first;
        for (uint dst=buckets[g].first;dst<end;dst=end-1) {
            for (int i=0;i<8;++i) qwen4_head(data,lut,rot,y,8,(dst-33)*8+i);
            for (int h=4;h;h/=2) for(int i=0;i<h;++i) y[i]+=y[i+h];
            auto d=buckets[g];
            y[0]*=float(((half *)(data+3816+d.scales))[dst-d.first]);
            fwrite(y,4,1,stdout);
            if (dst==end-1) break;
        }
    }
}
"""


class HeadTests(unittest.TestCase):
    def test_offline_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-c", SHADER, "-o", Path(tmp)/"head.air"], check=True)

    def test_mock_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"mock"
            (Path(tmp)/"head_meta.json").write_bytes(bytes(920))
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_head.m", "tests/qwen4/layers/test_native_qwen4_head.m", "-o", exe],
                           cwd=ROOT, check=True)
            subprocess.run([exe, tmp], check=True)
            if MODEL.is_dir():
                for args in ([], ["m5"]):
                    subprocess.run([exe, tmp, MODEL, *args], check=True)

    @unittest.skipUnless(MODEL.is_dir(), "installed Qwen4 pack required")
    def test_quantized_boundaries(self):
        # Serialize butterflies and move cross-lane operations into MAIN.
        src = SHADER.read_text().split("using namespace metal;")[1]
        src = re.sub(r"\[\[.*?\]\]", "", src)
        src = re.sub(r"if \(g >= 11\).*?device const char", "device const char", src, flags=re.S)
        src = src.replace("+=256", "+=1").replace("float4(w)", "__builtin_convertvector(w,float4)")
        src = src.replace("float4(a)", "__builtin_convertvector(a,float4)")
        src = src.split("else v+=simd_shuffle")[0] + "out[sub]=v; }\n"
        packed, lut = MODEL/"head_packed.safetensors", MODEL/"luts.safetensors"
        meta = json.loads((MODEL/"head_meta.json").read_text())
        with tempfile.TemporaryDirectory() as tmp, packed.open("rb") as f, \
                mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            exe = Path(tmp)/"serialized"
            subprocess.run(["clang++", "-std=c++17", "-DLAMQ_HOST_TEST", "-I", ROOT, "-x", "c++", "-", "-o", exe],
                           input=SHIM+src+MAIN, text=True, check=True)
            got = subprocess.check_output([exe, packed, lut])
            self.assertEqual(struct.unpack("22f", got), tuple(reference(data, lut.read_bytes(), meta)))
