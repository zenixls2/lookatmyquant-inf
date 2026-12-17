"""Offline compiler, mock encoder and serialized CPU shader checks only."""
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
SHADER = ROOT / "qwen4_embed.metal"


def tensors(data):
    end = 8 + struct.unpack_from("<Q", data)[0]
    return {k: end + v["data_offsets"][0] for k, v in json.loads(data[8:end]).items()}


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def reference(data, offsets, lut, tables, bucket, row):
    """Independent little-endian bitstream and ascending Sylvester transform."""
    prefix = f'b{bucket["bucket"]}.'
    fmt = bucket["fmt"]
    if fmt == "fp16":  # Metadata label; actual tensor is BF16.
        start = offsets[prefix + "dense"] + row * 4096
        return data[start:start + 4096] * 4
    bits = int(fmt[-1])
    start = offsets[prefix + "codes"] + row * bits * 256
    codes = int.from_bytes(data[start:start + bits * 256], "little")
    scale = struct.unpack_from("<e", data, offsets[prefix + "scales"] + row * 2)[0]
    signs = struct.unpack_from("2048b", data, offsets[prefix + "s_in"])
    trellis = fmt.startswith("rtr")
    mask = 4095 if trellis else (1 << bits) - 1
    values = struct.unpack_from(f"<{mask + 1}f", lut, tables[fmt])
    y = [f32(values[(codes >> (i * bits)) & mask] * scale) for i in range(2048)]
    if trellis:
        y.reverse()
    for stage in range(11):
        h = 1 << stage
        for base in range(0, 2048, 2 * h):
            for i in range(base, base + h):
                a, b = y[i], y[i + h]
                y[i], y[i + h] = f32(a + b), f32(a - b)
    norm = f32(1 / math.sqrt(2048))
    out = bytearray()
    for x, sign in zip(y, signs):
        u = struct.unpack("<I", struct.pack("<f", f32(x * norm) * sign))[0]
        out.extend(struct.pack("<H", (u + 32767 + ((u >> 16) & 1)) >> 16))
    return out * 4


# Run each full butterfly stage serially: one CPU lane visits every index.
SHIM = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
using uint=unsigned; using ushort=unsigned short; using uchar=unsigned char;
using half=_Float16;
#define constant constexpr
#define kernel
#define device
#define threadgroup
#define threadgroup_barrier(x)
ushort bfloat(float x) {
    uint u; memcpy(&u,&x,4);
    return (u+0x7fff+((u>>16)&1))>>16;
}
template<class T> T as_type(ushort x) { return x; }
"""
MAIN = r"""
int main(int argc,char **argv) {
    static uchar data[190833318],lut[67528];
    if (fread(data,1,sizeof(data),fopen(argv[1],"rb"))!=sizeof(data) ||
        fread(lut,1,sizeof(lut),fopen(argv[2],"rb"))!=sizeof(lut)) return 1;
    for (int i=3;i<argc;++i) {
        uint t=atoi(argv[i]);
        ushort hidden[8192];
        qwen4_embed(data,lut,&t,hidden,0);
        fwrite(hidden,1,sizeof(hidden),stdout);
    }
}
"""


class EmbeddingTests(unittest.TestCase):
    def test_offline_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-c", SHADER, "-o", Path(tmp) / "embed.air"], check=True)

    def test_mock_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "mock"
            (Path(tmp) / "embed_meta.json").write_bytes(bytes(920))
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_embed.m", "tests/qwen4/layers/test_native_qwen4_embed.m", "-o", exe],
                           cwd=ROOT, check=True)
            subprocess.run([exe, tmp] + ([MODEL] if MODEL.is_dir() else []), check=True)

    @unittest.skipUnless(MODEL.is_dir(), "installed Qwen4 pack required")
    def test_all_buckets(self):
        source = SHADER.read_text().replace("#include <metal_stdlib>", "").replace(
            "using namespace metal;", "").replace("+= 256", "+= 1")
        source = re.sub(r"\[\[.*?\]\]", "", source)
        packed = MODEL / "embed_packed.safetensors"
        tables = MODEL / "luts.safetensors"
        lut = tables.read_bytes()
        buckets = json.loads((MODEL / "embed_meta.json").read_text())["buckets"]
        with tempfile.TemporaryDirectory() as tmp, packed.open("rb") as f, \
                mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            exe = Path(tmp) / "serialized"
            subprocess.run(["clang++", "-std=c++17", "-DLAMQ_HOST_TEST", "-I", ROOT, "-ffp-contract=off", "-x", "c++",
                            "-", "-o", exe], input=SHIM + source + MAIN, text=True, check=True)
            offsets = tensors(data)
            ids, expected = [], bytearray()
            for bucket in buckets:
                for row in (0, bucket["rows"] - 1):
                    start = offsets[f'b{bucket["bucket"]}.rows'] + 4 * row
                    ids.append(str(struct.unpack_from("<I", data, start)[0]))
                    expected.extend(reference(data, offsets, lut, tensors(lut), bucket, row))
            result = subprocess.check_output([exe, packed, tables, *ids, "248320"])
            self.assertEqual(len(result), len(expected) + 16384)
            for i, token in enumerate(ids):
                span = slice(i * 16384, (i + 1) * 16384)
                self.assertEqual(result[span], bytes(expected[span]), token)
            self.assertEqual(result[-16384:], bytes(16384))
