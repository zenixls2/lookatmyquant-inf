"""Offline compilation, mock Metal staging and serial shader parity."""
import json
import math
import mmap
import re
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests import ROOT
from tests.qwen4.layers.test_native_qwen4_embed import MODEL, SHIM, f32, tensors

SHADER = ROOT / "qwen4_ple_lookup.metal"


def reference(row, index, table, buckets, lut, signs):
    block = row // 4096
    b = index[row]
    prefix, = struct.unpack_from("<I", index, 160003584 + 4 * (block * 21 + b))
    rank = prefix + index[block * 4096:row].count(b)
    info = buckets[b]
    fmt = info["fmt"]
    bits = int(fmt[-1])
    table.seek(info["byte_offset"] + rank * info["row_bytes"])
    codes = int.from_bytes(table.read(bits * 16), "little")
    scale, = struct.unpack("<e", table.read(2))
    mask = 4095 if fmt.startswith("rtr") else (1 << bits) - 1
    values = struct.unpack_from(f"<{mask + 1}f", lut, tensors(lut)[fmt])
    y = [f32(values[(codes >> (bits * i)) & mask] * scale) for i in range(128)]
    if fmt.startswith("rtr"):
        y.reverse()
    for stage in range(7):
        h = 1 << stage
        for i in range(128):
            if not i & h:
                y[i], y[i+h] = f32(y[i] + y[i+h]), f32(y[i] - y[i+h])
    norm = f32(1 / math.sqrt(128))
    sign = struct.unpack_from("128b", signs, tensors(signs)[f"b{b}.s_in"])
    result = bytearray()
    for x, s in zip(y, sign):
        u, = struct.unpack("<I", struct.pack("<f", x * norm * s))
        result.extend(struct.pack("<H", (u + 32767 + ((u >> 16) & 1)) >> 16))
    return result


MAIN = r"""
int main() {
    alignas(4) uchar tables[71608];
    PleRow rows[16];
    ushort output[2048];
    if (fread(tables,sizeof(tables),1,stdin)!=1) return 1;
    while (fread(rows,sizeof(rows),1,stdin)==1) {
        for (uint head=0;head<16;head++) qwen4_ple_lookup(rows,tables,output,head,0);
        fwrite(output,sizeof(output),1,stdout);
    }
}
"""


class PleLookupTests(unittest.TestCase):
    def test_offline_metal(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-c", SHADER, "-o", Path(tmp) / "ple.air"], check=True)

    def test_mock_and_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            mock = Path(tmp) / "mock"
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_ple_ids.c", "native_qwen4_ple_lookup.m",
                            "tests/qwen4/layers/test_native_qwen4_ple_lookup.m", "-o", mock], cwd=ROOT, check=True)
            (Path(tmp) / "ple_ngram_meta.json").write_bytes(bytes(2918))
            if not MODEL.is_dir():
                subprocess.run([mock, tmp], check=True)
                return
            # Run one CPU lane through every butterfly of each stage.
            source = SHADER.read_text().replace("#include <metal_stdlib>", "").replace(
                "using namespace metal;", "").replace("+= 64", "+= 1").replace(
                "uint i = tid +", "for (uint tid=0;tid<64;tid++) { uint i = tid +").replace(
                "y[i + h] = a - b;", "y[i + h] = a - b; }").replace("bfloat *", "ushort *")
            source = re.sub(r"\[\[.*?\]\]", "", source)
            exe = Path(tmp) / "serialized"
            subprocess.run(["clang++", "-std=c++17", "-ffp-contract=off", "-x", "c++",
                            "-", "-o", exe], input=SHIM.replace("constexpr", "const") +
                           source + MAIN, text=True, check=True)
            lut = (MODEL / "luts.safetensors").read_bytes()
            signs = (MODEL / "ple_ngram_meta.safetensors").read_bytes()
            buckets = json.loads((MODEL / "ple_ngram_meta.json").read_text())["buckets"]
            with (MODEL / "ple_ngram_index.bin").open("rb") as f, \
                    mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as index, \
                    (MODEL / "ple_ngram.bin").open("rb", buffering=0) as table:
                ids = [index.find(bytes([b]), 0, 160003584) for b in range(21)]
                ids += [0, 4095, 4096, 160003583, 0, 1, 2, 3, 4, 5, 6]
                staged = subprocess.check_output([mock, tmp, MODEL], input=struct.pack("<32I", *ids))
                ids = list(struct.unpack_from("<16I", staged)) + ids
                self.assertEqual(len(staged), 64 + 3 * 1664)
                actual = subprocess.check_output([exe], input=lut + signs + staged[64:])
                self.assertEqual(len(actual), len(ids) * 256)
                for i, row in enumerate(ids):
                    expected = reference(row, index, table, buckets, lut, signs)
                    self.assertEqual(actual[i*256:(i+1)*256], expected, row)
