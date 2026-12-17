"""CPU-only head row loader/encoder mock and offline Metal compilation."""
import array
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT

MODEL = Path(os.environ.get("QWEN4_SPLIT_MODEL", ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"))
V = 248320


class Vocab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.binary = cls.root / "mock"
        subprocess.run([
            "clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
            "native_qwen4_vocab.m", "tests/qwen4/layers/test_native_qwen4_vocab.m",
            "-framework", "Foundation", "-framework", "Metal", "-o", cls.binary,
        ], cwd=ROOT, check=True)

    def check_order(self, root, ids):
        order = self.root / "order.bin"
        order.write_bytes(ids.tobytes())
        subprocess.run([self.binary, root, order], check=True, timeout=30)

    @unittest.skipUnless((MODEL / "head_meta.json").is_file(), "split checkpoint unavailable")
    def test_installed(self):
        meta = json.loads((MODEL / "head_meta.json").read_text())
        ids = array.array("i")
        with (MODEL / "head_packed.safetensors").open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
            for b in meta["buckets"]:
                lo, hi = header[f'b{b["bucket"]}.rows']["data_offsets"]
                f.seek(8 + n + lo)
                ids.frombytes(f.read(hi - lo))
        self.assertEqual(len(ids), V)
        self.check_order(MODEL, ids)

    def test_synthetic(self):
        ids = array.array("i", reversed(range(V)))
        meta = {"shape": [V, 2048], "buckets": []}
        header = {}
        start = 0
        for k, count in zip(reversed(range(12)), [33] + [256] * 10 + [V - 2593]):
            meta["buckets"].append({"bucket": k, "rows": count})
            header[f"b{k}.rows"] = {"dtype": "I32", "shape": [count],
                                     "data_offsets": [start, start + 4 * count]}
            start += 4 * count
        (self.root / "head_meta.json").write_text(json.dumps(meta))
        path = self.root / "head_packed.safetensors"

        def write():
            data = json.dumps(header, sort_keys=True).encode()
            path.write_bytes(len(data).to_bytes(8, "little") + data + ids.tobytes())

        write()
        self.check_order(self.root, ids)
        for invalid in (ids[0], -1, V):
            ids[-1] = invalid
            write()
            subprocess.run([self.binary, self.root, "invalid"], check=True)
        ids[-1] = 0
        header["b0.rows"]["data_offsets"][1] += 4
        write()
        subprocess.run([self.binary, self.root, "invalid"], check=True)

    def test_offline_kernel(self):
        subprocess.run([
            "xcrun", "metal", "-std=metal3.1", "-fno-fast-math", "-Werror",
            "-c", ROOT / "qwen4_vocab.metal", "-o", self.root / "vocab.air",
        ], check=True)


if __name__ == "__main__":
    unittest.main()
