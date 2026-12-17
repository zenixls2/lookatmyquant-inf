"""CPU checks only. Optional fixture validation reads local bytes, never imports MLX."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import parity_native_qwen4_cold_encode as runner


class ColdParityTest(unittest.TestCase):
    def test_link(self):
        build = runner.ROOT / "build"
        build.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            runner.build(Path(tmp))

    def test_unguarded_worker(self):
        from unittest.mock import patch
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            runner.worker(None, None, None)

    def test_every_stage_and_poison(self):
        for n in runner.COUNTS:
            ref, actual = [], bytearray()
            routes = bytearray(b"\xff"*65536)
            for j, (_, stride, _) in enumerate(runner.STAGES[:-1]):
                ref.append(b"".join(bytes([10*j+i])*stride for i in range(n)))
                actual.extend(ref[-1].ljust(8*stride, b"\xff"))
            for i in range(n):
                dest = (3*i+5)%8
                routes[dest*8192:(dest+1)*8192] = bytes([50+i])*8192
            actual.extend(routes)
            good = runner.compare(n, ref, actual)
            self.assertTrue(all(not v["bit_mismatched_values"] for v in good.values()))
            offset = 0
            for name, stride, _ in runner.STAGES:
                actual[offset] ^= 1
                actual[offset+8*stride-1] ^= 1
                offset += 8*stride
            bad = runner.compare(n, ref, actual)
            self.assertTrue(all(v["bit_mismatched_values"] == 2 for v in bad.values()))
            with self.assertRaises(ValueError):
                runner.compare(n, ref, actual[:-1])

    @unittest.skipUnless(os.getenv("QWEN4_UPSTREAM") and os.getenv("QWEN4_PROJECT_FIXTURES"),
                         "Optional pinned local fixture files")
    def test_pinned_layout(self):
        upstream = Path(os.environ["QWEN4_UPSTREAM"])
        self.assertEqual(len(runner.definitions(upstream)), 3)
        case = runner.inputs(upstream, Path(os.environ["QWEN4_PROJECT_FIXTURES"]))
        self.assertEqual(case.masks, [0, 0])
        self.assertEqual(len(case.records), 72)
        self.assertEqual(case.records[:9], [4, 0, 262144, 526336, 5, 131616, 459840, 923776, 923840])
        archive = Path(case.manifests["gu"]["archive"])
        experts = json.loads(archive.with_name("layer_00_meta.json").read_bytes())["experts"]
        case.manifests["dn"]["records"].reverse()
        with self.assertRaises(ValueError):
            runner.layout(experts, case.manifests)


if __name__ == "__main__":
    unittest.main()
