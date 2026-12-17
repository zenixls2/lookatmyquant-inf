"""CPU fixture/mismatch checks and offline compilation. No device creation."""
from array import array
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import parity_native_qwen4_gu_input as runner


class GUInputParityTest(unittest.TestCase):
    def test_offline_build(self):
        build = runner.ROOT / "build"
        build.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build) as directory:
            tmp = Path(directory)
            runner.build(tmp)
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-Werror", "-c", runner.ROOT / "qwen4_gu_input.metal",
                            "-o", tmp / "gu.air"], check=True)

    def test_guard_required(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            runner.worker(None, None)

    def test_packing_and_tail(self):
        for rows, slots in runner.CASES:
            ids, x, signs = runner.fixture(rows, slots)
            self.assertEqual(len(set(ids)), len(slots))
            self.assertLess(max(ids), 8*rows)
            self.assertEqual(len(x), rows*2048)
            self.assertEqual(set(signs), {-1, 1})
            self.assertEqual(len(signs), 2048)
            # Mock rotation output with recognizable source-row tags.
            ref = array("H", (0x3800+t for t in range(rows) for _ in range(2048)))
            packed = array("H", (0x3800+(slot >> 3) for slot in slots for _ in range(2048)))
            packed.extend(array("H", [0xffff])*((9-len(slots))*2048))
            runner.compare(rows, slots, ref, packed)
            for index in (0, len(slots)*2048-1, len(slots)*2048, -1):
                packed[index] ^= 1
                with self.assertRaises(ValueError):
                    runner.compare(rows, slots, ref, packed)
                packed[index] ^= 1


if __name__ == "__main__":
    unittest.main()
