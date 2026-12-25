"""Host-only synthetic cases, pin/guard checks and native link."""
from array import array
from contextlib import redirect_stderr
import io
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import parity_native_qwen4_scatter_reduce as parity


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class ScatterReduceParityTests(unittest.TestCase):
    def test_link(self):
        build = parity.ROOT / "build"
        build.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            parity.build(Path(tmp))

    def test_mixed_chunks_and_edges(self):
        h = parity.H
        for rows in range(1, 5):
            expected, slots, packed, routes, weights, shared = parity.fixture(rows)
            self.assertEqual(len(set(slots)), rows*5)
            self.assertNotEqual(list(slots), sorted(slots))
            for i, slot in enumerate(slots):
                self.assertTrue(math.isnan(routes[slot*h]))
                routes[slot*h:(slot+1)*h] = packed[i*h:(i+1)*h]
            self.assertEqual(routes.tobytes(), expected.tobytes())
            for row in range(rows):
                self.assertEqual(sum(s//8 == row for s in slots), 5)
                w = weights[row*8:(row+1)*8]
                self.assertEqual(sum(w), 1)
                self.assertLess(len(set(w)), 8)
                totals = []
                for col in range(4):
                    total = 0
                    for i, weight in enumerate(w):
                        total = fp32(total + fp32(weight*expected[(row*8+i)*h+col]))
                    totals.append(total)
                self.assertEqual(totals, [1, 1+2**-8, 0, 1])
                self.assertEqual(list(shared[row*h:row*h+4]), [0, 0xbf80, 0, 0x3c40])

    def test_bit_comparison(self):
        expected = array("f", [0])*8*parity.H
        oracle = array("H", [0])*parity.H
        actual = expected[:]
        output = oracle[:]
        self.assertEqual(parity.compare(1, expected, actual, oracle, output)["bf16_values"], 2048)
        actual[-1] = -0.0
        with self.assertRaisesRegex(ValueError, "routes"):
            parity.compare(1, expected, actual, oracle, output)
        actual[-1] = 0
        output[-1] = 1
        with self.assertRaisesRegex(ValueError, "result"):
            parity.compare(1, expected, actual, oracle, output)
        output[-1] = oracle[-1] = 0x7fc0
        with self.assertRaisesRegex(ValueError, "result"):
            parity.compare(1, expected, actual, oracle, output)

    def test_pins_and_guard(self):
        with patch.object(parity.subprocess, "check_output", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "LookAtMyQuant"):
                parity.pinned_oracle(".")
        with patch.object(parity.subprocess, "check_output", return_value=parity.REVISION), \
                patch("qwen4_parity_environment.version", return_value="0.32.4"):
            with self.assertRaisesRegex(ValueError, "MLX"):
                parity.pinned_oracle(".")
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            parity.worker(None, None)
        with patch("sys.argv", ["runner", ".", "."]), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parity.main()
        with patch("sys.argv", ["runner", "--gpu", ".", "."]), patch.object(parity, "pinned_oracle"):
            with self.assertRaises(FileExistsError):
                parity.main()

    @unittest.skipUnless(os.getenv("QWEN4_UPSTREAM"), "set QWEN4_UPSTREAM for pinned AST check")
    def test_extract_only(self):
        with patch.object(parity, "version", return_value=parity.MLX):
            code = parity.pinned_oracle(os.environ["QWEN4_UPSTREAM"])
        self.assertIn("_moe_reduce_c", code.co_names)
        self.assertIn("compile", code.co_names)
