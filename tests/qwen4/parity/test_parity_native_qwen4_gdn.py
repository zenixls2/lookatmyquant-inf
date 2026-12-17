"""Offline pointer ABI, bit comparisons and watchdog checks. No device calls."""
import ctypes as C
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import parity_native_qwen4_gdn as runner
from qwen4_gdn_oracle import Step


def fixtures():
    steps = []
    cs = np.zeros((3, 8192), np.float32)
    rec = np.zeros((32, 128, 128), np.float32)
    for i, position in enumerate((0, 1, 2, 2, 3)):
        inputs = [np.full(shape, i*10+j, np.float32) for j, shape in enumerate(
            (8192, 4096, 32, 32, (4, 8192), 32, 32, 128))]
        normalized = np.full(8192, i+1, np.float32)
        y = np.full(4096, -i-1, np.float32)
        core = np.zeros(4096, np.float32)
        core.view(np.uint32)[:6] = [0x80000000, 0x3f808000, 0x3f818000,
                                    0xbf808001, 0x3f807fff, 0x3fffffff]
        cs_next = np.vstack((cs[1:], inputs[0]))
        rec_next = rec + np.float32(i+1)
        steps.append(Step(position, i != 2, *inputs, cs, rec, normalized, y,
                          core, cs_next, rec_next))
        if i != 2:
            cs, rec = cs_next, rec_next
    return steps


class GdnParityTest(unittest.TestCase):
    def setUp(self):
        self.steps = fixtures()

    def bridge(self, pointers, accept):
        self.assertEqual(list(accept), [1, 1, 0, 1, 1])
        self.assertEqual(len(pointers), 80)
        refs = {a.ctypes.data for s in self.steps for a in vars(s).values()
                if isinstance(a, np.ndarray)}
        destinations = set()
        for i, s in enumerate(self.steps):
            row = pointers[16*i:16*i+16]
            self.assertEqual(row[:8], [a.ctypes.data for a in (
                s.qkv, s.z, s.a, s.b, s.conv, s.a_exp_neg, s.dt_bias, s.norm)])
            bf = np.zeros(4096, np.uint16)
            bf[:6] = [0x8000, 0x3f80, 0x3f82, 0xbf81, 0x3f80, 0x4000]
            for dest, a in zip(row[8:], (s.conv_in, s.rec_in, s.normalized, s.y,
                                        s.core, s.conv_out, s.rec_out, bf), strict=True):
                self.assertNotIn(dest, refs | destinations)
                destinations.add(dest)
                C.memmove(dest, a.ctypes.data, a.nbytes)
        return 1

    def test_abi_and_bf16_rounding(self):
        result = runner.compare(self.steps, self.bridge)
        self.assertTrue(result["ok"])
        self.assertEqual([s["position"] for s in result["steps"]], [0, 1, 2, 2, 3])

    def test_all_fields_and_rejected_attempt(self):
        def corrupt(pointers, accept):
            self.bridge(pointers, accept)
            for i in range(5):
                for j in range(8, 16):
                    C.c_uint16.from_address(pointers[16*i+j]).value ^= 1
            # Signed zero must differ even though numerical equality holds.
            C.c_uint32.from_address(pointers[8]).value = 0x80000000
            return 1

        result = runner.compare(self.steps, corrupt)
        self.assertFalse(result["ok"])
        for s in result["steps"]:
            for name in runner.OUTPUTS:
                self.assertEqual(s[name+"_mismatches"], 1)
                self.assertEqual(s[name+"_first"]["index"], 0)
        self.assertEqual(result["steps"][0]["conv_in_first"]["actual_bits"], 0x80000000)
        json.dumps(result, allow_nan=False)

    def test_missing_writes_and_native_failure(self):
        result = runner.compare(self.steps, lambda *_: 1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["steps"][0]["rec_in_mismatches"], 32*128*128)
        self.assertEqual(result["steps"][4]["core_bf16_mismatches"], 4096)
        for code in (0, -1):
            with self.assertRaisesRegex(RuntimeError, "bridge failed"):
                runner.compare(self.steps, lambda *_: code)

    def test_invalid_oracle_never_calls_native(self):
        fn = Mock()
        first = self.steps[0]
        for changes in (dict(accepted=False), dict(position=1), dict(qkv=first.qkv[:-1]),
                        dict(a=first.a.astype(np.float64)), dict(norm=np.zeros(256, np.float32)[::2]),
                        dict(conv_in=np.ones_like(first.conv_in)), dict(y=first.y*np.nan)):
            with self.assertRaises(ValueError):
                runner.compare([replace(first, **changes), *self.steps[1:]], fn)
        with self.assertRaises(ValueError):
            runner.compare(self.steps[:-1], fn)
        fn.assert_not_called()

    def test_build_abi(self):
        with patch.object(runner, "require_guard"), patch.object(runner.subprocess, "run") as build, \
                patch.object(runner.C, "CDLL") as loader:
            bridge = runner._build(Path("tmp"))
            cmd = build.call_args.args[0]
            self.assertIn("-DNATIVE_QWEN4_GDN_PARITY=1", cmd)
            self.assertIn("native_qwen4_gdn_chain.c", cmd)
            fn = loader.return_value.qwen4_gdn_parity
            self.assertEqual(fn.argtypes, [C.c_char_p]*3 + [C.POINTER(C.c_void_p), C.POINTER(C.c_int)])
            bridge("arrays", "accept")
            sources = [(runner.ROOT / f"qwen4_gdn_{s}.metal").read_bytes()
                       for s in ("pre", "step", "post")]
            fn.assert_called_once_with(*sources, "arrays", "accept")

    def test_unguarded_worker(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "watchdog"):
            runner.worker(None, None)

    def test_guarded_cli_preserves_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "output"

            def supervise(command, report):
                self.assertEqual(report, output / "guard.json")
                self.assertEqual(command[2:-1], ["--worker", root])
                runner.worker(*command[3:])

            argv = ["gdn", "--gpu", str(root), str(output)]
            with patch.object(sys, "argv", argv), patch.object(runner, "ROOT", root), \
                    patch.object(runner, "references", return_value=self.steps) as refs, \
                    patch.object(runner, "_build", return_value=lambda *_: 1), \
                    patch.object(runner, "require_guard"), patch.object(runner.signal, "signal"), \
                    patch.object(runner, "supervise", supervise):
                with self.assertRaisesRegex(SystemExit, "mismatch"):
                    runner.main()
                refs.assert_called_once_with(root, zero_start=True)
                with self.assertRaises(FileExistsError):
                    runner.main()
            report = json.loads((output / "parity.json").read_bytes())
            self.assertFalse(report["ok"])
            self.assertFalse(report["steps"][2]["accepted"])
            self.assertEqual(report["steps"][2]["core_mismatches"], 4096)
