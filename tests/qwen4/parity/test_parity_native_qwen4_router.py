"""Offline router bridge and watchdog CLI checks."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import parity_native_qwen4_router as runner
import qwen4_router_oracle as oracle
from tests.qwen4.parity.test_qwen4_router_oracle import CPU


def fixtures():
    cases = {}
    for name in runner.CASES:
        if name == "stable_witness":
            x, w = oracle._stable_witness()
        else:
            x, w = oracle._boundary(name == "rounded_tie")
            if name == "equal":
                x.fill(0)
        bits = [(a.view(np.uint32) >> 16).astype(np.uint16) for a in (x, w)]
        cases[name] = oracle.Case(*bits, *oracle._route(CPU, x, w))
    return cases


def bridge(x, w):
    a, b = [(bits.astype(np.uint32) << 16).view(np.float32) for bits in (x, w)]
    return oracle._route(CPU, a, b)


class RouterParityTest(unittest.TestCase):
    def test_success_and_ordered_ids(self):
        cases = fixtures()
        result = runner.compare(cases, bridge)
        self.assertTrue(result["ok"])
        self.assertEqual(result["cases"]["stable_witness"]["actual_ids"], list(range(8)))

        def broken(x, w):
            logits, probs, ids, weights = bridge(x, w)
            logits.view(np.uint32)[0, 0] ^= 0x80000000
            probs[0, 1] = np.nan
            ids[0, :2] = ids[0, 1::-1].copy()
            weights[0, 0] = np.inf
            return logits, probs, ids, weights

        report = runner.compare(cases, broken)
        self.assertFalse(report["ok"])
        self.assertEqual(report["cases"]["equal"], dict(
            logits_mismatches=1, probs_mismatches=1, ids_mismatches=2, weights_mismatches=1,
            reference_ids=list(range(8)), actual_ids=[1, 0, 2, 3, 4, 5, 6, 7]))
        json.dumps(report, allow_nan=False)

    def test_bad_witness_even_if_native_matches(self):
        cases = fixtures()
        cases["stable_witness"] = cases["equal"]
        self.assertFalse(runner.compare(cases, bridge)["ok"])

    def test_invalid_buffers(self):
        with self.assertRaisesRegex(ValueError, "stock.ids"):
            runner.compare(fixtures(), lambda x, w: (*bridge(x, w)[:2], np.zeros(8), None))

    def test_unguarded_worker(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "watchdog"):
            runner.worker(None, None, None)

    def test_guarded_cli_preserves_mismatch(self):
        cases = fixtures()
        module = MagicMock()
        manager = module.open_bridge.return_value
        manager.__enter__.return_value = bridge
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "output"

            def supervise(command, report):
                self.assertEqual(report, output / "guard.json")
                self.assertEqual(command[2:-1], ["--worker", root, root])
                runner.worker(*command[3:])
                module.open_bridge.assert_called_once_with(command[-1])
                manager.__exit__.assert_called_once()

            argv = ["router", "--gpu", str(root), str(root), str(output)]
            cases["stock"].weights.view(np.uint32)[0, 0] ^= 1
            with patch.object(sys, "argv", argv), patch.object(runner, "ROOT", root), \
                    patch.dict(sys.modules, {"qwen4_router_bridge": module}), \
                    patch.object(runner, "references", return_value=cases), \
                    patch.object(runner, "require_guard"), patch.object(runner.signal, "signal"), \
                    patch.object(runner, "supervise", supervise):
                with self.assertRaisesRegex(SystemExit, "mismatch"):
                    runner.main()
                with self.assertRaises(FileExistsError):
                    runner.main()
            report = json.loads((output / "parity.json").read_bytes())
            self.assertEqual(report, dict(upstream_revision=runner.REVISION, mlx=runner.MLX,
                                          layer=0, **runner.compare(cases, bridge)))
            self.assertEqual(report["cases"]["stock"]["weights_mismatches"], 1)
