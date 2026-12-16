"""Synthetic CPU bridge; no MLX import or model access."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import parity_native_qwen4_moe as runner
from parity_native_qwen4_moe import compare
from qwen4_moe_oracle import Case, patterns


def cases():
    slots = list(range(8)) + [-1] * 248
    result = {}
    for name, rows in patterns(slots, slots).items():
        ids = np.array(rows, np.uint32)
        x = np.full((len(rows), 4096), 0x3f80, np.uint16)[:, ::2]
        weights = np.full(ids.shape, .125, np.float32)
        routes = np.broadcast_to(ids[..., None], (*ids.shape, 2048)).astype(np.float32)
        result[name] = Case(x, ids, weights, x, routes, x)
    return result


class Bridge:
    def __init__(self, slots=8):
        self.hot = dict(layers=1, experts=8, slab_bytes=8192, sign_bytes=2048,
                        payload_bytes=10240, payload_preads=9)
        self.cold = dict(slots=slots, slot_bytes=4096, slab_bytes=4096*slots,
                         hits=0, misses=0, read_bytes=0)
        self.cache = []

    def stats(self):
        return self.hot, self.cold

    def __call__(self, x, ids, weights, shared):
        for a, t in zip((x, ids, weights, shared), (np.uint16, np.uint32, np.float32, np.uint16)):
            assert a.flags.c_contiguous and not a.flags.writeable and a.dtype == t
        for eid in np.unique(ids[ids >= 8]):
            if eid in self.cache:
                self.cold["hits"] += 1
            else:
                self.cold["misses"] += 1
                self.cold["read_bytes"] += 1024
                self.cache.append(eid)
                if len(self.cache) > self.cold["slots"]:
                    self.cache.pop(0)
        routes = np.empty((*ids.shape, 2048), np.float32)
        routes[:] = ids[..., None]
        return routes, shared.copy()


class CliTest(unittest.TestCase):
    def test_unguarded_worker(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "watchdog"):
            runner.worker(None, None, None)

    def test_worker_caps_before_references_and_checks_slots(self):
        mlx, module = MagicMock(), MagicMock()
        mlx.core.__version__ = runner.MLX
        manager = module.open_bridge.return_value

        def references(upstream, model):
            mlx.core.set_memory_limit.assert_called_with(8 << 30)
            return cases()

        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core, "qwen4_moe_bridge": module}), \
                patch.object(runner, "require_guard"), patch.object(runner, "version", return_value=runner.MLX), \
                patch.object(runner, "references", side_effect=references):
            tmp = Path(directory)
            manager.__enter__.return_value = Bridge(7)
            with self.assertRaisesRegex(ValueError, "eight cold slots"):
                runner.worker("upstream", "model", tmp)
            manager.__exit__.assert_called_once()
            self.assertFalse((tmp / "results.json").exists())
            manager.__enter__.return_value = Bridge()
            runner.worker("upstream", "model", tmp)
            module.open_bridge.assert_called_with("upstream", "model", tmp)
            self.assertEqual(json.loads((tmp / "results.json").read_bytes()),
                             dict(compare(cases(), Bridge()), reduce_tail=False))

    def test_cli_reports_before_mismatch_exit(self):
        for ok in (True, False):
            results = compare(cases(), Bridge())
            if not ok:
                results.update(ok=False, errors=["route mismatch"])
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                output = root / "output"

                def supervise(command, report):
                    self.assertEqual(command[2:-1], ["--worker", root, root])
                    self.assertEqual(report, output / "guard.json")
                    (command[-1] / "results.json").write_text(json.dumps(results))

                argv = ["moe", "--gpu", str(root), str(root), str(output)]
                with patch.object(sys, "argv", argv), patch.object(runner, "ROOT", root), \
                        patch.object(runner.signal, "signal"), patch.object(runner, "supervise", supervise):
                    if ok:
                        runner.main()
                    else:
                        with self.assertRaisesRegex(SystemExit, "mismatch"):
                            runner.main()
                    with self.assertRaises(FileExistsError):
                        runner.main()
                self.assertEqual(json.loads((output / "parity.json").read_bytes()),
                                 dict(**results, upstream_revision=runner.REVISION, mlx=runner.MLX,
                                      layer=0, metadata_sha256=runner.META))


class AdapterTest(unittest.TestCase):
    def test_persistent_and_small_slab(self):
        for slots in (2, 4, 8):
            report = compare(cases(), Bridge(slots))
            self.assertTrue(report["ok"], report)
            runs = report["runs"]
            self.assertEqual(runs["all_hot"]["cold_delta"]["read_bytes"], 0)
            self.assertEqual(runs["repeated_warm"]["cold_delta"]["hits"], 4 if slots >= 4 else 0)

    def test_bitwise_and_nonfinite(self):
        class Broken(Bridge):
            def __call__(self, *args):
                routes, final = super().__call__(*args)
                routes[0, 0, 0] = -0.0
                routes[0, 7, -1] = np.inf
                final[0, 0] = 0x7fc0
                return routes, final
        report = compare(cases(), Broken())
        self.assertFalse(report["ok"])
        self.assertEqual(report["runs"]["all_hot"]["route_mismatches"], [[1,0,0,0,0,0,0,1]])
        for message in ("route [0,7]", "nonfinite routes", "nonfinite final", "final bitwise"):
            self.assertIn(message, str(report["errors"]))

    def test_unexpected_reads(self):
        class Broken(Bridge):
            def __call__(self, *args):
                self.hot["payload_preads"] += 1
                self.cache.clear()
                self.cold["read_bytes"] += 1
                return super().__call__(*args)
        report = compare(cases(), Broken())
        for message in ("hot store changed", "all_hot: invalid cold", "unexpected warm read"):
            self.assertIn(message, str(report["errors"]))

    def test_invalid_reference_and_output(self):
        refs = cases()
        refs["all_hot"].weights[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite reference"):
            compare(refs, Bridge())

        class Broken(Bridge):
            def __call__(self, *args):
                routes, final = super().__call__(*args)
                return routes[:, ::-1], final
        with self.assertRaisesRegex(ValueError, "contiguous"):
            compare(cases(), Broken())
