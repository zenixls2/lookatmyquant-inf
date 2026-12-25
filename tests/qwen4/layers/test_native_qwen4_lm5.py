"""Offline Metal compilation and CPU-only LM5 configuration/encoder fixture."""
from pathlib import Path
from importlib.util import find_spec
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tests import ROOT
import parity_native_qwen4_lm5 as parity
import qwen4_lm5_guard as guard


class NativeLM5Tests(unittest.TestCase):
    def test_offline_build_and_mock_encode(self):
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build) as directory:
            tmp = Path(directory)
            parity.build(tmp)
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            ROOT / "native_qwen4_lm5.m", ROOT / "tests/qwen4/layers/test_native_qwen4_lm5.m",
                            "-o", tmp / "cpu"], check=True)
            override = tmp / "enabled.json"
            override.write_text('{"NATIVE_QWEN4_LM5_T1": "1"}')
            subprocess.run([tmp / "cpu", override], cwd=ROOT, check=True)

    def test_guard_boundaries_and_lane(self):
        self.assertTrue(guard.safe((10 << 30) - 1, 1, 30))
        for sample in [(10 << 30, 1, 30), (1, 1, 29), (1, 2, 80), (1, 0, 80)]:
            self.assertFalse(guard.safe(*sample))
        with patch.object(subprocess, 'check_output', side_effect=[
                'AC Power', '1 1 python -u /tools/qwen4_corpus_worker.py']):
            with self.assertRaisesRegex(RuntimeError, 'occupied'):
                guard.check_lane()
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'supervision'):
                parity.worker(None, None, None, None)

    def test_unsafe_preflight_and_stale_report(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(Path, 'home', return_value=Path(directory)), \
                patch.object(guard, 'check_lane'), \
                patch.object(guard, 'system_state', return_value=(1, 29)), \
                patch.object(subprocess, 'Popen') as launch:
            report = Path(directory) / 'guard.json'
            with self.assertRaisesRegex(RuntimeError, 'Unsafe'):
                guard.supervise([], report)
            with self.assertRaises(FileExistsError):
                guard.supervise([], report)
            launch.assert_not_called()

    def test_guard_exit_race(self):
        for mode in ('exited', 'live', 'descendant', 'unsampled'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, \
                    patch.object(Path, 'home', return_value=Path(directory)), \
                    patch.object(guard, 'check_lane'), patch.object(guard.time, 'sleep'), \
                    patch.object(guard, 'system_state', return_value=(1, 50)), \
                    patch.object(guard, 'group_pids') as pids, \
                    patch.object(guard, 'footprint', return_value=1024), \
                    patch.object(guard.os, 'killpg', side_effect=PermissionError) as kill, \
                    patch.object(subprocess, 'Popen') as launch:
                report = Path(directory) / 'guard.json'
                child = launch.return_value
                child.pid, child.returncode = 77, 0
                pids.side_effect = [[77], [], [78] if mode=='descendant' else [], []]
                child.poll.side_effect = [None, None, 0, 0]
                if mode=='unsampled':
                    pids.side_effect = [[], []]
                    child.poll.side_effect = [None, 0]
                elif mode=='live':
                    child.wait.side_effect = [subprocess.TimeoutExpired('worker',.02), 0]
                    child.poll.side_effect = [None, None, None, None]
                if mode=='exited':
                    guard.supervise(['worker'],report)
                    kill.assert_not_called()
                else:
                    with self.assertRaisesRegex(RuntimeError, 'footprint'):
                        guard.supervise(['worker'],report)
                    if mode=='live':
                        child.kill.assert_called_once()
                self.assertEqual(json.loads(report.read_text())['completed'],mode=='exited')

    def test_artifact_gate(self):
        layers = list(range(17))
        good = dict(layer_indices=layers, fp32_values=417792, bit_differences=0,
                    reference_revision=parity.REVISION, full_model=False, mlx=parity.MLX,
                    config={parity.KEY: '1'}, packed_inputs_sha256='01' * 32)
        parity.validate(good, layers)
        for bad in [dict(bit_differences=1), dict(fp32_values=0),
                    dict(reference_revision='wrong'), dict(layer_indices=layers[:-1])]:
            with self.assertRaises(ValueError):
                parity.validate({**good, **bad}, layers)

    @unittest.skipUnless(find_spec('numpy'), 'NumPy required for CPU bit comparison')
    def test_cpu_bit_comparison(self):
        import numpy as np
        a = np.zeros((1, 8192), np.float32)
        b = a.copy()
        b[0, -1] = -0.
        self.assertEqual(parity.compare(a, b), 1)
        b[0, 0] = np.nan
        with self.assertRaises(ValueError):
            parity.compare(a, b)
