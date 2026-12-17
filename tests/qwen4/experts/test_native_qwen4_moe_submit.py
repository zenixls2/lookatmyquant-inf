"""Synthetic archive and CPU Metal mock, with real staging and encoding."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class MoeSubmitTest(unittest.TestCase):
    def test_overlap_scatter_reduction_and_fences(self):
        self.exercise(0)

    def test_t1_reduction_tail(self):
        self.exercise(1)

    def test_t1_profile(self):
        for tail in (0, 1):
            self.exercise(tail, profile=True)

    def exercise(self, tail, profile=False):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'moe_submit'
            objc = ('moe_submit', 'hot_encode', 'cold_submit', 'cold_encode', 'gu_input',
                    'route_project', 'project', 'rotate', 'swiglu', 'scatter', 'stage', 'reduce')
            c = ('cold', 'routes', 'route_stage', 'route_layout')
            subprocess.run(['clang', '-I', str(ROOT), '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                            f'-DNATIVE_QWEN4_T1_REDUCE_TAIL={tail}',
                            *(['-DNATIVE_QWEN4_PROFILE=1'] if profile else []),
                            '-framework', 'Metal', '-framework', 'Foundation',
                            *(f'native_qwen4_{m}.m' for m in objc),
                            *(f'native_qwen4_{m}.c' for m in c),
                            'tests/qwen4/experts/test_native_qwen4_moe_submit.m', '-o', exe],
                           cwd=ROOT, check=True)
            output = subprocess.run([exe], check=True, timeout=30, capture_output=True, text=True)
            lines = [line for line in output.stderr.splitlines() if line.startswith('qwen4_t1_profile ')]
            if not profile:
                self.assertEqual(lines, [])
                return
            calls = 40 if tail else 10
            expected = {'hot_encode': calls, 'reduce_encode': calls,
                        'cold_stage_submit_wait': calls * 4 // 5, 'hot_wait': calls * 4 // 5}
            if not tail:
                expected['reduce_wait'] = calls
            self.assertEqual(len(lines), len(expected))
            for line in lines:
                fields = dict(pair.split('=') for pair in line.split()[1:])
                self.assertEqual(int(fields['calls']), expected.pop(fields['stage']))
                self.assertGreater(int(fields['host_ns']), 0)


if __name__ == '__main__':
    unittest.main()
