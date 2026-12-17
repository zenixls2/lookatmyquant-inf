"""Link the real reader and encoder stack. Only synthetic CPU mocks run."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class ColdSubmitTest(unittest.TestCase):
    def test_submit(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'submit'
            objc = ('cold_submit', 'cold_encode', 'gu_input', 'route_project',
                    'project', 'rotate', 'swiglu', 'scatter', 'index', 'stage')
            c = ('cold', 'routes', 'route_stage', 'route_layout')
            subprocess.run(['clang', '-I', str(ROOT), '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                            '-framework', 'Metal', '-framework', 'Foundation',
                            *(f'native_qwen4_{m}.m' for m in objc),
                            *(f'native_qwen4_{m}.c' for m in c),
                            'tests/qwen4/experts/test_native_qwen4_cold_submit.m', '-o', exe],
                           cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
