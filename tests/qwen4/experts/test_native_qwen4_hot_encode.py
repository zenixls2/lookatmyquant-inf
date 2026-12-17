"""Real hot store and encoder chain, synthetic payloads and CPU Metal mocks."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class HotEncodeTest(unittest.TestCase):
    def test_resident_scatter(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'hot_encode'
            modules = ('hot_encode', 'gu_input', 'cold_encode', 'route_project',
                       'project', 'rotate', 'swiglu', 'scatter')
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            *(f'native_qwen4_{name}.m' for name in modules),
                            'tests/qwen4/experts/test_native_qwen4_hot_encode.m', '-o', exe],
                           cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
