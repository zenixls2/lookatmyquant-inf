"""Link the complete encoder chain; run only against a CPU Metal mock."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class ColdEncodeTest(unittest.TestCase):
    def test_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'cold_encode'
            modules = ('cold_encode', 'route_project', 'project', 'rotate', 'swiglu', 'scatter')
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            *(f'native_qwen4_{name}.m' for name in modules),
                            'tests/qwen4/experts/test_native_qwen4_cold_encode.m', '-o', exe],
                           cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
