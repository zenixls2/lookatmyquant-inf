"""CPU window lifecycle test with allocation/drain faults and real PLE IDs."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class ModelWindows(unittest.TestCase):
    def test_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / 'windows'
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-Wno-unused-parameter', '-Wl,-dead_strip', '-framework', 'Foundation',
                            'tests/qwen4/runtime/test_native_qwen4_model.m', 'native_qwen4_ple_ids.c',
                            '-o', exe], check=True)
            result = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
