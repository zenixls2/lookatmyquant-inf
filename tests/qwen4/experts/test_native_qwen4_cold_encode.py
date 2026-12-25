"""Link the complete encoder chain; run only against a CPU Metal mock."""
from pathlib import Path
import os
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
            key = 'NATIVE_QWEN4_FUSE_EXPERT_MID'
            for flag in (None, '0', '10', '1'):
                with self.subTest(flag=flag):
                    env = os.environ.copy()
                    env.pop(key, None)
                    if flag is not None:
                        env[key] = flag
                    fused = flag == '1'
                    run = subprocess.run([exe, 'fused' if fused else 'plain'], env=env,
                                         stderr=subprocess.PIPE, text=True, timeout=30)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stderr.count(key + '=1'), int(fused))


if __name__ == '__main__':
    unittest.main()
