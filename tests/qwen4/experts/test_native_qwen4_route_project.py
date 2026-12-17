"""Real public project encoder with mock Metal objects; CPU only."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class RouteProjectTest(unittest.TestCase):
    def test_dispatch_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'route-project'
            subprocess.run(['clang', '-I', str(ROOT), '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', '-framework', 'Metal',
                            'native_qwen4_project.m', 'native_qwen4_route_project.m',
                            'tests/qwen4/experts/test_native_qwen4_route_project.m', '-o', exe],
                           cwd=ROOT, check=True)
            subprocess.run([exe], check=True, timeout=30)
