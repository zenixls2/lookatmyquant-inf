"""Host-only route stage: real pread pool, synthetic archive, mock Metal device."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class RouteStageTest(unittest.TestCase):
    def test_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'route-stage'
            subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                            '-framework', 'Foundation', 'native_qwen4_cold.c',
                            'native_qwen4_routes.c', 'native_qwen4_stage.m',
                            'native_qwen4_route_stage.c', 'test_native_qwen4_route_stage.m',
                            '-o', exe], cwd=Path(__file__).resolve().parent, check=True)
            subprocess.run([exe], check=True, timeout=30)
