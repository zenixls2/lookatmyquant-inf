"""CPU-only staging with a host-backed mock device and synthetic archive."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


class NativeQwen4StageTests(unittest.TestCase):
    def test_host_staging(self):
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build) as directory:
            exe = Path(directory) / "stage"
            subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", ROOT / "native_qwen4_cold.c",
                            ROOT / "native_qwen4_stage.m", ROOT / "test_native_qwen4_stage.m",
                            "-o", exe], check=True)
            subprocess.run([exe], check=True, timeout=30)
