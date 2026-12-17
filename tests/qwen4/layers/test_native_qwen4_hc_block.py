"""CPU-only prefix callback test with mock buffers, blit and HC encoders."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


class HCBlock(unittest.TestCase):
    def test_callback(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "block"
            subprocess.run([
                "clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                "native_qwen4_hc_block.m", "tests/qwen4/layers/test_native_qwen4_hc_block.m",
                "-framework", "Foundation", "-o", exe,
            ], cwd=ROOT, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
