"""CPU-only prefix callback test with mock buffers, blit and HC encoders."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class HCBlock(unittest.TestCase):
    def test_callback(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "block"
            subprocess.run([
                "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                "native_qwen4_hc_block.m", "test_native_qwen4_hc_block.m",
                "-framework", "Foundation", "-o", exe,
            ], cwd=Path(__file__).resolve().parent, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
