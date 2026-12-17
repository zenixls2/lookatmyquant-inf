"""CPU command recording and offline Metal build only."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT


SHADER = ROOT / "qwen4_attn_lm5.metal"


class AttentionLM5(unittest.TestCase):
    def test_reference_mma(self):
        lab = (ROOT / "qwen4_lm5_t1.metal").read_text()
        body = lab[lab.index("const uint base"):lab.index("simdgroup_store(sum, activations, 8);")]
        shader = SHADER.read_text()
        self.assertIn(body.replace("tile = 0; tile < 64", "tile = begin; tile < end")
                      .replace("row * 320", "row * tiles * 5"), shader)
        self.assertIn("begin = split * tiles / splits;", shader)
        self.assertIn("end = (split + 1) * tiles / splits;", shader)
        self.assertIn("total = (xs[i * 256 + lane] + 0.0f) + total;", shader)

    def test_build_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-c", SHADER, "-o", path / "attn.air"], check=True)
            subprocess.run(["xcrun", "metallib", path / "attn.air", "-o",
                            path / "attn.metallib"], check=True)
            subprocess.run(["clang", "-I", str(ROOT), "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                            "-framework", "Foundation", "native_qwen4_attn_lm5.m",
                            "tests/qwen4/attention/test_native_qwen4_attn_lm5.m", "-o", path / "mock"],
                           cwd=ROOT, check=True)
            subprocess.run([path / "mock"], check=True)


if __name__ == "__main__":
    unittest.main()
