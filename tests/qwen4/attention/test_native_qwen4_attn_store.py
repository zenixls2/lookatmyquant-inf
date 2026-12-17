"""CPU-only mock buffers: compare every packed binding with the split checkpoint."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tests.qwen4.attention.test_native_qwen4_attn_index import MODEL, FORMATS, fixture, spans


class AttentionStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "store"
        subprocess.run(["clang", "-I", str(ROOT), "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                        "-framework", "Foundation", "native_qwen4_attn_index.m",
                        "tests/qwen4/attention/test_native_qwen4_attn_store.m", "-o", cls.exe], cwd=ROOT, check=True)

    def check_store(self, root, layers):
        packed = [n for i in range(layers)
                  for k, (_, n) in spans(root / f"layer_{i:02}_packed.safetensors").items()
                  if k.startswith(("lin.linear_attn.", "lin.self_attn."))]
        steering = sum(n for k, (_, n) in spans(root / "steering.safetensors").items()
                       if (k.startswith("lora.") and (".linear_attn." in k or ".self_attn." in k))
                       or k.endswith((".self_attn.q_norm.weight", ".self_attn.k_norm.weight")))
        tables = spans(root / "luts.safetensors")
        lut = sum(tables[k][1] for k in FORMATS[:5])
        subprocess.run([self.exe, root, *map(str, (layers, sum(packed), steering, lut, max(packed)))],
                       check=True)

    def test_sparse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            self.check_store(root, 4)

    @unittest.skipUnless(MODEL.is_dir(), "Qwen4 split model unavailable")
    def test_installed(self):
        self.check_store(MODEL, 40)


if __name__ == "__main__":
    unittest.main()
