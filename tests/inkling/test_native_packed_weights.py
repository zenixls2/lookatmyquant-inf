"""CPU-only Inkling loader checks. INKLING_CPU_CHECKPOINTS accepts colon-separated paths."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from model_memory_probe import ROOT, SOURCES


class PackedWeightsTests(unittest.TestCase):
    def test_loader(self):
        prefix = Path(os.environ.get("LIBARCHIVE_PREFIX", "/opt/homebrew/opt/libarchive"))
        flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "json-c"],
                                        text=True).split()
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "loader"
            subprocess.run([
                os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Wextra",
                "-Werror", "-DTENSOR_LIBRARY", "-I", ROOT, "-I", prefix / "include",
                Path(__file__).with_suffix(".c"),
                *(ROOT / name for name in SOURCES if name != "model_memory_probe.c"),
                "-L", prefix / "lib", f"-Wl,-rpath,{prefix}/lib", "-larchive",
                *flags, "-lm", "-pthread", "-o", exe,
            ], check=True)
            subprocess.run([exe], check=True)
            root = Path(tmp) / "checkpoint"
            root.mkdir()
            (root / "config.json").write_text("{}")
            (root / "manifest.json").write_text('{"packed_sha256":{"luts.safetensors":"test"}}')
            (root / "luts.safetensors").write_bytes((8).to_bytes(8, "little") + b"{}      ")
            override = root / "luts.npz"
            override.write_bytes(b"excluded override")
            subprocess.run([exe, root, override], check=True)
            for path in os.environ.get("INKLING_CPU_CHECKPOINTS", "").split(os.pathsep):
                if path:
                    with self.subTest(checkpoint=path):
                        subprocess.run([exe, Path(path).expanduser()], check=True)
