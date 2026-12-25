"""Offline Metal compilation and optional host-only checkpoint snapshot checks."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from model_memory_probe import ROOT, SOURCES


@unittest.skipUnless(sys.platform == "darwin", "requires macOS")
class WholeExpertTests(unittest.TestCase):
    def test_whole_expert(self):
        upstream = Path.home() / "src/lookatmyquant"
        if not upstream.is_dir():
            self.skipTest("packed shader source checkout unavailable")
        prefix = Path(os.environ.get("LIBARCHIVE_PREFIX", "/opt/homebrew/opt/libarchive"))
        if not (prefix/"include/archive.h").exists() and "LIBARCHIVE_PREFIX" not in os.environ:
            prefix = Path("/opt/homebrew/anaconda3")
        flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "json-c"],
                                        text=True).split()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            exe = tmp / "whole"
            subprocess.run([sys.executable, ROOT/"generate_packed_expert_metal.py",
                            upstream, tmp/"packed_expert_metal_sources.h"], check=True)
            subprocess.run([
                "clang", "-O2", "-Wall", "-Wextra", "-Werror", "-DTENSOR_LIBRARY",
                "-fobjc-arc", "-fobjc-arc-exceptions", "-Wl,-dead_strip",
                "-I", ROOT, "-I", tmp, "-I", prefix/"include", Path(__file__).with_suffix(".m"),
                *(ROOT / name for name in SOURCES if name != "model_memory_probe.c"),
                "-L", prefix/"lib", f"-Wl,-rpath,{prefix}/lib", "-larchive", *flags,
                "-framework", "Foundation", "-framework", "Metal", "-o", exe,
            ], check=True)
            shader = tmp / "whole.metal"
            shader.write_bytes(subprocess.check_output([exe]))
            subprocess.run(["xcrun", "metal", "-c", shader, "-o", tmp/"whole.air"], check=True)
            for path in os.environ.get("INKLING_CPU_CHECKPOINTS", "").split(os.pathsep):
                if path:
                    with self.subTest(checkpoint=path):
                        subprocess.run([exe, Path(path).expanduser()], check=True)
