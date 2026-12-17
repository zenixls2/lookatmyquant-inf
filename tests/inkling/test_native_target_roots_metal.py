"""Offline shader compilation and CPU/GPU fixture for direct target roots."""
import ast
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from tests import ROOT

SOURCES = (
    "native_target_roots_metal.m", "native_dense_projection_metal.m",
    "tests/inkling/test_native_target_roots_metal.m", "head_forward.c", "embed_forward.c",
    "tensor_init.c", "tensor_bytes.c", "tensor_numeric.c",
)


def build(directory):
    flags = subprocess.check_output(["pkg-config", "--cflags", "json-c"], text=True).split()
    for name in SOURCES[:2]:
        expanded = subprocess.check_output(
            ["xcrun", "clang", *flags, "-E", "-P", str(ROOT / name)], text=True)
        body = expanded.split("static NSString *const source = @", 1)[1]
        literals = re.match(r'\s*((?:"(?:\\.|[^"\\])*"\s*)+);', body).group(1)
        source = "".join(ast.literal_eval(x) for x in re.findall(r'"(?:\\.|[^"\\])*"', literals))
        metal = directory / Path(name).with_suffix(".metal")
        metal.write_text(source)
        subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-c", "-fno-fast-math",
                        str(metal), "-o", str(metal.with_suffix(".air"))], check=True)
    executable = directory / "fixture"
    subprocess.run(["xcrun", "clang", "-I", str(ROOT), *flags, "-fobjc-arc", "-O2",
                    "-framework", "Metal", "-framework", "Foundation",
                    *[str(ROOT / name) for name in SOURCES], "-o", str(executable)], check=True)
    return executable


class TestTargetRoots(unittest.TestCase):
    def test_cpu_and_offline_compile(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([str(build(Path(directory)))], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--gpu"]:
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([str(build(Path(directory))), "--gpu"], check=True)
    else:
        unittest.main()
