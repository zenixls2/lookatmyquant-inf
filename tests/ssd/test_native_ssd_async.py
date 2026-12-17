"""CPU-only async staging contract tests and optional real-read overlap benchmark.

python3 -m tests.ssd.test_native_ssd_async
python3 -m tests.ssd.test_native_ssd_async --bench

The benchmark uses F_NOCACHE archive reads, no hot cache, and actual independent
index scoring on the calling thread. It reports observed overlap, not a guaranteed
speedup, and does not claim device-level physical-byte telemetry.
"""
from pathlib import Path
import subprocess
import sys
import tempfile

from tests import ROOT


def main():
    with tempfile.TemporaryDirectory(prefix="native-ssd-async-") as directory:
        executable = Path(directory) / "async"
        subprocess.run([
            "clang", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-pthread",
            "-I", str(ROOT), str(ROOT / "native_ssd_slot.c"),
            str(ROOT / "tests/ssd/test_native_ssd_async.c"), "-o", str(executable),
        ], check=True)
        subprocess.run([str(executable), *sys.argv[1:]], check=True)


if __name__ == "__main__":
    main()
