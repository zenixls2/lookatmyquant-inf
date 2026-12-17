"""Convenience launcher for the native HTTP server."""
import argparse
import os
from pathlib import Path

from tools.benchmarks.bench_native_target_checkpoint import DEFAULT_KERNEL_CONFIG
from build_native_target_checkpoint import DEFAULT_CHECKPOINT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--kernel-config", type=Path, default=DEFAULT_KERNEL_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", default="inkling-2-mini")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--prefill-width", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    executable = str(args.build_dir.expanduser().resolve() / "native-owned-http")
    os.execv(executable, [executable, f"--checkpoint={args.checkpoint.expanduser().resolve()}",
                          f"--model={args.model}", f"--port={args.port}",
                          f"--context={args.context}", f"--prefill-width={args.prefill_width}",
                          f"--kernel-config={args.kernel_config.expanduser().resolve()}"])


if __name__ == "__main__":
    main()
