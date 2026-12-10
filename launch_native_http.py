"""Launch the standalone HTTP server with an explicitly validated kernel config."""
import argparse
import os
from pathlib import Path

from bench_native_target_checkpoint import benchmark_environment, DEFAULT_KERNEL_CONFIG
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
    env, flags = benchmark_environment("optimized", args.kernel_config)
    executable = str(args.build_dir.expanduser().resolve() / "native-owned-http")
    print(f"Loaded {len(flags)} kernel settings from {args.kernel_config}", flush=True)
    os.execve(executable, [executable, str(args.checkpoint.expanduser().resolve()),
                          args.model, str(args.port), str(args.context),
                          str(args.prefill_width)], env)


if __name__ == "__main__":
    main()
