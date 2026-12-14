"""Guarded Qwen4 T1 GDN chain parity: --gpu UPSTREAM OUTPUT."""
import argparse
import ctypes as C
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import numpy as np

from parity_native_qwen4_project import ROOT, interrupted, require_guard
from qwen4_gdn_oracle import MLX, REVISION, references
from qwen4_lm5_guard import supervise


ACCEPT = (True, True, False, True, True)
INPUTS = ("qkv", "z", "a", "b", "conv", "a_exp_neg", "dt_bias", "norm")
OUTPUTS = ("conv_in", "rec_in", "normalized", "y", "core", "conv_out", "rec_out", "core_bf16")
SHAPES = ((8192,), (4096,), (32,), (32,), (4, 8192), (32,), (32,), (128,),
          (3, 8192), (32, 128, 128), (8192,), (4096,), (4096,), (3, 8192), (32, 128, 128))


def _build(tmp):
    require_guard()
    dylib = tmp / "gdn.dylib"
    subprocess.run(["clang", "-O2", "-Wall", "-Wextra", "-Werror", "-fobjc-arc",
                    "-DNATIVE_QWEN4_GDN_PARITY=1",
                    "-dynamiclib", "-framework", "Metal", "-framework", "Foundation",
                    "native_qwen4_gdn_pre.m", "native_qwen4_gdn_post.m",
                    "native_qwen4_gdn_step.m", "native_qwen4_gdn_cache.m",
                    "native_qwen4_gdn_chain.c", "parity_native_qwen4_gdn.m", "-o", dylib],
                   cwd=ROOT, check=True)
    lib = C.CDLL(str(dylib))
    fn = lib.qwen4_gdn_parity
    fn.argtypes = [C.c_char_p] * 3 + [C.POINTER(C.c_void_p), C.POINTER(C.c_int)]
    fn.restype = C.c_int
    sources = [(ROOT / f"qwen4_gdn_{stage}.metal").read_bytes()
               for stage in ("pre", "step", "post")]

    def run(arrays, accept):
        require_guard()
        return fn(*sources, arrays, accept)

    return run


def _bf16(core):
    # Round finite FP32 to nearest BF16, ties to even, preserving signed zero.
    bits = core.view(np.uint32)
    words = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    if np.any((words & 0x7f80) == 0x7f80):
        raise ValueError("Nonfinite BF16 core")
    return words


def compare(steps, bridge):
    """Run one synchronous bridge(void **arrays, int *accept) and compare all stages."""
    if len(steps) != len(ACCEPT):
        raise ValueError("Expected five GDN attempts")
    arrays, expected = [], []
    position = 0
    for i, (s, accepted) in enumerate(zip(steps, ACCEPT)):
        if s.position != position or s.accepted is not accepted:
            raise ValueError(f"Invalid transaction at attempt {i}")
        position += int(accepted)
        for name, shape in zip(INPUTS + OUTPUTS[:-1], SHAPES, strict=True):
            a = getattr(s, name)
            if (not isinstance(a, np.ndarray) or a.dtype != np.float32 or a.shape != shape
                    or not a.flags.c_contiguous or not a.flags.aligned or not np.isfinite(a).all()):
                raise ValueError(f"Invalid GDN array {i}.{name}")
        if i == 0 and (s.conv_in.view(np.uint32).any() or s.rec_in.view(np.uint32).any()):
            raise ValueError("Expected zero initial histories")
        refs = [getattr(s, name) for name in OUTPUTS[:-1]] + [_bf16(s.core)]
        expected.append(refs)
        arrays.extend(getattr(s, name) for name in INPUTS)
        # Poison every independent destination so even missing zero-history
        # writes fail. Keep all allocations alive until the native call returns.
        arrays.extend(np.full_like(ref, 0x7fc0 if ref.dtype == np.uint16 else np.nan)
                      for ref in refs)
    pointers = (C.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
    if bridge(pointers, (C.c_int * len(ACCEPT))(*ACCEPT)) != 1:
        raise RuntimeError("Native GDN parity bridge failed")

    report = []
    ok = True
    for i, (s, refs) in enumerate(zip(steps, expected)):
        info = dict(position=s.position, accepted=s.accepted)
        for j, (name, ref) in enumerate(zip(OUTPUTS, refs)):
            actual = arrays[16*i + 8 + j]
            dtype = np.uint16 if name == "core_bf16" else np.uint32
            want, got = ref.view(dtype).ravel(), actual.view(dtype).ravel()
            bad = want != got
            count = int(np.count_nonzero(bad))
            info[name + "_mismatches"] = count
            if count:
                ok = False
                k = int(bad.argmax())
                info[name + "_first"] = dict(index=k, expected_bits=int(want[k]),
                                              actual_bits=int(got[k]))
        report.append(info)
    return dict(ok=ok, steps=report)


def worker(upstream, tmp):
    require_guard()
    steps = references(upstream, zero_start=True)
    results = compare(steps, _build(tmp))
    require_guard()
    with (tmp / "results.json").open("x") as out:
        json.dump(results, out, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, action="store_true")
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory:
        tmp = Path(directory)
        supervise([sys.executable, Path(__file__).resolve(), "--worker",
                   args.upstream.resolve(strict=True), tmp], args.output / "guard.json")
        results = json.loads((tmp / "results.json").read_bytes())
        with (args.output / "parity.json").open("x") as out:
            json.dump(dict(upstream_revision=REVISION, mlx=MLX, seed=42,
                           zero_start=True, **results), out, indent=2, allow_nan=False)
        if results["ok"] is not True:
            raise SystemExit("GDN mismatch; see parity.json")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*map(Path, sys.argv[2:]))
    else:
        main()
