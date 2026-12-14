"""Synthetic GU input parity: python parity_native_qwen4_gu_input.py --gpu UPSTREAM NEW_OUTPUT"""
from array import array
import argparse
import ctypes as C
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from parity_native_qwen4_cold_encode import MLX, definitions
from parity_native_qwen4_project import ROOT, REVISION, interrupted, require_guard
from qwen4_lm5_guard import supervise

WIDTH = 2048
CASES = ((1, (7,)), (1, (6, 3, 1, 7, 0, 2, 5, 4)), (2, (9, 7, 15)),
         (3, (23, 1, 17, 6)), (4, (31, 0, 26, 7, 24)),
         (4, (19, 31, 0, 9, 17, 25, 12, 4)))


def build(tmp):
    subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-dynamiclib",
                    "-framework", "Foundation", "-framework", "Metal",
                    ROOT / "native_qwen4_gu_input.m", ROOT / "parity_native_qwen4_gu_input.m",
                    "-o", tmp / "gu_input.dylib"], check=True)


def fixture(rows, slots):
    rng = random.Random(73019 + rows*100 + len(slots))
    # Construct finite BF16 bits directly, with varied exponents and signs.
    x = array("H", ((rng.getrandbits(1) << 15) | rng.randrange(115 << 7, 131 << 7)
                    for _ in range(rows*WIDTH)))
    signs = array("b", (rng.choice((-1, 1)) for _ in range(WIDTH)))
    return array("I", slots), x, signs


def oracle(ns, rows, x, signs):
    mx = ns["mx"]
    values = mx.array(x.tolist(), dtype=mx.uint16).view(mx.bfloat16).reshape(rows, WIDTH)
    layer_signs = mx.array(signs.tolist(), dtype=mx.int8)
    # Rotate all source rows independently of native job grouping and order.
    rotated = ns["_rot_apply_vec"](values, layer_signs, transpose=False).astype(mx.float16)
    if rotated.shape != (rows, WIDTH):
        raise ValueError("Invalid rotation shape")
    bits = array("H", rotated.view(mx.uint16).reshape(-1).tolist())
    if any(v & 0x7c00 == 0x7c00 for v in bits):
        raise ValueError("Nonfinite oracle")
    return bits


def compare(rows, slots, reference, output):
    if len(reference) != rows*WIDTH or len(output) != 9*WIDTH:
        raise ValueError("Incomplete GU input result")
    for job, slot in enumerate(slots):
        start = (slot//8)*WIDTH
        for col in range(WIDTH):
            expected, actual = reference[start+col], output[job*WIDTH+col]
            if expected != actual:
                raise ValueError(f"{rows=} {job=} {slot=} {col=}: {expected:#06x} != {actual:#06x}")
    if any(v != 0xffff for v in output[len(slots)*WIDTH:]):
        raise ValueError(f"GU input tail modified: {rows=} {slots=}")
    return dict(rows=rows, slots=list(slots), fp16_values=len(slots)*WIDTH,
                untouched_tail_values=(9-len(slots))*WIDTH, bit_differences=0)


def worker(upstream, tmp):
    require_guard()
    if version("mlx") != MLX or version("mlx-metal") != MLX:
        raise ValueError("Pinned MLX and mlx-metal required")
    code = definitions(upstream)
    require_guard()
    import mlx.core as mx
    if mx.__version__ != MLX or not mx.metal.is_available():
        raise RuntimeError("Pinned Metal MLX required")
    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    mx.set_default_device(mx.gpu)
    import numpy as np
    ns = dict(mx=mx, np=np, math=math, _ROT_P_CACHE={})
    for obj in code:
        exec(obj, ns)
    ns["L"] = SimpleNamespace(_factor=ns["_factor"], rot_apply=ns["rot_apply"])
    native = C.CDLL(str(tmp / "gu_input.dylib")).gu_input_fixture
    native.argtypes = [C.c_char_p, C.c_size_t, C.c_size_t] + [C.c_void_p]*4
    native.restype = C.c_int
    shader = (ROOT / "qwen4_gu_input.metal").read_bytes()
    digest, cases = hashlib.sha256(), []
    for rows, slots in CASES:
        require_guard()
        indices, x, signs = fixture(rows, slots)
        for buf in (indices, x, signs):
            digest.update(buf)
        reference = oracle(ns, rows, x, signs)
        mx.synchronize()
        output = array("H", [0])*(9*WIDTH)
        require_guard()
        if not native(shader, rows, len(slots),
                      *(b.buffer_info()[0] for b in (indices, x, signs, output))):
            raise RuntimeError(f"GU input dispatch failed: {rows=} {slots=}")
        cases.append(compare(rows, slots, reference, output))
    require_guard()
    with (tmp / "results.json").open("x") as out:
        json.dump(dict(upstream_revision=REVISION, mlx=MLX, cases=cases,
                       fixture_sha256=digest.hexdigest()), out)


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
        build(tmp)
        supervise([sys.executable, Path(__file__).resolve(), "--worker",
                   args.upstream.resolve(strict=True), tmp], args.output / "guard.json")
        result = json.loads((tmp / "results.json").read_bytes())
        expected = [dict(rows=r, slots=list(s), fp16_values=len(s)*WIDTH,
                         untouched_tail_values=(9-len(s))*WIDTH, bit_differences=0)
                    for r, s in CASES]
        if result["cases"] != expected or result["upstream_revision"] != REVISION or result["mlx"] != MLX:
            raise ValueError("Incomplete GU parity report")
        with (args.output / "parity.json").open("x") as out:
            json.dump(result, out, indent=2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*map(Path, sys.argv[2:]))
    else:
        main()
