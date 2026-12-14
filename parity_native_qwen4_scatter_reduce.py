"""Synthetic parity: python parity_native_qwen4_scatter_reduce.py --gpu UPSTREAM NEW_OUTPUT"""
import argparse
from array import array
import ast
import ctypes as C
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import signal
import struct
import subprocess
import sys
import tempfile

from qwen4_lm5_guard import supervise

ROOT = Path(__file__).resolve().parent
REVISION = "0abf32d8cfdf5a4c414297c353867d416ef0cd96"
MLX = "0.32.5"
MODEL = "runtime_mlx/qwen4/model.py"
H = 2048


def pinned_oracle(upstream):
    git = ["git", "--no-replace-objects", "-C", upstream]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError(f"Requires LookAtMyQuant {REVISION}")
    if version("mlx") != MLX:
        raise ValueError(f"Requires MLX {MLX}")
    source = subprocess.check_output([*git, "show", f"{REVISION}:{MODEL}"])
    # Preserve @mx.compile and execute only this definition, never module imports.
    fn, = [f for f in ast.parse(source).body
           if isinstance(f, ast.FunctionDef) and f.name == "_moe_reduce_c"]
    return compile(ast.Module(body=[fn], type_ignores=[]), MODEL, "exec")


def build(tmp):
    subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-dynamiclib",
                    "-framework", "Foundation", "-framework", "Metal",
                    ROOT / "native_qwen4_scatter.m", ROOT / "native_qwen4_reduce.m",
                    ROOT / "parity_native_qwen4_scatter_reduce.m",
                    "-o", tmp / "scatter_reduce.dylib"], check=True)


def fixture(rows):
    if rows not in range(1, 5):
        raise ValueError("Expected 1..4 rows")
    rng = random.Random(98137 + rows)
    expected = array("f", (rng.uniform(-8, 8) for _ in range(rows*8*H)))
    weights = array("f")
    shared = array("H")
    cold = []
    for row in range(rows):
        # Paired perturbations preserve the exact sum of one.
        weights.extend([.125]*4 + [(1-2**-13)/8, (1+2**-13)/8, .125, .125])
        shared.extend(struct.unpack("<HH", struct.pack("<f", rng.uniform(-1, 1)))[1]
                      for _ in range(H))
        base = row*8*H
        for slot in range(8):
            expected[base+slot*H:base+slot*H+4] = array("f", [0]*4)
        # Order-sensitive cancellation; BF16 midpoint before cancellation;
        # separate FP32 product rounding; BF16 midpoint after shared addition.
        for slot, value in enumerate((2**26, 1, -(2**26), 1)):
            expected[base+slot*H] = 8*value
        expected[base+1] = 8*(1+2**-8)
        expected[base+3*H+2] = -8
        expected[base+4*H+2] = 8*(1+2**-13)
        expected[base+7*H+3] = 8
        shared[row*H:row*H+4] = array("H", [0, 0xbf80, 0, 0x3c40])
        cold.extend(row*8 + (i+row) % 8 for i in (7, 0, 3, 5, 2))
    rng.shuffle(cold)
    routes = expected[:]
    packed = array("f")
    for slot in cold:
        packed.extend(expected[slot*H:(slot+1)*H])
        routes[slot*H:(slot+1)*H] = array("f", [float("nan")])*H
    return expected, array("I", cold), packed, routes, weights, shared


def compare(rows, expected, routes, oracle, output):
    for name, reference, actual, code, count in (
            ("routes", expected, routes, "I", rows*8*H),
            ("result", oracle, output, "H", rows*H)):
        a = memoryview(reference).cast("B").cast(code)
        b = memoryview(actual).cast("B").cast(code)
        if len(a) != count or len(b) != count:
            raise ValueError(f"Incomplete {name}")
        mask = 0x7f800000 if code == "I" else 0x7f80
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y or x & mask == mask:
                raise ValueError(f"{rows=} {name}[{i}] expected {x:#x}, got {y:#x}")
    return dict(rows=rows, fp32_values=rows*8*H, bf16_values=rows*H,
                fp32_bit_differences=0, bf16_bit_differences=0)


def require_guard():
    if (os.getppid() <= 1 or os.getenv("QWEN4_MEMORY_GUARD_PID") != str(os.getppid())
            or os.getsid(0) != os.getpid() or "QWEN4_LOCK_FD" not in os.environ
            or not os.path.samefile(int(os.environ["QWEN4_LOCK_FD"]),
                                    Path.home() / ".qwen4-gpu.lock")):
        raise RuntimeError("Direct watchdog supervision required")


def worker(upstream, tmp):
    require_guard()
    code = pinned_oracle(upstream)
    import mlx.core as mx
    if getattr(mx, "__version__", MLX) != MLX or not mx.metal.is_available():
        raise RuntimeError("Pinned Metal MLX required")
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    namespace = {"mx": mx}
    exec(code, namespace)
    native = C.CDLL(str(tmp / "scatter_reduce.dylib")).scatter_reduce_fixture
    native.argtypes = [C.c_char_p, C.c_char_p, C.c_size_t, C.c_size_t] + [C.c_void_p]*6
    native.restype = C.c_int
    sources = [(ROOT / f"qwen4_{op}.metal").read_bytes() for op in ("scatter", "reduce")]
    digest = hashlib.sha256()
    cases = []
    for rows in range(1, 5):
        require_guard()
        expected, slots, packed, routes, weights, shared = fixture(rows)
        for buf in (expected, slots, weights, shared):
            digest.update(buf)
        # Oracle sees pristine router order, never the native scatter result.
        x = mx.array(expected.tolist(), dtype=mx.float32).reshape(rows*8, H)
        w = mx.array(weights.tolist(), dtype=mx.float32).reshape(rows, 8)
        sh = mx.array(shared.tolist(), dtype=mx.uint16).view(mx.bfloat16).reshape(rows, H)
        y = namespace["_moe_reduce_c"](x, w, sh, rows, 8, H)
        if y.dtype != mx.bfloat16 or y.shape != (rows, H):
            raise ValueError("Invalid oracle output")
        oracle = array("H", y.view(mx.uint16).reshape(-1).tolist())
        output = array("H", [0xffff])*(rows*H)
        buffers = (slots, packed, routes, weights, shared, output)
        require_guard()
        if not native(*sources, rows, len(slots), *(b.buffer_info()[0] for b in buffers)):
            raise RuntimeError(f"Native dispatch failed: {rows=}")
        cases.append(compare(rows, expected, routes, oracle, output))
    require_guard()
    with (tmp / "result.json").open("x") as out:
        json.dump(dict(upstream_revision=REVISION, mlx=MLX, cases=cases,
                       fixture_sha256=digest.hexdigest()), out)


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    upstream = args.upstream.resolve(strict=True)
    pinned_oracle(upstream)
    args.output.mkdir(mode=0o700)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    build_root = ROOT / "build"
    build_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build_root) as directory:
        tmp = Path(directory)
        build(tmp)
        supervise([sys.executable, Path(__file__).resolve(), "--worker", upstream, tmp],
                  args.output / "guard.json")
        result = json.loads((tmp / "result.json").read_bytes())
        if result["cases"] != [dict(rows=r, fp32_values=r*8*H, bf16_values=r*H,
                                    fp32_bit_differences=0, bf16_bit_differences=0)
                               for r in range(1, 5)]:
            raise ValueError("Incomplete scatter/reduce parity")
        with (args.output / "parity.json").open("x") as out:
            json.dump(result, out, indent=2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*map(Path, sys.argv[2:]))
    else:
        main()
