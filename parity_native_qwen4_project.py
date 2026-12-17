"""Guarded FP32 parity against two caller-supplied pinned cold RTR fixtures.

Each directory contains fixture.json, project.metal, x.bin, seven table files
and expected.bin. The referenced immutable cold archive must be accessible.
Both paths require contiguous codes then scales, GU IDs 4/5 and DN IDs 4/5/6.
Only the regenerated pinned source is compiled. No MLX or model loader needed.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile

from tools.exporters.export_qwen4_project import INPUTS, REVISION, project_source
from qwen4_lm5_guard import supervise

ROOT = Path(__file__).resolve().parent
SHAPES = {"gu": (1024, 2048), "dn": (2048, 512)}
# Internal dispatch IDs -> quarter bits per weight.
RATES = {3: 4, 4: 8, 5: 12, 6: 16, 12: 6, 13: 9, 14: 10, 15: 11, 16: 14, 17: 20}


def build(tmp):
    subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-dynamiclib",
                    "-framework", "Foundation", "-framework", "Metal",
                    ROOT / "native_qwen4_project.m", ROOT / "native_qwen4_route_project.m",
                    ROOT / "parity_native_qwen4_project.m",
                    "-o", tmp / "project.dylib"], check=True)


def read(path, *sizes):
    if not path.is_file() or path.stat().st_size not in sizes:
        raise ValueError(f"Invalid fixture file size: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(max(sizes) + 1)
    if len(data) not in sizes:
        raise ValueError(f"Changed fixture file: {path.name}")
    return data


def validate(meta, side, archive_size):
    m, n = SHAPES[side]
    if (meta["upstream_revision"] != REVISION or
            any(type(meta[k]) is not int or meta[k] != v
                for k, v in (("m", m), ("n", n), ("groups", 160)))):
        raise ValueError("Wrong revision, side or geometry")
    fids, records = meta["fids"], meta["records"]
    if (not isinstance(fids, list) or not isinstance(records, list) or
            len(fids) != 8 or len(records) != 8 or
            any(type(f) is not int or f not in RATES for f in fids)):
        raise ValueError("Expected eight cold RTR experts")
    intervals, keys = [], set()
    for r, f in zip(records, fids):
        if not isinstance(r["key"], str) or not r["key"] or r["key"] in keys:
            raise ValueError("Invalid or duplicate expert key")
        keys.add(r["key"])
        start, size, c, s = (r[k] for k in ("offset", "bytes", "codes", "scales"))
        if any(type(v) is not int or v < 0 for v in (start, size, c, s)):
            raise ValueError("Invalid record offsets")
        end = start + size
        code_end, scale_end = c + m*n*RATES[f]//32, s + 2*m
        if (size > 4 << 20 or end > archive_size or c % 4 or s % 2 or
                max(code_end, scale_end) > size or (c < scale_end and s < code_end) or
                any(start < b and a < end for a, b in intervals)):
            raise ValueError("Invalid or overlapping packed ranges")
        intervals.append((start, end))
    # Pinned _moe_kernel_fids expands periodic mixes to canonical slabs.
    compiled = set(fids)
    if max(compiled) >= 12 and 3 not in compiled:
        compiled.update(RATES.keys() - {3, 17})
    return sorted(compiled)


def validate_bridge(meta, side):
    m, n = SHAPES[side]
    for f, r in zip(meta["fids"], meta["records"]):
        if (f not in ((4, 5) if side == "gu" else (4, 5, 6)) or
                r["scales"] != r["codes"] + m*n*RATES[f]//32):
            raise ValueError(f"Unsupported {side} route bridge layout")


def fixture(upstream, directory, side):
    m, n = SHAPES[side]
    manifest = directory / "fixture.json"
    if manifest.stat().st_size > 65536:
        raise ValueError("Oversized fixture manifest")
    meta = json.loads(manifest.read_bytes())
    archive = Path(meta["archive"])
    if not archive.is_absolute() or not archive.is_file():
        raise ValueError("Expected absolute cold archive path")
    slab, codes, scales = bytearray(), [], []
    with archive.open("rb") as stream:
        compiled = validate(meta, side, os.fstat(stream.fileno()).st_size)
        validate_bridge(meta, side)
        source = project_source(upstream, n, compiled).encode()
        original = source.split(b"\n", 1)[1]
        if read(directory / "project.metal", len(original)) != original:
            raise ValueError("Fixture shader differs from pinned emitter")
        for r in meta["records"]:
            slab.extend(bytes(-len(slab) % 4096))
            codes.append((len(slab) + r["codes"]) // 4)
            scales.append((len(slab) + r["scales"]) // 2)
            payload = os.pread(stream.fileno(), r["bytes"], r["offset"])
            if len(payload) != r["bytes"]:
                raise ValueError("Short archive read")
            slab.extend(payload)
    x = read(directory / "x.bin", 8*n*2)
    expected = read(directory / "expected.bin", 8*m*4)
    if not all(math.isfinite(v) for v, in struct.iter_unpack("<f", expected)):
        raise ValueError("Nonfinite fixture output")
    periodic = max(compiled) >= 12
    tables = []
    for i, size in enumerate((4096, 4096, 4096, 131072, 65536, 131072,
                              8192 * (len(compiled) if periodic else 1))):
        # Absent tables in the pinned emitter use a 512-half placeholder.
        active = (i == 6) if periodic else i in compiled
        tables.append(read(directory / (INPUTS[6+i] + ".bin"), size, size if active else 1024))
    data = [x, bytes(slab), b"", *(struct.pack("<8I", *a) for a in
            (meta["fids"], codes, scales)), *tables, struct.pack("<8I", *range(8))]
    return source, data, expected


def compare(expected, actual):
    if not expected or len(expected) % 32 or len(actual) != 8*len(expected):
        raise ValueError("Incomplete parity output")
    counts = []
    for routes in range(1, 9):
        start = (routes-1)*len(expected)
        batch = actual[start:start+len(expected)]
        used = routes*len(expected)//8
        if batch[:used] != expected[:used]:
            raise ValueError(f"FP32 bit mismatch at {routes} routes")
        if batch[used:] != b"\xff"*(len(expected)-used):
            raise ValueError(f"Inactive row modified at {routes} routes")
        counts.append(used//4)
    return counts


def compare_paths(expected, output):
    size = 8*len(expected)
    result = {}
    for name, actual in (("direct", output[:size]), ("route_project", output[size:])):
        try:
            counts = compare(expected, actual)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        result[name] = dict(fp32_by_route=counts, fp32_values=sum(counts), bit_differences=0)
    return result


def require_guard():
    if (os.getppid() <= 1 or os.getenv("QWEN4_MEMORY_GUARD_PID") != str(os.getppid())
            or os.getsid(0) != os.getpid() or "QWEN4_LOCK_FD" not in os.environ
            or not os.path.samefile(int(os.environ["QWEN4_LOCK_FD"]),
                                    Path.home() / ".qwen4-gpu.lock")):
        raise RuntimeError("Direct watchdog supervision required")


def worker(upstream, gu, dn, tmp):
    require_guard()
    native = C.CDLL(str(tmp / "project.dylib")).project_fixture
    native.argtypes = [C.c_char_p, C.POINTER(C.c_char_p), C.POINTER(C.c_size_t),
                       C.c_uint, C.c_void_p]
    native.restype = C.c_int
    result = {}
    for side, directory in (("gu", gu), ("dn", dn)):
        source, data, expected = fixture(upstream, directory, side)
        digest = hashlib.sha256()
        for part in (source, *data, expected):
            digest.update(struct.pack("<Q", len(part)))
            digest.update(part)
        output = C.create_string_buffer(16*len(expected))
        require_guard()
        if not native(source, (C.c_char_p * 14)(*data), (C.c_size_t * 14)(*map(len, data)),
                      SHAPES[side][0], output):
            raise RuntimeError(f"{side} dispatch failed")
        result[side] = dict(compare_paths(expected, output.raw), fixture_sha256=digest.hexdigest())
    require_guard()
    with (tmp / "result.json").open("x") as out:
        json.dump(result, out)


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", required=True)
    for name in ("upstream", "gu", "dn", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.upstream, args.gu, args.dn)]
    args.output.mkdir(mode=0o700)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    build_root = ROOT / "build"
    build_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build_root) as directory:
        tmp = Path(directory)
        build(tmp)
        supervise([sys.executable, Path(__file__).resolve(), "--worker", *paths, tmp],
                  args.output / "guard.json")
        result = json.loads((tmp / "result.json").read_bytes())
        for side, (rows, _) in SHAPES.items():
            for name in ("direct", "route_project"):
                stats = result[side][name]
                if (stats["fp32_by_route"] != [rows*r for r in range(1, 9)]
                        or stats["fp32_values"] != rows*36 or stats["bit_differences"] != 0):
                    raise ValueError(f"Incomplete {side} {name} parity verification")
        with (args.output / "parity.json").open("x") as out:
            json.dump(dict(upstream_revision=REVISION, **result), out, indent=2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*map(Path, sys.argv[2:]))
    else:
        main()
