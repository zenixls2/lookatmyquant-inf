"""Layer-0 parity: python parity_native_qwen4_cold_encode.py --gpu UPSTREAM NEW_OUTPUT

Use --fixtures DIR for a directory containing the pinned gu/ and dn/ fixtures.
Only the GU fixture supplies activations. DN consumes the oracle's own FP16
rotation. No model loader, model imports, reduction or full decode.
"""
import argparse
import ast
import ctypes as C
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from tools.exporters.export_qwen4_project import factory, INPUTS, project_source, REVISION
from parity_native_qwen4_project import (ROOT, SHAPES, interrupted, read, require_guard,
                                         validate, validate_bridge)
from qwen4_lm5_guard import supervise

from qwen4_parity_environment import MLX
MODEL = "1f52bb1fe448f6672f5f551c32af9628b73cdb0c"
META = "ba23ec7ea396910aed06881bef4f4b6dad46fac30fd9a58f8b149ddd473bfcb7"
ARCHIVE = "8736a125427d284231d26365f0e4e2dac699f4c9b2f045568791f9a13268026c"
FIXTURES = {"gu": "d5d98deb15b9d2241b1b6493de3358e0f17288cba9b0fd24f3a30a949aa826a5",
            "dn": "a0ddf02a1f17da92a9293eabf4ec2930e28e268c9eb9c57848f3acc87e9d5977"}
STAGES = (("gu_raw", 4096, "I"), ("gu_rot", 2048, "H"), ("mid", 1024, "H"),
          ("dn_in", 1024, "H"), ("dn_raw", 8192, "I"), ("dn_rot", 8192, "I"),
          ("scatter", 8192, "I"))
SIZE = sum(8*s for _, s, _ in STAGES)
COUNTS = (1, 8)


def build(tmp):
    modules = ("cold_encode", "project", "route_project", "rotate", "swiglu", "scatter")
    subprocess.run(["clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-dynamiclib",
                    "-framework", "Foundation", "-framework", "Metal",
                    *(ROOT / f"native_qwen4_{m}.m" for m in modules),
                    ROOT / "parity_native_qwen4_cold_encode.m", "-o", tmp / "cold.dylib"],
                   check=True)


def definitions(upstream):
    git = ["git", "--no-replace-objects", "-C", upstream]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Wrong upstream HEAD")
    result = []
    for path, names in (("runtime_cuda/qwen4/codec.py", {"unpack_signs_np"}),
                        ("runtime_mlx/lamq.py", {"_factor", "_ROT_SRC", "_rot", "rot_apply"}),
                        ("runtime_mlx/qwen4/model.py", {"_rot_apply_vec", "_pc_swiglu_c"})):
        src = subprocess.check_output([*git, "show", f"{REVISION}:{path}"])
        body = []
        for node in ast.parse(src).body:
            if isinstance(node, ast.FunctionDef):
                name = node.name
            elif isinstance(node, ast.Assign):
                name = getattr(node.targets[0], "id", None)
            else:
                continue
            if name in names:
                names.remove(name)
                body.append(node)
        if names:
            raise ValueError(f"Missing pinned definitions: {names}")
        result.append(compile(ast.Module(body=body, type_ignores=[]), path, "exec"))
    return result


def layout(experts, manifests):
    records, spans = [], []
    masks = [sum(1 << (int(fmt[-1])+2) for fmt, info in experts[side+"_formats"].items()
                 if not info.get("out_rot", True)) for side in ("gu", "dn")]
    for i in range(8):
        row = experts["cold_index"][str(i)]
        start = pos = row["offset"]
        parts = {}
        for part in row["parts"]:
            end = pos + part["nbytes"]
            parts[part["side"], part["name"]] = slice(pos, end)
            pos = end
        if pos-start != row["nbytes"] or pos > 8 << 20:
            raise ValueError("Invalid layer-0 record")
        packed = []
        for side in ("gu", "dn"):
            meta = manifests[side]
            rec, fid = meta["records"][i], meta["fids"][i]
            if (rec["key"] != str(i) or rec["offset"] != start or
                    rec["bytes"] != row["nbytes"] or row[side+"_fmt"] != f"rtr{fid-2}" or
                    any(start+rec[k] != parts[side, k].start for k in ("codes", "scales"))):
                raise ValueError(f"Mismatched expert {i} {side}")
            packed.extend((fid, (start+rec["codes"])//4, (start+rec["scales"])//2))
            for name, size in ([("s_out_bits", 128)] if side == "gu" else
                               [("s_in_bits", 64), ("s_out_bits", 256)]):
                span = parts[side, name]
                if span.stop-span.start != size:
                    raise ValueError("Invalid signs")
                packed.append(span.start)
        spans.append(parts)
        records.extend(packed)
    return records, spans, masks


def inputs(upstream, root):
    manifests, shaders, tables, kernels = {}, [], {}, {}
    emitter = factory(upstream)
    for side, (m, n) in SHAPES.items():
        folder = root / side
        path = folder / "fixture.json"
        if path.stat().st_size > 65536:
            raise ValueError("Oversized manifest")
        meta = manifests[side] = json.loads(path.read_bytes())
        fids = validate(meta, side, 184401920)
        validate_bridge(meta, side)
        source = project_source(upstream, n, fids).encode()
        original = source.split(b"\n", 1)[1]
        if read(folder / "project.metal", len(original)) != original:
            raise ValueError("Unexpected fixture shader")
        shaders.append(source)
        kernels[side] = emitter(n, tuple(fids), "t1", rps=4, sg=8)
        sizes = (1024, 1024, 1024, 131072, 65536, 131072, 8192)
        blobs = {k: read(folder / (k+".bin"), s) for k, s in zip(INPUTS[6:13], sizes)}
        tables[side] = list(blobs.values())
        blobs.update(x=read(folder / "x.bin", 16*n), expected=read(folder / "expected.bin", 32*m))
        if hashlib.sha256(b"".join(blobs[k] for k in sorted(blobs))).hexdigest() != FIXTURES[side]:
            raise ValueError(f"Wrong {side} fixture bytes")
        if side == "gu":
            x, anchor = blobs["x"], blobs["expected"]
    archive = Path(manifests["gu"]["archive"])
    if (not archive.is_absolute() or archive.name != "layer_00_cold.bin" or
            manifests["dn"]["archive"] != str(archive) or archive.stat().st_size != 184401920):
        raise ValueError("Expected matching layer-0 archives")
    metadata = read(archive.with_name("layer_00_meta.json"), 350412)
    if hashlib.sha256(metadata).hexdigest() != META:
        raise ValueError("Wrong model metadata")
    records, spans, masks = layout(json.loads(metadata)["experts"], manifests)
    # Hash the immutable archive in one pass, retaining only the small prefix
    # containing the eight experts. No unverified reread after hashing.
    with archive.open("rb") as f:
        slab = f.read(max(p["dn", "s_out_bits"].stop for p in spans))
        digest = hashlib.sha256(slab)
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != ARCHIVE:
        raise ValueError("Wrong model archive")
    shaders.extend((ROOT / f"qwen4_{s}.metal").read_bytes() for s in ("rotate", "swiglu", "scatter"))
    return SimpleNamespace(x=x, slab=slab, shaders=shaders, tables=tables, kernels=kernels,
                           anchor=anchor, records=records, spans=spans, masks=masks,
                           manifests=manifests)


def oracle(ns, case, count):
    mx, np = ns["mx"], ns["np"]

    def arr(data, dtype):
        return mx.array(np.frombuffer(data, dtype=dtype).copy())

    def project(side, x):
        # Independently repack just the active codes/scales. No native binding
        # offsets, job table, native scratch or DN fixture activation is used.
        args = [x.reshape(-1)]
        offsets = []
        for key, dtype, unit in (("codes", np.uint32, 4), ("scales", np.float16, 2)):
            data, off = bytearray(), []
            for parts in case.spans[:count]:
                off.append(len(data)//unit)
                data.extend(case.slab[parts[side, key]])
            args.append(arr(data, dtype))
            offsets.append(off)
        args.extend(mx.array(a, dtype=mx.uint32)
                    for a in (case.manifests[side]["fids"][:count], *offsets))
        args.extend(arr(a, np.float16) for a in case.tables[side])
        width = SHAPES[side][0]
        args.extend([mx.arange(count, dtype=mx.uint32),
                     mx.array([width, count, 1, 160], dtype=mx.uint32)])
        kernel = mx.fast.metal_kernel(**case.kernels[side])
        return kernel(inputs=args, grid=(160*256, 1, 1), threadgroup=(256, 1, 1),
                      output_shapes=[(count, width)], output_dtypes=[mx.float32])[0]

    def rotate(side, x, transpose):
        rows = []
        for i, parts in enumerate(case.spans[:count]):
            row = x[i:i+1]
            # All selected formats have out_rot=true in the pinned metadata.
            raw = case.slab[parts[side, "s_out_bits" if transpose else "s_in_bits"]]
            signs = ns["unpack_signs_np"](np.frombuffer(raw, np.uint8), x.shape[-1])
            rows.append(ns["_rot_apply_vec"](row, mx.array(signs, dtype=mx.float32), transpose))
        return mx.concatenate(rows)

    gu = project("gu", arr(case.x[:count*4096], np.float16))
    rotated = rotate("gu", gu, True).astype(mx.bfloat16)
    mid = ns["_pc_swiglu_c"](rotated, 512)
    dn_in = rotate("dn", mid, False).astype(mx.float16)
    dn = project("dn", dn_in)
    final = rotate("dn", dn, True)
    values = [gu, rotated, mid, dn_in, dn, final]
    mx.eval(*values)
    raw = []
    for a, dtype in zip(values, (mx.float32, mx.bfloat16, mx.bfloat16, mx.float16, mx.float32, mx.float32)):
        if a.dtype != dtype or not np.isfinite(np.asarray(a.astype(mx.float32))).all():
            raise ValueError("Invalid oracle dtype or nonfinite value")
        raw.append(np.asarray(a.view(mx.uint16) if dtype == mx.bfloat16 else a).tobytes())
    if raw[0] != case.anchor[:count*4096]:
        raise ValueError("GU oracle differs from pinned fixture")
    return raw


def compare(count, reference, actual):
    if count not in COUNTS or len(actual) != SIZE or len(reference) != 6:
        raise ValueError("Incomplete chain")
    routes = bytearray(b"\xff"*65536)
    for i, slot in enumerate((5, 0, 3, 6, 1, 4, 7, 2)[:count]):
        routes[slot*8192:(slot+1)*8192] = reference[-1][i*8192:(i+1)*8192]
    result, offset = {}, 0
    for (name, stride, code), ref in zip(STAGES, [*reference, routes]):
        if len(ref) != stride*(8 if name == "scatter" else count):
            raise ValueError(f"Incomplete {name}")
        expected = memoryview(ref.ljust(8*stride, b"\xff")).cast(code)
        got = memoryview(actual)[offset:offset+8*stride].cast(code)
        diff = [i for i, (a, b) in enumerate(zip(expected, got)) if a != b]
        result[name] = {"bit_mismatched_values": len(diff), "checked": len(expected)}
        if diff:
            i = diff[0]
            result[name].update(first=i, expected=hex(expected[i]), actual=hex(got[i]))
        offset += 8*stride
    return result


def worker(upstream, root, tmp):
    require_guard()
    if version("mlx") != MLX or version("mlx-metal") != MLX:
        raise ValueError("Pinned MLX and mlx-metal required")
    code = definitions(upstream)
    case = inputs(upstream, root)
    require_guard()
    import mlx.core as mx
    if mx.__version__ != MLX or not mx.metal.is_available():
        raise RuntimeError("Pinned Metal MLX required")
    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    mx.set_default_device(mx.gpu)
    import mlx.nn as nn
    import numpy as np
    ns = dict(mx=mx, nn=nn, np=np, math=math, _ROT_P_CACHE={})
    for obj in code:
        exec(obj, ns)
    ns["L"] = SimpleNamespace(_factor=ns["_factor"], rot_apply=ns["rot_apply"])
    native = C.CDLL(str(tmp / "cold.dylib")).cold_fixture
    native.argtypes = [C.POINTER(C.c_char_p), C.POINTER(C.c_char_p), C.POINTER(C.c_size_t),
                       C.POINTER(C.c_uint32), C.c_uint, C.c_uint32, C.c_uint32, C.c_void_p, C.c_size_t]
    native.restype = C.c_int
    data = [case.x, case.slab, *case.tables["gu"], *case.tables["dn"]]
    results = {}
    for n in COUNTS:
        require_guard()
        ref = oracle(ns, case, n)
        mx.synchronize()
        require_guard()
        out = C.create_string_buffer(SIZE)
        if not native((C.c_char_p*5)(*case.shaders), (C.c_char_p*16)(*data),
                      (C.c_size_t*16)(*map(len, data)), (C.c_uint32*72)(*case.records),
                      n, *case.masks, out, SIZE):
            raise RuntimeError(f"Native chain failed at count {n}")
        results[str(n)] = compare(n, ref, out.raw)
    require_guard()
    with (tmp / "results.json").open("x") as out:
        json.dump(results, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, action="store_true")
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixtures", type=Path, default=Path.home()/"kv-cache-validation/qwen4-project")
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory:
        tmp = Path(directory)
        build(tmp)
        supervise([sys.executable, Path(__file__).resolve(), "--worker",
                   args.upstream.resolve(strict=True), args.fixtures.resolve(strict=True), tmp],
                  args.output / "guard.json")
        results = json.loads((tmp / "results.json").read_bytes())
        passed = True
        for count in COUNTS:
            for name, stride, code in STAGES:
                info = results[str(count)][name]
                if info["checked"] != 8*stride//struct.calcsize(code):
                    raise ValueError("Incomplete comparison")
                passed &= info["bit_mismatched_values"] == 0
        with (args.output / "parity.json").open("x") as out:
            json.dump(dict(passed=passed, model_revision=MODEL, layer=0, archive_sha256=ARCHIVE,
                           metadata_sha256=META, upstream_revision=REVISION, mlx=MLX,
                           fixtures=FIXTURES, cases=results), out, indent=2)
        if not passed:
            raise SystemExit("Cold chain mismatch; see parity.json")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*map(Path, sys.argv[2:]))
    else:
        main()
