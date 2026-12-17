"""Export pinned Qwen4 shared DenseStage Metal to stdout, without MLX.

Layer 0: run with --upstream PATH --columns 2048 --fids 11 for gate+up
and --columns 512 --fids 11 for down. IDs are the distinct internal
dispatch IDs, not one per matrix. Header: qwen4_shared_v1 columns fid_mask n_mats.

For one attention matrix use --attn-rows M --columns N --fids ID.
Header: qwen4_attn_v1 columns rows fid_mask.
ABI: dispatch qwen4_shared with 160 groups of 128 threads (256 for
4096/8192 attention rows; 32 per SIMD).
Buffers in order:
  0 rotated half x[n_mats, columns], 1 packed uint codes (+4 zero words),
  2 half scales per row, 3 half levels (64 per LM6, 256 per LM8, concatenate
  in matrix order; bind 512 dummy halves if empty), 4 uint dims[n_mats,8]:
  [fid, rows, words_per_row, code_off, scale_off, level_off, out_off, input_idx].
  Offsets count elements, not bytes. Gate/up have 512 rows each; down has 2048.
  5..10 half HT1/2/3 and RTR1/2/3 tables, 11 half scalar_luts (RTR4).
  RTR3 and RTR4 take 4096 raw halves each; bind placeholders for unused tables.
  12 uint meta = [total_out, n_mats, 160], 13 writable float y[total_out].

Only the non-M4, non-MPP T=1 path with shared RTR tables is exported.
Supported: RTR3/4 (5/6), LM6/8 (10/11). No RTR overrides, other formats,
prefill, rotations, LoRA, activation or gating. In the installed 40-layer
split, layer 1 gate (NVFP4R) and layer 8 up (LM5) prevent gate+up fusion;
their partners can use --n-mats 1. Neither missing format is a DenseStage.
"""
import argparse
from pathlib import Path
import sys
import ast
import subprocess
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.exporters.export_qwen4_project import REVISION


INPUTS = ("x codes scales levels dims lut_ht1 lut_ht2 lut_ht3 lut_rtr1 "
          "lut_rtr2 lut_rtr3 scalar_luts meta").split()


def factory(upstream):
    path = "runtime_mlx/inkling/fast_kernels.py"
    source = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", upstream, "show", f"{REVISION}:{path}"],
        text=True)
    wanted = {"_RTR_ARGS", "_rtr_params", "_rtr_value", "_emit_rtr_tables",
              "_emit_rtr_bindings", "_emit_decode_ch16", "_make_dense_stage_kernel"}
    body = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            name = node.name
            node.decorator_list = []
        elif isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        else:
            continue
        if name in wanted:
            body.append(node)
            wanted.remove(name)
    if wanted:
        raise ValueError(f"Missing pinned emitter symbols: {sorted(wanted)}")
    namespace = dict(mx=SimpleNamespace(fast=SimpleNamespace(metal_kernel=lambda **kw: kw)))
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), namespace)
    return namespace["_make_dense_stage_kernel"]


def shared_source(upstream, columns, fids, n_mats=None):
    if type(columns) is not int or columns not in (512, 2048):
        raise ValueError("Expected 512 or 2048 columns")
    maximum = 2 if columns == 2048 else 1
    if n_mats is None:
        n_mats = maximum
    if type(n_mats) is not int or not 1 <= n_mats <= maximum:
        raise ValueError("Expected one down matrix or one/two gate/up matrices")
    return _source(upstream, columns, tuple(fids), n_mats, None)


def attn_source(upstream, columns, rows, fid):
    if (type(columns) is not int or type(rows) is not int or
            (columns, rows) not in ((2048, 512), (2048, 4096), (2048, 8192), (4096, 2048))):
        raise ValueError("Unexpected attention projection shape")
    return _source(upstream, columns, (fid,), 1, rows)


def _source(upstream, columns, fids, n_mats, attn_rows):
    if (not 1 <= len(fids) <= n_mats or
            any(type(f) is not int or f not in (5, 6, 10, 11) for f in fids) or
            len(set(fids)) != len(fids)):
        raise ValueError("Expected distinct internal RTR3/4 or LM6/8 IDs, at most one per matrix")
    # Only RTR3 among these formats uses the non-MPP threadgroup LUT.
    sg = 8 if attn_rows and attn_rows > 3072 else 4
    shader = factory(upstream)(columns, tuple(sorted(fids)), 1, rps=2, sg=sg,
                               stage_rtr=5 in fids, matrix_luts=False)
    if shader["input_names"] != INPUTS or shader["output_names"] != ["y"]:
        raise ValueError("Unexpected shared DenseStage ABI")
    types = ["half", "uint", "half", "half", "uint"] + ["half"] * 7 + ["uint"]
    params = [f"device const {t} *{name} [[buffer({i})]]"
              for i, (t, name) in enumerate(zip(types, INPUTS))]
    params.append("device float *y [[buffer(13)]]")
    for t, attr in (("uint3", "threadgroup_position_in_grid"),
                    ("uint", "simdgroup_index_in_threadgroup"),
                    ("uint", "thread_index_in_simdgroup")):
        params.append(f"{t} {attr} [[{attr}]]")
    mask = sum(1 << f for f in fids)
    header = (f"// qwen4_attn_v1 {columns} {attn_rows} {mask}\n" if attn_rows else
              f"// qwen4_shared_v1 {columns} {mask} {n_mats}\n")
    return (header +
            "#include <metal_stdlib>\nusing namespace metal;\n"
            f"#define N_MATS {n_mats}\n" + shader["header"] +
            "\nkernel void qwen4_shared(" + ",\n".join(params) + ") {\n" +
            shader["source"] + "\n}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--columns", type=int, required=True)
    parser.add_argument("--fids", type=int, nargs="+", required=True)
    parser.add_argument("--n-mats", type=int)
    parser.add_argument("--attn-rows", type=int)
    args = parser.parse_args()
    if args.attn_rows is not None:
        if len(args.fids) != 1 or args.n_mats not in (None, 1):
            parser.error("attention requires a single matrix and format")
        print(attn_source(args.upstream, args.columns, args.attn_rows, args.fids[0]), end="")
    else:
        print(shared_source(args.upstream, args.columns, args.fids, args.n_mats), end="")
