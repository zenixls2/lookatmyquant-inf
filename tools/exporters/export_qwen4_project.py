"""Emit a standalone T=1 Qwen4 projection to stdout from pinned Git objects.

Example: python tools/exporters/export_qwen4_project.py --upstream PATH --columns 2048 \
    --fids 3 4 5 > build/project.metal
Use native v1 dispatch IDs, not serialized checkpoint or MLX IDs. Order determines
scalar LUT layout for mixed periodic formats. No runtime modules are imported.
"""
import argparse
import ast
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

# Historical parity scripts import REVISION as their fixed oracle.
REVISION = "0abf32d8cfdf5a4c414297c353867d416ef0cd96"
CURRENT_REVISION = "6d20b8939557bb0fba8fbeffd49f2e03d78d960b"
DEFAULT_UPSTREAM = Path(os.getenv("QWEN4_UPSTREAM", Path.home() / "src/lookatmyquant"))
# Specialize the emitter in the native ABI's numbering *before* deriving
# _RTR_FORMAT, _NEW_RTR and _LM_BITS. In 0.8.14 MLX 10/11 are periodic
# RTR, and 16/17 are LM6/8. Changing only the switch labels would leave
# the wrong decoders, row strides and level tables in the generated code.
NATIVE_IDS = dict(ht1=0, ht2=1, ht3=2, rtr1=3, rtr2=4, rtr3=5, rtr4=6,
                  nvfp4=7, lm4=8, lm5=9, lm6=10, lm8=11, rtr1p5=12,
                  rtr2p25=13, rtr2p5=14, rtr2p75=15, rtr3p5=16, rtr5=17)
INPUTS = ("x codes scales exp_fid exp_code_off exp_scale_off lut_ht1 lut_ht2 "
          "lut_ht3 lut_rtr1 lut_rtr2 lut_rtr3 scalar_luts expert_ids meta").split()


def pinned_revision(upstream):
    revision = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", upstream, "rev-parse", "--verify", "HEAD^{commit}"],
        text=True).strip()
    if revision not in (CURRENT_REVISION, REVISION):
        raise ValueError(f"Unsupported Qwen4 upstream HEAD {revision}; expected {CURRENT_REVISION} or {REVISION}")
    return revision


def emitter(upstream, *, dense):
    revision = pinned_revision(upstream)
    namespace = dict(math=math, mx=SimpleNamespace(
        fast=SimpleNamespace(metal_kernel=lambda **kw: kw)))

    def load(path, symbols):
        source = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", upstream, "show", f"{revision}:{path}"],
            text=True)
        wanted = set(symbols.split())
        body = []
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                name = node.name
                node.decorator_list = []
            elif isinstance(node, ast.Assign):
                name = getattr(node.targets[0], "id", None)
            elif isinstance(node, ast.AnnAssign):
                name = getattr(node.target, "id", None)
            else:
                continue
            if name in wanted:
                body.append(node)
                wanted.remove(name)
        if wanted:
            raise ValueError(f"Missing pinned emitter symbols: {sorted(wanted)}")
        exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), namespace)

    current = revision == CURRENT_REVISION
    metadata = "PERIODIC_RTR_KSEQ CUSTOM_RTR_FORMATS rtr_wpr"
    kernels = "HASH_MULT_HEX _TrellisWindow"
    symbols = "_RTR_FORMAT _NEW_RTR _rtr_value _rtr_params _emit_rtr_bindings _emit_decode_ch16"
    if current:
        namespace["FMT_ID"] = NATIVE_IDS.copy()
        metadata += " HASH_MULT_U32"
        kernels += " _LM_BITS"
        symbols += " _emit_dense_row_loop" if dense else " _moe_lut_binding"
    else:
        symbols += " FMT_ID"
    if dense:
        symbols += " _RTR_ARGS _emit_rtr_tables _make_dense_stage_kernel"
    else:
        symbols += " _trellis_wpr _moe_scalar_fids _moe_scalar_lut _make_unified_moe_kernel"
    load("runtime_cuda/format_metadata.py", metadata)
    load("runtime_mlx/inkling/kernels.py", kernels)
    load("runtime_mlx/inkling/fast_kernels.py", symbols)
    return namespace["_make_dense_stage_kernel" if dense else "_make_unified_moe_kernel"]


def factory(upstream):
    return emitter(upstream, dense=False)


def project_source(upstream, columns, fids):
    if type(columns) is not int or columns not in (512, 2048):
        raise ValueError("Expected 512 or 2048 columns")
    fids = tuple(fids)
    if not fids or any(type(f) is not int or f not in (*range(7), *range(12, 18))
                       for f in fids) or len(set(fids)) != len(fids):
        raise ValueError("Expected distinct internal HT/RTR dispatch IDs")
    shader = factory(upstream)(columns, fids, "t1", rps=4, sg=8)
    if shader["input_names"] != INPUTS or shader["output_names"] != ["y"]:
        raise ValueError("Unexpected projection ABI")
    types = ["half", "uint", "half", "uint", "uint", "uint"] + ["half"] * 7 + ["uint"] * 2
    params = [f"device const {t} *{name} [[buffer({i})]]"
              for i, (t, name) in enumerate(zip(types, INPUTS))]
    params.append("device float *y [[buffer(15)]]")
    for t, attr in (("uint3", "threadgroup_position_in_grid"),
                    ("uint", "simdgroup_index_in_threadgroup"),
                    ("uint", "thread_index_in_simdgroup")):
        params.append(f"{t} {attr} [[{attr}]]")
    mask = sum(1 << f for f in fids)
    return (f"// qwen4_project_v1 {columns} {mask}\n"
            "#include <metal_stdlib>\nusing namespace metal;\n" + shader["header"] +
            "\nkernel void qwen4_project(" + ",\n".join(params) + ") {\n" +
            shader["source"] + "\n}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--columns", type=int, required=True)
    parser.add_argument("--fids", type=int, nargs="+", required=True)
    args = parser.parse_args()
    print(project_source(args.upstream, args.columns, args.fids), end="")
