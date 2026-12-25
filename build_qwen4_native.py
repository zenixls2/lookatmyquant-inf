"""Build the Qwen4 decoder and shaders offline, without MLX or device access.

python3 build_qwen4_native.py --out build/qwen4 [--shaders-only]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from tools.exporters.export_qwen4_project import DEFAULT_UPSTREAM, pinned_revision, project_source
from tools.exporters.export_qwen4_shared import attn_source, shared_source


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
DENSE = {"rtr3": 5, "rtr4": 6, "lm6": 10, "lm8": 11}
ROUTED = {"rtr2": 4, "rtr3": 5, "rtr4": 6}


def variants(model):
    """Collect bank keys from the split metadata only, including cold experts."""
    shared, attention = set(), set()
    routed = {"gu": set(), "dn": set()}
    for i in range(40):
        path = model / f"layer_{i:02d}_meta.json"
        meta = json.loads(path.read_text())
        if meta["layer_idx"] != i or not meta["is_split"]:
            raise ValueError(f"Unexpected split layer: {path}")
        linears = meta["linears"]
        gate, up, down = (linears[f"mlp.shared_expert.{p}_proj"]["fmt"]
                          for p in ("gate", "up", "down"))
        # native_qwen4_shared_bank packs the ordinary partner alone when
        # the other projection has a dedicated NVFP4R or LM5 kernel.
        gu = (up,) if gate == "nvfp4r" else (gate,) if up == "lm5" else (gate, up)
        shared.add((2048, tuple(sorted({DENSE[f] for f in gu})), len(gu)))
        shared.add((512, (DENSE[down],), 1))

        names = (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                  "self_attn.o_proj") if i % 4 == 3 else
                 ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"))
        for name in names:
            p = linears[name]
            rows, columns = p["shape"]
            if p["fmt"] != "lm5":
                attention.add((columns, rows, DENSE[p["fmt"]]))

        experts = meta["experts"]
        for side, ids in routed.items():
            ids.update(ROUTED[f] for f in experts[f"{side}_formats"])
            ids.update(ROUTED[e[f"{side}_fmt"]] for e in experts["cold_index"].values())
    return sorted(shared), sorted(attention), routed


def sources(model, upstream):
    shared, attention, routed = variants(model)
    for path in sorted(ROOT.glob("qwen4_*.metal")):
        yield path.stem, path.read_text()
    # Also compile the two preprocessor variants used by native_qwen4_gu_input.
    for name in ("shared_down_input", "attn_out_input"):
        yield f"qwen4_{name}", (f"#define QWEN4_{name.upper()} 1\n" +
                                (ROOT / "qwen4_gu_input.metal").read_text())
    for columns, fids, count in shared:
        mask = sum(1 << f for f in fids)
        yield f"shared_{columns}_{mask}_{count}", shared_source(upstream, columns, fids, count)
    for columns, rows, fid in attention:
        yield f"attn_{columns}_{rows}_{1 << fid}", attn_source(upstream, columns, rows, fid)
    for side, columns in (("gu", 2048), ("dn", 512)):
        yield f"project_{side}", project_source(upstream, columns, sorted(routed[side]))


def build(out, model, upstream, shaders_only, compare_tail=False, diagnostic_dump=False):
    out.mkdir(parents=True, exist_ok=True)
    shaders = out / "shaders"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        revision = pinned_revision(upstream)
        print(f"Qwen4 upstream: {revision}")
        stage = Path(tmp)
        # Keep exported .metal files independently recompilable by downstream builds.
        for header in sorted(ROOT.glob("lamq_*.metalh")):
            (stage / header.name).write_bytes(header.read_bytes())
        for name, text in sources(model, upstream):
            src = stage / f"{name}.metal"
            src.write_text(text)
            air = stage / "shader.air"
            subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                            "-c", src, "-o", air], check=True)
            subprocess.run(["xcrun", "metallib", air, "-o", src.with_suffix(".metallib")],
                           check=True)
        if pinned_revision(upstream) != revision:
            raise ValueError("Upstream changed during shader export")
        shaders.mkdir(exist_ok=True)
        for path in stage.glob("*.metal*"):
            path.replace(shaders / path.name)
        print(f"Shaders: {shaders}")
        if not shaders_only:
            main = ROOT / "native_qwen4_main.m"
            main.resolve(strict=True)
            variants = [("native_qwen4", 1, 0)]
            if compare_tail:
                variants.extend([("native_qwen4_control", 0, 0), ("native_qwen4_profile", 1, 1)])
            for name, tail, profile in variants:
                exe = stage / name
                lib = stage / ("libqwen4_native" + name[len("native_qwen4"):] + ".dylib")
                flags = ["xcrun", "clang", "-O3", "-fobjc-arc", "-fblocks",
                                 "-DNATIVE_QWEN4_LM5_T1=1", f"-DNATIVE_QWEN4_T1_REDUCE_TAIL={tail}",
                                 f"-DNATIVE_QWEN4_PROFILE={profile}",
                                 f"-DNATIVE_QWEN4_DIAGNOSTIC_DUMP={int(diagnostic_dump)}",
                                 "-DNATIVE_QWEN4_STANDALONE=1"]
                units = sorted(p for p in ROOT.glob("native_qwen4_*.[mc]") if p != main)
                subprocess.run([*flags, "-dynamiclib", "-install_name", "@loader_path/"+lib.name,
                                *units, "-framework", "Foundation", "-framework", "Metal",
                                "-o", lib], check=True)
                subprocess.run([*flags, main, lib, "-framework", "Foundation", "-o", exe], check=True)
            for lib in stage.glob("libqwen4_native*.dylib"):
                lib.replace(out / lib.name)
            for name, _, _ in variants:
                print(f"Decoder: {(stage / name).replace(out / name)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/qwen4")
    parser.add_argument("--model", type=Path, default=os.getenv("QWEN4_SPLIT_MODEL", MODEL))
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shaders-only", action="store_true")
    mode.add_argument("--compare-tail", action="store_true",
                      help="Also build separate reduction control and instrumented T1 diagnostic")
    parser.add_argument("--diagnostic-dump", action="store_true",
                        help="Enable selected full-attention tensor capture in the standalone decoder")
    args = parser.parse_args()
    build(args.out, args.model, args.upstream, args.shaders_only, args.compare_tail,
          args.diagnostic_dump)
