"""Build the standalone checkpoint binding library and CPU-only real-model fixture."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from model_memory_probe import ROOT, SOURCES
from build_native_decoder_layer_metal import SOURCES as METAL_SOURCES
from native_build_config import compiler_flags
DEFAULT_CHECKPOINT = (
    Path.home() / ".lmstudio/models/shinmegamiboson/"
    "Inkling-2-Mini-LookAtMyQuant-3.9GB"
)


def build(directory, upstream):
    prefix = Path(os.environ.get("LIBARCHIVE_PREFIX", "/opt/homebrew/opt/libarchive"))
    flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "json-c"], text=True).split()
    common = ["clang", "-I", str(ROOT), *compiler_flags(), "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DTENSOR_LIBRARY",
              "-I" + str(prefix / "include"), "-I" + str(directory)]
    host = [str(ROOT / name) for name in SOURCES if name != "model_memory_probe.c"]
    link = ["-L" + str(prefix / "lib"), "-Wl,-rpath," + str(prefix / "lib"), "-larchive", *flags]
    subprocess.run([sys.executable, str(ROOT / "generate_packed_expert_metal.py"), str(upstream),
                    str(directory / "packed_expert_metal_sources.h")], check=True)
    plan = str(ROOT / "native_decoder_layer_checkpoint.c")
    library = directory / "libnative_layer_checkpoint.dylib"
    subprocess.run([*common, "-dynamiclib", "-fobjc-arc", "-fobjc-arc-exceptions", plan,
                    str(ROOT / "native_decoder_layer_checkpoint.m"),
                    str(ROOT / "native_model_checkpoint.c"), str(ROOT / "native_model_checkpoint.m"),
                    str(ROOT / "native_ssd_slot.c"),
                    str(ROOT / "native_ssd_adaptive.c"), str(ROOT / "native_ssd_stream_metal.m"),
                    str(ROOT / "native_ssd_feature_predictor.c"),
                    *[str(ROOT / name) for name in METAL_SOURCES], *host, *link,
                    "-framework", "Foundation", "-framework", "Metal", "-o", str(library)], check=True)
    fixture = directory / "layer-checkpoint"
    subprocess.run([*common, plan, str(ROOT / "tests/inkling/test_native_decoder_layer_checkpoint.c"),
                    *host, *link, "-o", str(fixture)], check=True)
    prepare = directory / "layer-checkpoint-metal"
    subprocess.run([*common, "-fobjc-arc", str(ROOT / "tests/inkling/test_native_decoder_layer_checkpoint_metal.m"),
                    str(library), *flags, "-framework", "Foundation", "-framework", "Metal",
                    "-o", str(prepare)], check=True)
    model_fixture = directory / "model-checkpoint"
    subprocess.run([*common, plan, str(ROOT / "native_model_checkpoint.c"),
                    str(ROOT / "tests/inkling/test_native_model_checkpoint.c"),
                    *[str(ROOT / name) for name in ("native_model_schedule.c", "native_inference_cache.c", "kv_slab.c", "array_layout.c")],
                    *host, *link, "-o", str(model_fixture)], check=True)
    visit = directory / "layer-visit-checkpoint"
    oracle = ("native_attention_forward.c", "conv_forward.c", "packed_linear_forward.c",
              "native_gqa_reference.c", "native_norm_reference.c", "message_gate_forward.c",
              "block_attention_residual.c", "packed_moe_forward.c", "packed_expert_forward.c",
              "moe_router_forward.c")
    subprocess.run([*common, "-fobjc-arc", str(ROOT / "tests/inkling/test_native_layer_visit_checkpoint.m"),
                    *[str(ROOT / name) for name in oracle], str(library), *flags,
                    "-framework", "Foundation", "-framework", "Metal", "-o", str(visit)], check=True)
    return library, fixture


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path.home() / "src/lookatmyquant")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    library, fixture = build(args.output, args.upstream)
    if args.cpu:
        subprocess.run([str(fixture), str(args.checkpoint.expanduser())], check=True)
        subprocess.run([str(args.output / "model-checkpoint"), str(args.checkpoint.expanduser())], check=True)
