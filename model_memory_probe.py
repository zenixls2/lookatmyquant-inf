"""Compile and run the opt-in macOS initialized-model memory probe once."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCES = (
    "model_memory_probe.c", "initialized_model.c", "model_weights.c",
    "decoder_init.c", "embed_init.c", "head_init.c", "global_init.c",
    "moe_router_init.c", "conv_init.c", "attention_init.c", "expert_init.c",
    "linear_init.c", "lut_init.c", "message_gate_init.c", "fast_gate_init.c",
    "dense_stage_init.c", "unified_moe_init.c", "fast_head_init.c",
    "fast_attention_init.c", "steering_override.c", "steering_overlay_view.c", "nvfp_init.c",
    "tensor_init.c", "tensor_bytes.c", "tensor_numeric.c", "tensor_store.c",
    "extract_npy.c", "checkpoint_store.c", "checkpoint_directory.c",
    "checkpoint_json.c", "config_fields.c", "component_check.c",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("mode", choices=("fast", "fallback", "fallback-override-replace"))
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("this diagnostic uses macOS task_info")
    prefix = Path(os.environ.get("LIBARCHIVE_PREFIX", "/opt/homebrew/opt/libarchive"))
    flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "json-c"],
                                    text=True).split()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run(
            ["clang", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
             "-DTENSOR_LIBRARY", *[str(ROOT / s) for s in SOURCES],
             "-I" + str(prefix / "include"), "-L" + str(prefix / "lib"),
             "-Wl,-rpath," + str(prefix / "lib"), "-larchive", *flags,
             "-o", str(exe)], check=True,
        )
        mode = "fallback" if args.mode == "fallback-override-replace" else args.mode
        command = [str(exe), str(args.checkpoint.expanduser()), mode]
        if args.mode == "fallback-override-replace":
            # A valid one-tensor steering override for the 2304-hidden reference.
            payload = struct.pack("<2304f", *([2.5] * 2304))
            header = json.dumps({"model.norm.weight": {
                "dtype": "F32", "shape": [2304], "data_offsets": [0, len(payload)]
            }}, separators=(",", ":")).encode()
            header += b" " * (-len(header) % 8)
            path = Path(tmp) / "override.safetensors"
            path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
            command.append(str(path))
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
