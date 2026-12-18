"""Guarded greedy parity, two standalone builds on the same checkpoint."""

from pathlib import Path
import json
import sys
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4_lm5_guard import supervise


def compare(model, prompt, control, special, out):
    out.mkdir()
    os.environ["NATIVE_QWEN4_LM5_T1"] = "1"
    for name, bundle in [("control", control), ("special", special)]:
        result, logits = out / (name + ".json"), out / (name + ".bin")
        supervise(
            [
                bundle / "native_qwen4",
                "--tokens",
                "16",
                model,
                bundle / "shaders",
                prompt,
                result,
                logits,
            ],
            out / (name + "-guard.json"),
        )
        data = json.loads(result.read_text())
        if (
            len(data["output_ids"]) != 16
            or data["router_mode"] != "stock"
            or logits.stat().st_size != 248320 * 4
        ):
            raise ValueError("Incomplete standalone run")
        print(name, data["decode_seconds"], data["output_ids"], flush=True)
    if (
        json.loads((out / "control.json").read_text())["output_ids"] != data["output_ids"]
        or (out / "control.bin").read_bytes() != logits.read_bytes()
    ):
        raise ValueError("Token or first-logit divergence")
    print("Identical first logits and 16 greedy tokens")


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
