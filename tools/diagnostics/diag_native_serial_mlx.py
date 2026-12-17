"""Compare native decode logits with token-serial MLX on the same checkpoint."""
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.diagnostics.diag_native_logits import MODEL, ROOT, VOCAB, inputs

UPSTREAM = Path.home() / "qwen4-upstream-review"
OUT = ROOT / "results/native-logit-debug-001"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/diagnostics/diag_native_serial_mlx.py OUTPUT_PREFIX")
    prefix = Path(sys.argv[1])
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    logits_path = prefix.with_suffix(".npy")
    report_path = prefix.with_suffix(".json")
    if logits_path.exists() or report_path.exists():
        raise FileExistsError(prefix)

    sys.path.insert(0, str(UPSTREAM))
    import mlx.core as mx
    from runtime_mlx.qwen4.model import load_qwen4

    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    prompt, expected = inputs()
    native = np.load(OUT / "native.npy", mmap_mode="r")
    reference = np.load(OUT / "reference.npy", mmap_mode="r")
    model, tokenizer = load_qwen4(str(MODEL), router_mode="stock")
    rows = np.empty((16, VOCAB), dtype=np.float32)
    try:
        if tokenizer.encode(
            "Explain how photosynthesis works, including the light-dependent reactions, carbon fixation, "
            "and examples of plant adaptations. Provide a detailed scientific explanation with clear "
            "definitions and practical examples. " * 4,
            add_special_tokens=False,
        )[:64] != prompt.tolist():
            raise ValueError("Prompt IDs differ from the recorded diagnostic")
        cache = model.make_cache(max_seq=80)
        sequence = np.concatenate((prompt, expected[:15])).astype(np.int64)
        for position, token in enumerate(sequence):
            step_np = np.asarray([[token]], dtype=np.int64)
            result = model(
                mx.array(step_np, dtype=mx.int32), cache=cache,
                ids_np=step_np, logits_mode="last",
            )
            mx.eval(result)
            if position >= 63:
                rows[position - 63] = np.asarray(result[0, -1], dtype=np.float32)

        stats = []
        for index in range(16):
            r = rows[index].astype(np.float64)
            n = np.asarray(native[index], dtype=np.float64)
            u = np.asarray(reference[index], dtype=np.float64)
            native_top = int(np.argmax(n))
            mlx_top = int(np.argmax(r))
            ref_top = int(np.argmax(u))
            stats.append({
                "row": index,
                "top1_native": native_top,
                "top1_serial_mlx": mlx_top,
                "top1_unsloth": ref_top,
                "serial_mlx_native_cosine": float(np.dot(r, n) / (np.linalg.norm(r) * np.linalg.norm(n))),
                "serial_mlx_unsloth_cosine": float(np.dot(r, u) / (np.linalg.norm(r) * np.linalg.norm(u))),
                "serial_mlx_native_rmse": float(np.sqrt(np.mean((r - n) ** 2))),
                "serial_mlx_unsloth_rmse": float(np.sqrt(np.mean((r - u) ** 2))),
            })
        with logits_path.open("xb") as f:
            np.save(f, rows, allow_pickle=False)
        with report_path.open("x") as f:
            json.dump({
                "diagnostic_only": True,
                "checkpoint": str(MODEL),
                "prompt_tokens": len(prompt),
                "teacher_forced_output_tokens": 15,
                "mlx_path": "one token per model call for prompt and teacher-forced continuation",
                "native_logits": str((OUT / "native.npy").resolve()),
                "unsloth_logits": str((OUT / "reference.npy").resolve()),
                "rows": stats,
            }, f, indent=2, allow_nan=False)
            f.write("\n")
    finally:
        mx.synchronize()
        model.close()


if __name__ == "__main__":
    main()
