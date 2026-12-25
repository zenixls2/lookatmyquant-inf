"""Measure actual upstream Inkling greedy generation, fresh versus prefix reuse.

Run with an MLX-enabled Python and the upstream repository on PYTHONPATH.
This is a baseline for subsequent integration, not a benchmark of the C loader.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path


def checkpoint_info(directory):
    """Mirror 0.8.14's per-shard preference without importing MLX or reading weights."""
    config = directory / "config.json"
    shards = {}
    for ext in ("npz", "safetensors"):
        for path in directory.glob(f"*.{ext}"):
            if path.stem.endswith(("_packed", "_luts")) or path.stem == "luts":
                shards[path.stem] = path
    formats = {p.suffix[1:] for p in shards.values()}
    return {
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else None,
        "packed_format": "mixed" if len(formats) > 1 else next(iter(formats), None),
        "packed_shards": {p.name: p.stat().st_size for p in sorted(shards.values())},
    }


def run_one(stream, model, ids, max_tokens, prompt_cache):
    stats = {}
    start = time.perf_counter()
    iterator = stream(model, ids, max_tokens=max_tokens, eos_ids=(), temp=0.0,
                      prompt_cache=prompt_cache, stats_out=stats)
    tokens = []
    first = None
    for chunk in iterator:
        if first is None and chunk:
            first = time.perf_counter()
        tokens.extend(int(token) for token in chunk)
    end = time.perf_counter()
    if first is None:
        raise RuntimeError("generation produced no tokens")
    if len(tokens) != max_tokens:
        raise RuntimeError(f"generated {len(tokens)} tokens, expected {max_tokens}")
    return {
        "tokens": tokens,
        "ttft_seconds": first - start,
        "decode_seconds": end - first,
        "decode_tokens_per_second": (len(tokens) - 1) / (end - first)
            if len(tokens) > 1 and end > first else None,
        "total_seconds": end - start,
        "upstream_stats": stats,
    }


def comparison(expected, actual):
    first = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), None)
    if first is None and len(expected) != len(actual):
        first = min(len(expected), len(actual))
    return {"exact_match": first is None, "first_divergence": first}


def validate_extension(seed_text, seed_ids, extension_text, extension_ids):
    if not extension_text.startswith(seed_text) or len(extension_ids) <= len(seed_ids):
        raise ValueError("extended prompt must start with the seed text and contain more tokens")
    if extension_ids[:len(seed_ids)] != seed_ids:
        raise ValueError("extended prompt must preserve the exact seed token IDs; "
                         "the tokenizer may merge tokens across the text boundary")


def extension_trials(stream, model, seed_ids, extended_ids, max_tokens, repetitions,
                     cache_factory):
    """Compare fresh and seed-prefix reuse, never reusing an extended snapshot."""
    if len(seed_ids) < 2 or len(extended_ids) <= len(seed_ids):
        raise ValueError("extension requires a seed of at least two tokens and a longer prompt")
    if extended_ids[:len(seed_ids)] != seed_ids:
        raise ValueError("extended prompt must begin with the exact seed token IDs")
    if max_tokens < 2 or repetitions < 1:
        raise ValueError("extension requires at least two generated tokens and one repetition")
    expected_reuse = len(seed_ids) - 1  # PromptCache snapshots all but the final seed token.

    def pair(index):
        cache = cache_factory()
        seed = run_one(stream, model, seed_ids, max_tokens, cache)
        if seed["upstream_stats"].get("prompt_cached_tokens") != 0:
            raise RuntimeError("new seed cache unexpectedly reported reused tokens")
        results = {}
        # Reverse the order on alternate repetitions to reduce fixed-order bias.
        labels = ("fresh", "prefix_reuse") if index % 2 == 0 else ("prefix_reuse", "fresh")
        for label in labels:
            result = run_one(stream, model, extended_ids, max_tokens,
                             None if label == "fresh" else cache)
            expected = 0 if label == "fresh" else expected_reuse
            if result["upstream_stats"].get("prompt_cached_tokens") != expected:
                raise RuntimeError(f"{label} expected {expected} reused tokens, got "
                                   f"{result['upstream_stats'].get('prompt_cached_tokens')!r}")
            results[label] = result
        return {"seed": seed, "order": list(labels), **results,
                "parity": comparison(results["fresh"]["tokens"], results["prefix_reuse"]["tokens"])}

    # Warm the longer-prompt paths, then discard the warmup snapshot.
    warmup = pair(0)
    trials = [pair(i) for i in range(repetitions)]
    summary = {}
    for label in ("fresh", "prefix_reuse"):
        ttft = [trial[label]["ttft_seconds"] for trial in trials]
        decode = [trial[label]["decode_tokens_per_second"] for trial in trials]
        summary[label] = {
            "median_ttft_seconds": statistics.median(ttft),
            "ttft_range_seconds": [min(ttft), max(ttft)],
            "median_decode_tokens_per_second": statistics.median(decode),
            "decode_tokens_per_second_range": [min(decode), max(decode)],
        }
    return {"expected_reused_tokens": expected_reuse, "warmup": warmup,
            "trials": trials, "summary": summary,
            "all_tokens_match": warmup["parity"]["exact_match"] and
                all(t["parity"]["exact_match"] for t in trials)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path, help="Packed Safetensors or NPZ directory")
    p.add_argument("--prompt-file", required=True, type=Path)
    p.add_argument("--extension-file", type=Path,
                   help="optional full longer prompt, beginning with the seed prompt")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--prompt-cache", choices=("upstream", "safe"), default="upstream",
                   help="prompt-cache implementation (default: upstream)")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    args.model = args.model.expanduser()
    if args.max_tokens < 2 or args.repetitions < 1:
        p.error("--max-tokens must be >= 2 and --repetitions >= 1")

    import mlx.core as mx
    from runtime_mlx.inkling.generate import PromptCache, stream_serial
    from runtime_mlx.inkling.model import load_inkling
    import runtime_mlx

    if args.prompt_cache == "safe":
        try:
            from inkling_safe_prompt_cache import create_safe_prompt_cache
        except ModuleNotFoundError as exc:
            if exc.name != "inkling_safe_prompt_cache":
                raise
            p.error("--prompt-cache safe requires kv-cache-lab on PYTHONPATH")
        cache_type = create_safe_prompt_cache
    else:
        cache_type = PromptCache

    def cache_factory():
        return cache_type(max_entries=1, min_tokens=1)

    prompt = args.prompt_file.read_text(encoding="utf-8")
    start = time.perf_counter()
    model, tokenizer = load_inkling(args.model)
    load_seconds = time.perf_counter() - start
    ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if len(ids) < 2:
        p.error("prompt must tokenize to at least two tokens")
    extension_prompt = None
    extension_ids = None
    if args.extension_file is not None:
        extension_prompt = args.extension_file.read_text(encoding="utf-8")
        extension_ids = list(tokenizer.encode(extension_prompt, add_special_tokens=False))
        try:
            validate_extension(prompt, ids, extension_prompt, extension_ids)
        except ValueError as exc:
            p.error(str(exc))
    cache = cache_factory()
    # Seed the exact-prefix snapshot and warm the model before timed trials.
    seed = run_one(stream_serial, model, ids, args.max_tokens, cache)
    runs = {"fresh": [], "prefix_reuse": []}
    for _ in range(args.repetitions):
        for label, prompt_cache in (("fresh", None), ("prefix_reuse", cache)):
            result = run_one(stream_serial, model, ids, args.max_tokens, prompt_cache)
            result["parity_with_seed"] = comparison(seed["tokens"], result["tokens"])
            if label == "prefix_reuse" and result["upstream_stats"].get("prompt_cached_tokens", 0) <= 0:
                raise RuntimeError("prefix reuse was requested but no cached tokens were reported")
            runs[label].append(result)
    summary = {}
    for label, trials in runs.items():
        ttft = [x["ttft_seconds"] for x in trials]
        decode = [x["decode_tokens_per_second"] for x in trials]
        summary[label] = {
            "median_ttft_seconds": statistics.median(ttft),
            "ttft_range_seconds": [min(ttft), max(ttft)],
            "median_decode_tokens_per_second": statistics.median(decode),
            "decode_tokens_per_second_range": [min(decode), max(decode)],
            "all_tokens_match_seed": all(x["parity_with_seed"]["exact_match"] for x in trials),
        }
    extension = None
    if extension_ids is not None:
        # The identical-prompt benchmark's snapshot is no longer needed.
        # Do not retain it while extension trials create their own snapshots.
        cache.clear()
        extension = extension_trials(
            stream_serial, model, ids, extension_ids, args.max_tokens, args.repetitions,
            cache_factory)
        extension.update({
            "prompt_sha256": hashlib.sha256(extension_prompt.encode("utf-8")).hexdigest(),
            "prompt_tokens": len(extension_ids),
            "prompt_token_ids": extension_ids,
            "suffix_tokens": len(extension_ids) - len(ids),
        })
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(Path(runtime_mlx.__file__).resolve().parent),
             "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    report = {
        "scope": "upstream MLX inference; C loader and experimental KV cache not used",
        "prompt_cache": {"implementation": args.prompt_cache, "max_entries": 1, "min_tokens": 1},
        "model": str(args.model.resolve()),
        **checkpoint_info(args.model),
        "loop_passes": model.inner.cfg.loop_passes,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_tokens": len(ids),
        "prompt_token_ids": ids,
        "max_generated_tokens": args.max_tokens,
        "eos_handling": "disabled for fixed-length comparison",
        "temperature": 0.0,
        "prefill_chunk": -1,
        "global_kv_mode": model.inner.cfg.global_kv_mode,
        "global_kv_plan": model.inner.cfg.global_kv_plan,
        "shared_loop_kv": model.inner.cfg.shared_loop_kv,
        "repetitions": args.repetitions,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mlx_version": importlib.metadata.version("mlx"),
        "upstream_revision": revision,
        "device_info": mx.device_info(),
        "model_load_seconds": load_seconds,
        "seed": seed,
        "runs": runs,
        "summary": summary,
    }
    if extension is not None:
        report["extension"] = extension
    text = json.dumps(report, indent=2, default=str)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if not all(x["all_tokens_match_seed"] for x in summary.values()):
        raise SystemExit("generated tokens diverged; inspect the report")
    if extension is not None and not extension["all_tokens_match"]:
        raise SystemExit("extension fresh/reuse generated tokens diverged; inspect the report")


if __name__ == "__main__":
    main()
