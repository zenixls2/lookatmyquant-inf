"""Run a guarded 64+128 adaptive Qwen4 request and audit speculative decisions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
from threading import Event

import build_mtp_adaptive as build
import run_mtp as base
from build_port import digest
from check_mtp_packed import traffic
from run_port import add_router_option

FEATURES = (
    *build.prompt.warm.FEATURES,
    "Q4_FAST_ROT",
    "Q4_PLE_RING",
    "Q4_PLE_GROUP",
    "Q4_ROUTE_EVENT",
    "Q4_RTR4_VERIFY",
    "Q4_RTR4_PROMPT",
    "Q4_PROMPT_TILES",
    "Q4_STOP_SECOND",
    "Q4_PAIR",
    "Q4_GRID",
    "Q4_I8_ALL",
    "Q4_LONG",
    "Q4_SCREEN",
    "Q4_STEER_I8",
    "Q4_PAIR_DOT",
    "Q4_RETRY",
    "Q4_HITS",
)


def verify(lines, ids, split):
    def tags(key):
        return [line.split()[1:] for line in lines if line.startswith(key + " ")]

    isolated = [(int(a), int(b)) for a, b, t, h in tags("q4isolated") if float(h) > float(t) > 0]
    expected = (
        [(layer, i) for layer in range(39) if layer != 1 for i in range(0, 56, 8)] if split else []
    )
    if isolated != expected or len(tags("q4isolated")) != len(expected):
        raise ValueError("Unexpected prefill schedule")
    if (
        len(ids) != 128
        or len(tags("q4warm")) != 64
        or tags("q4warm_schedule") != [["2520", "320"]]
        or tags("q4pairdot") != [["65536"]]
        or tags("q4retry_enabled") != [["1"]]
        or [s[:3] for s in tags("q4screen")] != [["98304", "113639424", "0"]]
    ):
        raise ValueError("Missing predictor or prompt work")
    stops, extra = tags("q4stop"), tags("q4extra")
    if len(stops) != len(extra):
        raise ValueError("Incomplete proposal trace")
    pos, offered = 64, 0
    groups = []
    for stop, tail in zip(stops, extra):
        start, width, kept, gap, token, one, two = stop
        at, second, three = tail
        gap, second = float(gap), float(second)
        if not math.isfinite(gap) or not math.isfinite(second):
            raise ValueError("Invalid proposal margin")
        n = min(4, 191 - pos)
        if n < 1 or (gap < 0 if n >= 3 else gap != -1):
            raise ValueError("Unexpected first margin")
        if n >= 3 and gap < 0.5:
            n = 2
        elif n == 4 and gap < 2:
            n = 3
        if (n == 4 and second < 0) or (n != 4 and second != -1):
            raise ValueError("Unexpected second margin")
        if n == 4 and second < 2:
            n = 3
        proposed = list(map(int, (token, one, two, three)))
        if (
            start != at
            or int(start) != pos
            or int(width) != n
            or proposed[0] != ids[pos - 64]
            or any(proposed[n:])
            or any(not 0 <= x < 248320 for x in proposed)
        ):
            raise ValueError("Invalid proposal positions or IDs")
        keep = 1
        while keep < n and proposed[keep] == ids[pos - 64 + keep]:
            keep += 1
        if keep != int(kept):
            raise ValueError("Acceptance disagrees with the emitted prefix")
        if n > 1:
            groups.append((pos, n))
        pos += keep
        offered += n - 1
    counts = len(stops), 127 - len(stops), offered
    if pos != 191 or tags("q4served") != [list(map(str, counts))]:
        raise ValueError("Invalid verifier totals")
    parts, _, _ = traffic(lines, True, per_layer=32)
    if [tuple(row[:3]) for row in parts] != [
        (start, layer, n) for start, n in groups for layer in range(40)
    ]:
        raise ValueError("Incomplete verification layer trace")
    events = [(int(a), int(layer), int(seq)) for a, layer, seq, *_ in tags("q4event")]
    if events != [
        (a, layer, i * 37 + layer - 2) for i, (a, _) in enumerate(groups) for layer in range(3, 40)
    ]:
        raise ValueError("Missing or out-of-order router signals")
    if tags("q4verify_tile") != [[str(a), "51", str(51 * n)] for a, n in groups]:
        raise ValueError("Incomplete attention tile coverage")
    if len(tags("q4i8")) != 9 or len(tags("q4steer8")) != 4:
        raise ValueError("Missing INT8 draft matrices")
    by_layer = {(a, layer): (n, miss) for a, layer, n, miss, _ in parts}
    for start, layer, issued, pending, moved, t, h in tags("q4hits"):
        work = by_layer.pop((int(start), int(layer)), None)
        if not work or int(issued) != work[1] or int(moved) + work[1] > 8 * work[0]:
            raise ValueError("Inconsistent resident projection grant")
        if not (
            4 <= int(pending) <= int(issued)
            and 1 <= int(moved) <= (12 if int(pending) >= 9 else 6)
            and float(h) > float(t) > 0
        ):
            raise ValueError("Invalid resident projection trace")
    return counts


def run(root, weights, prompt, out, router_mode="stock", split=True):
    base.validate_router(router_mode)
    raw = prompt.read_bytes()
    ids = base.prompt_ids(raw)
    model, bundle = build.check(root)
    for name, expected in base.WEIGHTS.items():
        path = weights / name
        with path.open("rb") as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
            sha = h.hexdigest()
        if path.is_symlink() or sha != expected:
            raise ValueError("Unexpected MTP companion file " + name)
    flags = {**base.FLAGS, **dict.fromkeys(FEATURES, "1"), "Q4_JOINT_HEAD": "4"}
    if split:
        flags["Q4_ISOLATE"] = "1"
    base.wait_for_native_memory()
    out.mkdir(mode=0o700, parents=True)
    (out / "prompt.bin").write_bytes(raw)
    port, logits = out / "port", out / "first_logits.bin"
    lib = bundle / build.packed.LIB
    done = Event()
    saved = {k: v for k, v in os.environ.items() if k.startswith("Q4_") or k in flags}
    try:
        for k in saved:
            os.environ.pop(k)
        os.environ.update(flags)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(base.client, port, ids, done)
            try:
                with (out / "worker.log").open("xb") as log:
                    fd = os.dup(2)
                    try:
                        os.dup2(log.fileno(), 2)
                        base.guard.supervise(
                            [
                                root / "stream",
                                lib,
                                digest(lib),
                                model,
                                bundle / "shaders",
                                weights,
                                port,
                                logits,
                                router_mode,
                            ],
                            out / "guard.json",
                        )
                    finally:
                        os.dup2(fd, 2)
                        os.close(fd)
            finally:
                done.set()
            result = pending.result()
    finally:
        for k in flags:
            os.environ.pop(k, None)
        os.environ.update(saved)
    build.check(root)
    lines = (out / "worker.log").read_text().splitlines()
    if logits.stat().st_size != 248320 * 4 or [s for s in lines if s.startswith("q4router ")] != [
        "q4router " + router_mode
    ]:
        raise ValueError("Incomplete logits or wrong router")
    rounds, accepted, offered = verify(lines, result["output_ids"], split)
    result.update(
        router_mode=router_mode,
        rounds=rounds,
        accepted=accepted,
        offered=offered,
        split_prefill=split,
        build_sha256=digest(root / "build.json"),
    )
    with (out / "result.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print({k: v for k, v in result.items() if k.startswith("client_") or k in ("accepted", "offered")})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "weights", "prompt", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--serial-prefill", action="store_true")
    add_router_option(parser)
    args = parser.parse_args()
    run(
        args.build.resolve(strict=True),
        args.weights.resolve(strict=True),
        args.prompt.resolve(strict=True),
        args.out.resolve(),
        args.router_mode,
        not args.serial_prefill,
    )
