"""Run a guarded 64+128 adaptive Qwen4 request and audit speculative decisions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from threading import Event

import build_mtp_adaptive as build
import run_mtp as base
from build_port import digest
import expert_policy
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


def verify(lines, ids, split, resident=False, policy="standard", eight=False, geometry=None):
    resident = int(resident)
    if not 0 <= resident <= 40:
        raise ValueError("Invalid resident layer count")
    def tags(key):
        return [line.split()[1:] for line in lines if line.startswith(key + " ")]

    isolated = [(int(a), int(b)) for a, b, t, h in tags("q4isolated") if float(h) > float(t) > 0]
    expected = (
        [(layer, i) for layer in range(39) if layer != 1 for i in range(0, 56, 8)] if split else []
    )
    if eight:
        expected = [(0, i) for i in range(0, 56, 8)]
    if isolated != expected or len(tags("q4isolated")) != len(expected):
        raise ValueError("Unexpected prefill schedule")
    if (
        len(ids) != 128
        or len(tags("q4warm")) != 64
        or tags("q4warm_schedule") != ([["189", "24"]] if eight else [["2520", "320"]])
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
    drafts = iter(tags("q4draft8"))
    commits, heads = [], []
    for stop, tail in zip(stops, extra):
        start, width, kept, gap, token, one, two = stop
        at, second, three = tail
        gap, second = float(gap), float(second)
        if not math.isfinite(gap) or not math.isfinite(second):
            raise ValueError("Invalid proposal margin")
        n = 8 if eight and 191 - pos >= 8 else min(4, 191 - pos)
        if n < 1 or (gap < 0 if n >= 3 else gap != -1):
            raise ValueError("Unexpected first margin")
        if 3 <= n <= 4 and gap < 0.5:
            n = 2
        elif n == 4 and gap < 2:
            n = 3
        if (n == 4 and second < 0) or (n != 4 and second != -1):
            raise ValueError("Unexpected second margin")
        if n == 4 and second < 2:
            n = 3
        proposed = list(map(int, (token, one, two, three)))
        if n == 8:
            row = next(drafts, [])
            if len(row) != 5 or row[0] != start:
                raise ValueError("Missing speculative suffix")
            proposed.extend(map(int, row[1:]))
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
            commits.append([str(pos), str(keep)])
            if n in (4, 8):
                heads.append((pos, min(keep, 4)))
                if keep > 4:
                    heads.append((pos+4, keep-4))
        pos += keep
        offered += n - 1
    if next(drafts, None) is not None:
        raise ValueError("Unexpected speculative suffix")
    if eight:
        if tags("q4ple_ring") != commits or tags("q4octmma") != [["0", "0"], ["1", "0"]]:
            raise ValueError("Wrong ring commits or prompt arithmetic")
        if [(int(r[0]), int(r[2])) for r in tags("q4quad")] != heads:
            raise ValueError("Wrong verifier head order")
        pairs = tags("q4verify8")
        if len(pairs) != 78 * sum(n == 8 for _, n in groups):
            raise ValueError("Missing eight-position projections")
        for gu, dn in zip(pairs[::2], pairs[1::2]):
            if (gu[0] != "0" or dn[0] != "1" or gu[1:] != dn[1:] or len(gu) != 4
                    or gu[3] != "0" or not 0 <= int(gu[2]) <= 8 or int(gu[1]) < 2 * int(gu[2])):
                raise ValueError("Incorrect projection pair or matrix arithmetic")
    counts = len(stops), 127 - len(stops), offered
    if pos != 191 or tags("q4served") != [list(map(str, counts))]:
        raise ValueError("Invalid verifier totals")
    init, routed = tags("q4resident_init"), tags("q4resident")
    if resident:
        if len(init) != resident or len(routed) != len(groups):
            raise ValueError("Missing resident layer or fallback to streamed routing")
        for row in init:
            slab, loaded, setup = map(int, row)
            if not (0 < loaded <= slab <= 256 * 1318912 and setup > 0):
                raise ValueError("Invalid resident allocation")
        for (pos, width), event in zip(groups, routed):
            start, n, packets, wall, gpu = event
            if ((int(start), int(n)) != (pos, width) or not 8 * resident <= int(packets) <= 8 * width * resident
                    or int(wall) <= 0 or not 0 < float(gpu) < math.inf):
                raise ValueError("Invalid resident layer dispatch")
    elif init or routed:
        raise ValueError("Unexpected resident layer")
    parts = expert_policy.audit(lines, policy, resident, geometry)
    if [tuple(row[:3]) for row in parts] != [
        (start, layer, n) for start, n in groups for layer in range(int(resident), 40)
    ]:
        raise ValueError("Incomplete verification layer trace")
    events = [(int(a), int(layer), int(seq)) for a, layer, seq, *_ in tags("q4event")]
    first = max(3, resident + 1)
    if events != [
        (a, layer, i * (40 - first) + layer - first + 1)
        for i, (a, _) in enumerate(groups) for layer in range(first, 40)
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


def run(root, weights, prompt, out, router_mode="stock", split=True, resident=False,
        policy="standard", plan=None, trace=None, budget=0):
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
    resident = int(resident)
    trace = trace or os.environ.get("LAMQ_EXPERT_TRACE")
    manifest = json.loads((root / "build.json").read_bytes())
    recipe = manifest["packed_inputs"]
    eight = manifest.get("eight") is True
    if eight:
        if policy != "standard" or plan or trace or resident or not split or budget:
            raise ValueError("Eight positions require the integrated 64-slot pipeline")
        flags.update(dict.fromkeys(("Q4_LAYER", "Q4_SHARED_BATCH", "Q4_RESIDENT_DOWN",
                                     "Q4_PAGE_PIPE", "Q4_OCTET", "Q4_VERIFY_EIGHT"), "1"))
        policy = "wide"
    elif "mtp_adaptive/resident/cache.patch" not in recipe:
        if policy != "standard" or plan or trace or resident > 1:
            raise ValueError("Rebuild the adaptive export for expert policies")
        if resident and "mtp_adaptive/resident/routes.metal" not in recipe:
            raise ValueError("Rebuild the adaptive export for resident routing")
    headroom = 0
    bounds, geometry = expert_policy.bank_bounds(model)
    if policy == "auto" or resident:
        pressure, free = base.guard.system_state()
        total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
        if pressure == 1:
            headroom = min(base.guard.STOP_BYTES, total * max(0, free - base.guard.FREE_FLOOR) // 100)
    policy, options = expert_policy.choose(policy, plan, trace, resident, budget, headroom, sum(bounds)*32)
    if resident:
        expert_policy.preflight(resident, policy, bounds, headroom)
    if resident == 1:
        options.pop("Q4_RESIDENT_LAYERS")
        options["Q4_RESIDENT_LAYER0"] = "1"
    flags.update(options)
    if split:
        flags["Q4_ISOLATE"] = "1"
    base.wait_for_native_memory()
    out.mkdir(mode=0o700, parents=True)
    (out / "prompt.bin").write_bytes(raw)
    port, logits = out / "port", out / "first_logits.bin"
    lib = bundle / build.packed.LIB
    done = Event()
    saved = {k: v for k, v in os.environ.items() if k.startswith(("Q4_", "LAMQ_EXPERT_")) or k in flags}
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
    rounds, accepted, offered = verify(lines, result["output_ids"], split, resident, policy, eight, geometry)
    result.update(
        bank_geometry=geometry,
        eight=eight,
        router_mode=router_mode,
        rounds=rounds,
        accepted=accepted,
        offered=offered,
        split_prefill=split,
        resident_layer0=bool(resident),
        resident_layers=resident,
        expert_policy=policy,
        build_sha256=digest(root / "build.json"),
    )
    with (out / "result.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print({k: v for k, v in result.items() if k.startswith("client_") or k in ("accepted", "offered")})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "weights", "prompt", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--serial-prefill", action="store_true")
    parser.add_argument("--expert-policy", choices=expert_policy.POLICIES,
                        help="Default: wide on pressure builds, standard otherwise")
    parser.add_argument("--prefill-down", action=argparse.BooleanOptionalAction,
                        help="Overlap prefill down projection (default on for pressure builds)")
    parser.add_argument("--expert-plan", type=Path)
    parser.add_argument("--expert-trace", type=Path)
    parser.add_argument("--extra-cache-mib", type=int, default=0, help="Extra budget for auto sizing")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resident-layers", type=int, default=0,
                       help="Keep the first N layers on Metal, subject to memory preflight")
    group.add_argument("--resident-layer0", action="store_true",
                        help="Load all layer-zero experts for GPU-only adaptive route planning")
    add_router_option(parser)
    args = parser.parse_args(argv)
    try:
        pressure = json.loads((args.build / "build.json").read_bytes()).get("pressure_overlap") is True
        if pressure and args.expert_policy in (None, "wide") and args.router_mode == "stock" and not any((
            args.serial_prefill, args.resident_layers, args.resident_layer0, args.expert_plan,
            args.expert_trace, args.extra_cache_mib
        )):
            import run_pressure
            return run_pressure.run(args.build.resolve(strict=True), args.weights.resolve(strict=True),
                                    args.prompt.resolve(strict=True), args.out.resolve(),
                                    down=args.prefill_down is not False)
        if args.prefill_down is not None:
            parser.error("--[no-]prefill-down requires stock wide pressure mode without overrides")
        run(
            args.build.resolve(strict=True),
            args.weights.resolve(strict=True),
            args.prompt.resolve(strict=True),
            args.out.resolve(),
            args.router_mode,
            not args.serial_prefill,
            args.resident_layers or args.resident_layer0,
            args.expert_policy or ("wide" if pressure else "standard"),
            args.expert_plan, args.expert_trace, args.extra_cache_mib,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
