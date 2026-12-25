"""Guard a wide Qwen4 request and replay every early expert grant."""

import argparse
from collections import Counter, defaultdict, deque
import json
import math
import os
from pathlib import Path

import run_mtp_adaptive as adaptive


def visit(bank, keys, tick, ranked):
    counts = Counter(keys)
    hits = counts.keys() & bank.keys()
    missing = len(counts) - len(hits)
    mask = sum(1 << j for j, key in enumerate(keys) if key in hits)
    packets = sum((counts[k] + 3) // 4 for k in hits)
    victims = sorted(bank.keys() - counts.keys(), key=bank.get)
    for key in victims[: max(0, len(bank) + missing - 64)]:
        del bank[key]
    for j, key in enumerate(keys):
        t = tick + j
        priority = t
        if ranked:
            priority += 16 * (7 - j % 8)
            if key in bank:
                priority += min(256, max(0, bank[key][0] + 128 - t))
        bank[key] = priority, t
    return missing, mask, packets, sum((v + 3) // 4 for v in counts.values())


def audit(lines, down=False):
    tags = defaultdict(deque)
    for line in lines:
        if line.startswith("q4"):
            tag, *row = line.split()
            tags[tag].append(row)

    def pop(tag):
        if not tags[tag]:
            raise ValueError("Missing " + tag)
        return tags[tag].popleft()

    def expect(tag, *values):
        if tuple(map(int, pop(tag))) != values:
            raise ValueError("Incorrect " + tag)

    def command(tag, pos, layer, missing, pending, moved):
        row = pop(tag)
        if (
            len(row) != 7
            or tuple(map(int, row[:5])) != (pos, layer, missing, pending, moved)
            or not 0 < float(row[5]) < float(row[6]) < math.inf
        ):
            raise ValueError("Incorrect " + tag)

    banks = [{} for _ in range(40)]
    seen = set()
    stats = Counter()
    slow = 0
    schedule = [
        (p, layer, min(8, 63 - p)) for layer in range(40) for p in range(0, 63, 8)
    ]
    for row in tags["q4stop"]:
        p, w = map(int, row[:2])
        if w > 1:
            schedule.extend((p, layer, w) for layer in range(40))
    if len(schedule) == 320:
        raise ValueError("Missing verification rounds")
    for i, (p, layer, w) in enumerate(schedule):
        warm = i < 320
        if i == 320:
            banks = [
                {k: (j, j) for j, k in enumerate(sorted(b, key=b.get))}
                if layer >= 4
                else {}
                for layer, b in enumerate(banks)
            ]
        a, b, c, n, raw = pop("q4visit")
        if (int(a), int(b), int(c)) != (p, layer, w) or len(raw) != 32 * w:
            raise ValueError("Invalid visit dimensions")
        keys = [int(raw[j : j + 4], 16) for j in range(0, len(raw), 4)]
        if any(not 0 <= k < 10240 for k in keys) or any(
            len(set(keys[j : j + 8])) != 8 for j in range(0, len(keys), 8)
        ):
            raise ValueError("Invalid expert keys")
        pending = int(n)
        fresh = bool(set(keys) - seen)
        seen.update(keys)
        tick = p * 8 if warm else 64 + 32 * ((i - 320) // 40)
        missing, mask, hits, total = visit(banks[layer], keys, tick, not warm)
        if not 0 <= pending <= missing:
            raise ValueError("Invalid pending count")
        if warm:
            moved = hits if p and pending >= 4 else 0
            row = pop("q4prefill")
            if (
                len(row) != 8
                or tuple(map(int, row[:7]))
                != (layer, p, w, missing, pending, moved, mask if moved else 0)
                or int(row[7]) < 0
            ):
                raise ValueError("Incorrect prefill grant")
            if moved:
                command("q4warmfront", p, layer, missing, pending, moved)
                if down:
                    expect("q4warmdown", w, moved, total, mask.bit_count())
                stats["prefill_packets"] += moved
            continue
        part = pop("q4parts")
        if (
            len(part) != 13
            or tuple(map(int, part[:4])) != (p, layer, w, missing)
            or int(part[7]) < 0
        ):
            raise ValueError("Invalid verifier batch")
        sample = layer >= 3 and fresh and 1 <= missing <= 3
        expand = layer >= 3 and fresh and pending > 0 and slow.bit_count() >= 3
        early = pending >= 4 or (sample and expand)
        moved = min(hits, 32 if expand else 12 if pending >= 9 else 6) if early else 0
        if sample or moved:
            expect("q4grant", p, layer, pending, moved, mask if moved else 0)
        if moved:
            command(
                "q4expand" if expand else "q4hits", p, layer, missing, pending, moved
            )
            if expand:
                expect("q4resdown", w, moved, total, mask.bit_count())
                stats["down_packets"] += moved
            stats["verify_packets"] += moved
        if sample:
            slow = ((slow << 1) + int(int(part[7]) > 250000)) & 255
    for tag in (
        "q4visit",
        "q4warmdown",
        "q4warmfront",
        "q4prefill",
        "q4hits",
        "q4parts",
        "q4grant",
        "q4expand",
        "q4cold",
        "q4resdown",
    ):
        if tags[tag]:
            raise ValueError("Unexpected " + tag)
    return dict(stats)


def check_history(lines):
    for tag, positions in (("prompt_kv", range(63)), ("repair_kv", range(63, 190))):
        rows = [line.split()[1:] for line in lines if line.startswith(tag + " ")]
        if len(rows) != len(positions):
            raise ValueError("Incomplete " + tag)
        for (index, digest), pos in zip(rows, positions):
            if (
                int(index) != pos
                or len(digest) != 128
                or len(bytes.fromhex(digest)) != 64
            ):
                raise ValueError("Malformed " + tag)


def check_checkpoints(lines, gdn_log, first_at_two):
    stops = [s.split()[1:4] for s in lines if s.startswith("q4stop ") and int(s.split()[2]) > 1]
    logged = [s.split()[1:] for s in lines if s.startswith("ntlog ")]
    if logged != (stops if gdn_log else []) or (gdn_log and not logged):
        raise ValueError("Missing or unexpected GDN log commits")
    first = [s.split()[1:] for s in lines if s.startswith("ntfirst ")]
    if (first_at_two and not gdn_log) or first != [s for s in stops if first_at_two and s[1] == "2"]:
        raise ValueError("Missing or unexpected width-two checkpoints")


def run(build, weights, prompt, out, down=True, fused_mid=False, gdn_log=False, first_at_two=False):
    manifest = json.loads((build / "build.json").read_bytes())
    if not manifest.get("pressure_overlap"):
        raise ValueError("Use a --pressure-overlap build")
    if fused_mid and manifest.get("mtp_fused_mid") is not True:
        raise ValueError("Use an --mtp-fused-mid build")
    if "Q4_GDN_LOG" in os.environ or (gdn_log and manifest.get("gdn_log") is not True):
        raise ValueError("Unset Q4_GDN_LOG and use --gdn-log with a matching build")
    if "Q4_FIRST_AT_TWO" in os.environ or (first_at_two and
            (not gdn_log or manifest.get("first_at_two") is not True)):
        raise ValueError("Unset Q4_FIRST_AT_TWO; --first-at-two needs --gdn-log and a matching build")
    if "LAB_PREFILL_DOWN" in os.environ:
        raise ValueError("Unset LAB_PREFILL_DOWN and use --prefill-down")
    features = adaptive.FEATURES
    try:
        adaptive.FEATURES = (*features, "Q4_CHECK_HISTORY")
        if fused_mid:
            adaptive.FEATURES += ("Q4_FUSED_MID",)
        if gdn_log:
            adaptive.FEATURES += ("Q4_GDN_LOG",)
        if first_at_two:
            adaptive.FEATURES += ("Q4_FIRST_AT_TWO",)
        if down:
            os.environ["LAB_PREFILL_DOWN"] = "1"
        adaptive.run(build, weights, prompt, out, policy="wide")
    finally:
        adaptive.FEATURES = features
        os.environ.pop("LAB_PREFILL_DOWN", None)
    lines = (out / "worker.log").read_text().splitlines()
    marks = [line for line in lines if line.startswith("q4fusedmid ")]
    if len(marks) != int(fused_mid) or (marks and not marks[0].startswith("q4fusedmid qwen4_expert_mid ")):
        raise ValueError("Unexpected fused expert dispatch")
    check_history(lines)
    check_checkpoints(lines, gdn_log, first_at_two)
    audit_logits = manifest.get("audit_logits", False)
    rows = [line.split()[1:] for line in lines if line.startswith("q4row ")
            and not line.startswith("q4row metadata=")]
    if len(rows) != (128 if audit_logits else 0) or any(
        int(idx) != i or len(bytes.fromhex(digest)) != 32
        for i, (idx, digest) in enumerate(rows)
    ):
        raise ValueError("Invalid committed logits audit")
    counts = audit(lines, down)
    with (out / "pressure.json").open("x") as f:
        json.dump(dict(prefill_down=down, fused_mid=fused_mid, audit_logits=audit_logits,
                       gdn_log=gdn_log, first_at_two=first_at_two, **counts), f, indent=2)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "weights", "prompt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefill-down", action=argparse.BooleanOptionalAction, default=True,
                        help="Overlap prefill through the down projection (default: on)")
    parser.add_argument("--mtp-fused-mid", action="store_true")
    parser.add_argument("--gdn-log", action="store_true")
    parser.add_argument("--first-at-two", action="store_true")
    parser.add_argument("--gpu", action="store_true", required=True)
    a = parser.parse_args()
    run(
        a.build.resolve(),
        a.weights.resolve(),
        a.prompt.resolve(),
        a.out.resolve(),
        a.prefill_down,
        a.mtp_fused_mid,
        a.gdn_log,
        a.first_at_two,
    )
