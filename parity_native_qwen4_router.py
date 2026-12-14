"""Guarded stock T1 router parity: --gpu UPSTREAM MODEL OUTPUT."""
import argparse
import json
from pathlib import Path
import signal
import sys
import tempfile

import numpy as np

from parity_native_qwen4_project import ROOT, interrupted, require_guard
from qwen4_lm5_guard import supervise
from qwen4_router_oracle import MLX, REVISION, references


CASES = ("stock", "equal", "tied_eighth", "rounded_tie", "stable_witness")
FIELDS = (("logits", 256, np.float32), ("probs", 256, np.float32),
          ("ids", 8, np.uint32), ("weights", 8, np.float32))


def _witness(name, case):
    logits, probs, ids = case.logits[0], case.probs[0], case.ids[0].tolist()
    if name == "equal":
        return np.all(probs == 1/256) and np.all(logits == 0) and ids == list(range(8))
    if name == "stable_witness":
        return logits[7] < logits[8] and probs[7] == probs[8] and ids == list(range(8))
    if name in ("tied_eighth", "rounded_tie"):
        return (ids == [251, 183, 147, 111, 87, 55, 8, 3]
                and probs[3] == probs[233] and np.count_nonzero(probs > probs[3]) == 7
                and (logits[3] == logits[233] if name == "tied_eighth" else logits[3] < logits[233]))
    return True


def compare(cases, bridge):
    """Compare synchronous bridge(x, router_w) outputs in original ID order."""
    report = {}
    ok = True
    for name in CASES:
        case = cases[name]
        actual = bridge(case.x, case.router_w)
        info = report[name] = {}
        for (field, width, dtype), output in zip(FIELDS, actual, strict=True):
            ref = getattr(case, field)
            if (ref.shape != (1, width) or ref.dtype != dtype
                    or not isinstance(output, np.ndarray) or output.dtype != dtype
                    or output.shape not in ((width,), (1, width)) or not output.flags.c_contiguous):
                raise ValueError(f"{name}.{field}: invalid layout or dtype")
            output = output.reshape(1, width)
            bad = ref.view(np.uint32) != output.view(np.uint32)
            if field == "ids":
                info["reference_ids"] = ref[0].tolist()
                info["actual_ids"] = output[0].tolist()
                ok &= len(set(info["reference_ids"])) == 8 and int(ref.max()) < 256
            else:
                bad |= ~np.isfinite(ref) | ~np.isfinite(output)
            count = int(np.count_nonzero(bad))
            info[field + "_mismatches"] = count
            ok &= count == 0
        ok &= bool(_witness(name, case))
    return dict(ok=ok, cases=report)


def worker(upstream, model, tmp):
    require_guard()
    cases = references(upstream, model)
    require_guard()
    from qwen4_router_bridge import open_bridge
    with open_bridge(tmp) as bridge:
        require_guard()
        results = compare(cases, bridge)
    require_guard()
    with (tmp / "results.json").open("x") as out:
        json.dump(results, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, action="store_true")
    parser.add_argument("upstream", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory:
        tmp = Path(directory)
        supervise([sys.executable, Path(__file__).resolve(), "--worker",
                   args.upstream.resolve(strict=True), args.model.resolve(strict=True), tmp],
                  args.output / "guard.json")
        results = json.loads((tmp / "results.json").read_bytes())
        with (args.output / "parity.json").open("x") as out:
            json.dump(dict(upstream_revision=REVISION, mlx=MLX, layer=0, **results), out, indent=2)
        if results["ok"] is not True:
            raise SystemExit("Router mismatch; see parity.json")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*map(Path, sys.argv[2:]))
    else:
        main()
