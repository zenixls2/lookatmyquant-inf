"""Audit matched MTP controls and count the suffix contributions of two recipes."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_prefix import check, read


def compare(left, right):
    runs = (left, right)
    reports = [check(root)["test"] for root in runs]
    a, b = [read(root / "traces/traces.json") for root in runs]
    if any(
        a[k] != b[k] for k in ("identity", "train", "valid", "limit", "tokens")
    ) or set(a["files"]) != set(b["files"]):
        raise ValueError("Different capture inputs")
    for name in a["files"]:
        with (
            np.load(left / "traces" / name) as x,
            np.load(right / "traces" / name) as y,
        ):
            for key in ("ids", "start", "hidden"):
                if not np.array_equal(x[key], y[key]):
                    raise ValueError(f"Different teacher trajectory in {name} at {key}")
            if not np.array_equal(
                x["first"].reshape(len(x["first"]), -1)[:, 0],
                y["first"].reshape(len(y["first"]), -1)[:, 0],
            ):
                raise ValueError(f"Different first MTP decisions in {name}")
    x, y = [read(root / "test.json") for root in runs]
    if (x["test"], x["tokens"]) != (y["test"], y["tokens"]) or [
        v["mtp"] for v in x["results"]
    ] != [v["mtp"] for v in y["results"]]:
        raise ValueError("Different test inputs or per-prompt MTP controls")
    rows = []
    for doc, report in zip((a, b), reports):
        near = doc.get("near", 1)
        hits = report["hybrid"]["hits"]
        rows.append(
            dict(
                near=near,
                eligible=hits[near - 1],
                first_suffix_hits=hits[near],
                extra_tokens=sum(hits[near:]),
                mtp_extra_tokens=sum(report["mtp"]["hits"][near:]),
                mean=report["hybrid"]["mean"],
            )
        )
    return dict(mtp=reports[0]["mtp"], hybrids=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=2)
    print(json.dumps(compare(*parser.parse_args().runs), indent=2))
