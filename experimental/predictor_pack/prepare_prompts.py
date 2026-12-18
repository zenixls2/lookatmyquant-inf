"""Produce deterministic document-disjoint Qwen4 prompt splits on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

from pack import digest


def prepare(root, tokenizer_path, out, counts, seed):
    from tokenizers import Tokenizer

    if len(counts) != 3 or min(counts) < 1:
        raise ValueError(
            "Require positive train, validation and test counts per domain"
        )
    tok = Tokenizer.from_file(str(tokenizer_path))
    splits = {name: [] for name in ("train", "valid", "test")}
    domains = sorted(
        p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not domains:
        raise ValueError("Expected a directory per domain")
    used = set()
    for domain in domains:
        candidates = []
        for path in sorted(domain.rglob("*.txt")):
            text = path.read_text(encoding="utf8").strip()
            sha = hashlib.sha256(text.encode()).hexdigest()
            order = hashlib.sha256(f"{seed}:{sha}".encode()).digest()
            candidates.append((order, sha, path))
        if len(candidates) < sum(counts):
            raise ValueError(f"Too few documents in {domain.name}")
        ordered = iter(sorted(candidates))
        for rows, count in zip(splits.values(), counts):
            for _ in range(count):
                _, sha, path = next(ordered)
                text = path.read_text(encoding="utf8").strip()
                if hashlib.sha256(text.encode()).hexdigest() != sha:
                    raise ValueError("Document changed during preparation")
                # Keep only a bounded opening. The capture and evaluator both
                # truncate this string to 128 tokens after encoding.
                prompt = text[:2048]
                ids = tuple(tok.encode(prompt, add_special_tokens=False).ids[:128])
                normalized = " ".join(
                    tok.decode(list(ids), skip_special_tokens=False).split()
                ).casefold()
                if len(ids) < 2 or not normalized or ids in used or normalized in used:
                    raise ValueError(f"Short or repeated prompt at {path}")
                used.update((ids, normalized))
                rows.append(
                    dict(prompt=prompt, document_sha256=sha, domain=domain.name)
                )
    out.mkdir()
    manifest = dict(
        seed=seed,
        tokenizer=digest(tokenizer_path),
        source=digest(Path(__file__)),
        counts_per_domain={},
        files={},
    )
    for (name, rows), count in zip(splits.items(), counts):
        path = out / (name + ".jsonl")
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf8",
        )
        manifest["counts_per_domain"][name] = count
        manifest["files"][path.name] = digest(path)
    (out / "splits.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--counts", nargs=3, type=int, required=True, metavar=("TRAIN", "VALID", "TEST")
    )
    parser.add_argument("--seed", type=int, default=1234)
    a = parser.parse_args()
    prepare(a.corpus, a.target / "tokenizer.json", a.out, a.counts, a.seed)
