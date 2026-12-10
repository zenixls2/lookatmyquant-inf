"""Lossless, fingerprinted serial logits for repeated verification experiments."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np


def fingerprint(upstream, checkpoint, ids):
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def manifest(root, files):
        return {str(path.relative_to(root)): digest(path) for path in sorted(files)}

    candidate_flags = {
        "LAMQ_SERIAL_BATCH_ATTENTION", "LAMQ_SERIAL_BATCH_ROUTER",
        "LAMQ_VERIFY_SELECTIVE_CLONE",
    }
    return {
        "schema": 1,
        "tokens": list(ids),
        "checkpoint": manifest(checkpoint, (p for p in checkpoint.rglob("*") if p.is_file())),
        "upstream": manifest(upstream, (upstream / "runtime_mlx").rglob("*.py")),
        "mlx": importlib.metadata.version("mlx"),
        "platform": platform.platform(),
        "environment": {
            k: v for k, v in os.environ.items()
            if k.startswith(("LAMQ_", "MLX_", "METAL_", "NATIVE_"))
            and k not in candidate_flags
        },
    }


class ReferenceLogits:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.identity = identity
        self.count = len(identity["tokens"]) - 1
        self.written = 0
        self.array = None
        self.witnesses = []
        self.hit = self.directory.exists()
        self.temporary = None
        if self.hit:
            metadata = json.loads((self.directory / "identity.json").read_text())
            if metadata != identity:
                raise ValueError("Serial reference fingerprint mismatch; use a new cache directory")
            self.array = np.load(self.directory / "logits.npy", mmap_mode="r", allow_pickle=False)
            if self.array.ndim != 2 or self.array.shape[0] != self.count or self.array.dtype != np.float32:
                raise ValueError("Invalid serial reference logits")
            self.witnesses = json.loads((self.directory / "witnesses.json").read_text())
            if len(self.witnesses) != self.count:
                raise ValueError("Invalid serial reference witnesses")
        else:
            self.directory.parent.mkdir(parents=True, exist_ok=True)
            self.temporary = tempfile.TemporaryDirectory(dir=self.directory.parent)

    @staticmethod
    def logit_hash(logits):
        return hashlib.sha256(np.ascontiguousarray(logits, dtype=np.float32)).hexdigest()

    def record(self, index, logits, metrics=None):
        if self.hit:
            raise ValueError("Cannot overwrite a serial reference")
        if index != self.written:
            raise ValueError("Serial reference rows must be recorded in order")
        if self.array is None:
            self.array = np.lib.format.open_memmap(
                Path(self.temporary.name) / "logits.npy", mode="w+",
                dtype=np.float32, shape=(self.count, logits.size))
        self.array[index] = logits
        self.witnesses.append({"sha256": self.logit_hash(logits), "metrics": metrics})
        self.written += 1

    def finish(self):
        if self.hit:
            return
        if self.written != self.count:
            raise ValueError("Incomplete serial reference")
        self.array.flush()
        self.array = None
        staging = Path(self.temporary.name)
        (staging / "identity.json").write_text(json.dumps(self.identity, indent=2))
        (staging / "witnesses.json").write_text(json.dumps(self.witnesses))
        staging.rename(self.directory)
        self.temporary.cleanup()
