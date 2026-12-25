"""Materialize a flat Hugging Face cache snapshot as regular files on APFS."""
import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import tempfile


def verify(path, blob):
    if len(blob) == 64:
        digest = hashlib.sha256()
    elif len(blob) == 40:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    else:
        raise ValueError(f"Invalid Hub blob name: {blob}")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != blob:
        raise ValueError(f"Corrupt cache entry: {path.name}")


def prepare(snapshot, output):
    snapshot = snapshot.resolve(strict=True)
    if snapshot.parent.name != "snapshots" or not (snapshot/"manifest.json").is_file():
        raise ValueError("Expected a Hub snapshot with manifest.json")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    blobs = snapshot.parents[1]/"blobs"
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"weights"
        stage.mkdir()
        for entry in sorted(snapshot.iterdir()):
            source = entry.resolve(strict=True)
            if source.parent != blobs or not source.is_file():
                raise ValueError(f"Expected a flat Hub snapshot: {entry}")
            dest = stage/entry.name
            # Never fall back to a full copy on a nearly full disk.
            if clone(os.fsencode(source), os.fsencode(dest), 0):
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), str(source))
            verify(dest, source.name)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.snapshot, args.output)
