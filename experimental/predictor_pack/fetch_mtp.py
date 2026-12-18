"""Download only the original Qwen4 MTP tensors from pinned public model shards."""

import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REV}/"


def read_part(file, start, end):
    request = Request(BASE + file + f"?part={start}-{end}", headers={"Range": f"bytes={start}-{end-1}"})
    with urlopen(request, timeout=90) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes {start}-{end-1}/"
        ):
            raise ValueError("Server ignored requested range")
        value = response.read(end - start + 1)
        if len(value) != end - start:
            raise ValueError("Short read")
        return value


def fetch(out):
    if out.exists():
        raise FileExistsError(out)
    with urlopen(BASE + "model.safetensors.index.json", timeout=30) as response:
        index = json.load(response)["weight_map"]
    keys = {k: v for k, v in index.items() if k.startswith("mtp.")}
    if len(keys) != 31:
        raise ValueError("Unexpected MTP index")
    parts, tensors, cursor = [], {}, 0
    for file in sorted(set(keys.values())):
        (length,) = struct.unpack("<Q", read_part(file, 0, 8))
        if not 0 < length < 32 << 20:
            raise ValueError("Invalid shard header")
        data = json.loads(read_part(file, 8, 8 + length))
        for name in sorted(
            (k for k in keys if keys[k] == file), key=lambda k: data[k]["data_offsets"][0]
        ):
            entry = data[name]
            start, end = entry["data_offsets"]
            if entry["dtype"] != "BF16" or end <= start:
                raise ValueError(name)
            tensors[name] = dict(entry, data_offsets=[cursor, cursor + end - start])
            cursor += end - start
            start += 8 + length
            end += 8 + length
            if parts and parts[-1][0] == file and parts[-1][2] == start:
                parts[-1][2] = end
            else:
                parts.append([file, start, end])
    if cursor != 1717249536:
        raise ValueError("Unexpected weight size")
    print(parts, flush=True)
    header = json.dumps(tensors, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / out.name
        with path.open("xb") as dest:
            dest.write(struct.pack("<Q", len(header)) + header)
            for file, start, end in parts:
                for pos in range(start, end, 32 << 20):
                    dest.write(read_part(file, pos, min(end, pos + (32 << 20))))
                    print(dest.tell(), flush=True)
        if out.exists():
            raise FileExistsError(out)
        # Lock the extracted tensor order, offsets and contents to the tested revision.
        with path.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != "d68dc36bee95d4bb85f003722d552f8b55fc4c3e1f5e675b657971f62b33d718"
            ):
                raise ValueError("Unexpected extracted MTP digest")
        path.rename(out)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
