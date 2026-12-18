"""Check native CPU loaders and full BF16 reconstruction against the source."""

import ctypes as ct
from pathlib import Path
import sys
from pack import tensors, np


def check(kind, src, expanded, libs):
    file = {"dspark": "mtp.safetensors", "dflash2": "model.safetensors"}[kind]
    lib = ct.CDLL(str(libs / f"libnative_{kind}.dylib"))
    args = [bytes(expanded / "config.json"), bytes(expanded / file)]
    if kind == "dspark":
        if not lib.native_dspark_validate_checkpoint(*args):
            raise ValueError("DSpark geometry")
    else:
        lib.native_dflash2_open.restype = ct.c_void_p
        model = lib.native_dflash2_open(*args)
        if not model:
            raise ValueError("DFlash2 geometry")
        lib.native_dflash2_close(ct.c_void_p(model))
    a, b = tensors(src / file), tensors(expanded / file)
    if a.keys() != b.keys():
        raise ValueError("Tensor inventory")
    energy = loss = 0.0
    for key, x in a.items():
        y = b[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(key)
        for i in range(0, x.size, 1 << 20):
            v, w = [
                (t.reshape(-1)[i : i + (1 << 20)].astype(np.uint32) << 16).view(np.float32)
                for t in (x, y)
            ]
            energy += np.sum(v * v, dtype=float)
            loss += np.sum((v - w) ** 2, dtype=float)
    if not 0 <= loss / energy < 0.05:
        raise ValueError(loss / energy)
    print(kind, len(a), "native load passed, full relative squared error", loss / energy)


if __name__ == "__main__":
    check(sys.argv[1], *map(Path, sys.argv[2:]))
