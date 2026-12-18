"""Expand only a locally generated DSpark or DFlash2 pack for a BF16-only reader."""

from pack import Path, digest, json, tempfile, encoder, tensors, ct, np, factor, save, shutil
import sys


def restore(src, tables, out):
    if out.exists():
        raise FileExistsError(out)
    report = json.loads((src / "pack_report.json").read_text())
    name = {"dspark": "mtp.safetensors", "dflash2": "model.safetensors"}[report["kind"]]
    if digest(tables) != report["tables_sha256"]:
        raise ValueError("LUT mismatch")
    doc = json.loads((src / "lamq.json").read_text())
    if doc["format"] != "lamq-1" or doc["tables"]:
        raise ValueError("Expected LM matrices")
    data = tensors(src / "model.safetensors")
    lut = tensors(tables)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        enc = encoder(tmp)
        fn = ct.CDLL(str(tmp / "encode.dylib")).restore
        fn.argtypes = enc.argtypes[:-1]
        fn.restype = ct.c_int
        result = {}
        for key, info in doc["matrices"].items():
            m, n = info["shape"]
            bits = info["bits"]
            c, s, sign = [data.pop(key + "." + part) for part in ("codes", "scales", "s_in")]
            table = lut[f"lm{bits}"]
            if (
                type(m) != int
                or type(n) != int
                or type(bits) != int
                or not 0 < m <= 1 << 20
                or not 0 < n <= 16384
                or n % 32
                or bits not in (4, 5, 6, 8)
                or info["out_rot"]
                or c.shape != (m, n // 32 * bits)
                or c.dtype != np.int32
                or s.shape != (m,)
                or s.dtype != np.float16
                or sign.shape != (n,)
                or sign.dtype != np.int8
                or table.shape != (1 << bits,)
                or table.dtype != np.float32
            ):
                raise ValueError(key)
            h = factor(n)
            x = np.empty((m, n), np.uint16)
            if not fn(
                c.ctypes.data,
                m,
                n,
                sign.ctypes.data,
                h.ctypes.data,
                len(h),
                table.ctypes.data,
                bits,
                x.ctypes.data,
                s.ctypes.data,
            ):
                raise ValueError(key)
            result[key] = x
        if any(x.dtype != np.uint16 for x in data.values()) or result.keys() & data.keys():
            raise ValueError("Invalid dense data")
        dest = tmp / "expanded"
        dest.mkdir()
        save(dest / name, {**result, **data})
        shutil.copyfile(src / "config.json", dest / "config.json")
        dest.rename(out)


if __name__ == "__main__":
    restore(*map(Path, sys.argv[1:]))
