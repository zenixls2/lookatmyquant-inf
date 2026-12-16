"""CPU-only GDN steering directory tests. Never load tensor data."""
import ctypes as C
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("QWEN4_SPLIT_MODEL", ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"))
FILE = "steering.safetensors"
FIELDS = {
    "in_proj_a": ("in_proj_a.weight", [32, 2048]),
    "in_proj_b": ("in_proj_b.weight", [32, 2048]),
    "conv1d": ("conv1d.weight", [8192, 1, 4]),
    "A_log": ("A_log", [32]),
    "dt_bias": ("dt_bias", [32]),
    "gdn_norm_w": ("norm.weight", [128]),
}


class Part(C.Structure):
    _fields_ = [("offset", C.c_size_t), ("bytes", C.c_size_t)]


class Layer(C.Structure):
    _fields_ = [("steering_fd", C.c_int)] + [(k, Part) for k in FIELDS]


def key(i, name):
    return f"model.language_model.layers.{i}.linear_attn.{name}"


def fixture():
    tensors = {"__metadata__": {"format": "test:bf16"}}
    size = 0
    for i in reversed(range(40)):
        if i % 4 != 3:
            for name, shape in FIELDS.values():
                end = size + 2 * math.prod(shape)
                tensors[key(i, name)] = dict(dtype="BF16", shape=shape, data_offsets=[size, end])
                size = end
    tensors["other"] = dict(dtype="F16", shape=[32], data_offsets=[size, size + 64])
    return tensors, size + 64


def write(root, tensors, size, duplicate=False):
    raw = json.dumps(tensors).encode()
    if duplicate:
        raw = raw.replace(b'"dtype":', b'"dtype":"F16","dtype":', 1)
    raw += b" " * (-len(raw) % 8)
    with (root / FILE).open("wb") as f:
        f.write(len(raw).to_bytes(8, "little") + raw)
        f.truncate(f.tell() + size)


class GDNIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "gdn.dylib"
        subprocess.run(["clang", "-dynamiclib", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                        "native_qwen4_gdn_index.m", "-framework", "Foundation", "-o", lib],
                       cwd=ROOT, check=True)
        dll = C.CDLL(str(lib))
        cls.open = dll.native_qwen4_gdn_index_open
        cls.open.argtypes, cls.open.restype = [C.c_char_p], C.c_void_p
        cls.layer = dll.native_qwen4_gdn_index_layer
        cls.layer.argtypes, cls.layer.restype = [C.c_void_p, C.c_uint32], C.POINTER(Layer)
        cls.destroy = dll.native_qwen4_gdn_index_destroy
        cls.destroy.argtypes, cls.destroy.restype = [C.c_void_p], None

    def check_model(self, root):
        with (root / FILE).open("rb", buffering=0) as f:
            n = int.from_bytes(f.read(8), "little")
            tensors = json.loads(f.read(n))
        index = self.open(os.fsencode(root))
        self.assertTrue(index)
        try:
            fd = self.layer(index, 0).contents.steering_fd
            self.assertTrue(os.path.samestat(os.fstat(fd), (root / FILE).stat()))
            self.assertEqual(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)
            self.assertFalse(os.get_inheritable(fd))
            for i in range(40):
                ptr = self.layer(index, i)
                self.assertEqual(bool(ptr), i % 4 != 3)
                if not ptr:
                    continue
                self.assertEqual(ptr.contents.steering_fd, fd)
                for field, (name, shape) in FIELDS.items():
                    t = tensors[key(i, name)]
                    self.assertEqual((t["dtype"], t["shape"]), ("BF16", shape))
                    a, b = t["data_offsets"]
                    p = getattr(ptr.contents, field)
                    self.assertEqual((p.offset, p.bytes), (8 + n + a, b - a), key(i, name))
            self.assertFalse(self.layer(index, 40))
            self.assertFalse(self.layer(index, 0xffffffff))
        finally:
            self.destroy(index)
        with self.assertRaises(OSError):
            os.fstat(fd)

    @unittest.skipUnless(MODEL.is_dir(), "Qwen4 split model unavailable")
    def test_installed(self):
        self.check_model(MODEL)

    def test_sparse(self):
        self.assertFalse(self.open(None))
        self.assertFalse(self.layer(None, 0))
        self.destroy(None)
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp), *fixture())
            self.check_model(Path(tmp))

    def test_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / FILE
            for name, edit in [
                ("wrong dtype", lambda d: d[key(38, "dt_bias")].update(dtype="F16")),
                ("transpose", lambda d: d[key(0, "in_proj_a.weight")].update(shape=[2048, 32])),
                ("squeezed", lambda d: d[key(1, "conv1d.weight")].update(shape=[8192, 4])),
                ("bool", lambda d: d[key(2, "conv1d.weight")].update(shape=[8192, True, 4])),
                ("float", lambda d: d[key(4, "norm.weight")].update(shape=[128.0])),
                ("wrong layer", lambda d: d.update({key(3, "A_log"): d.pop(key(38, "A_log"))})),
                ("extra", lambda d: d.update({key(3, "dt_bias"): d.pop("other")})),
                ("alias", lambda d: d["other"].update(data_offsets=d[key(0, "dt_bias")]["data_offsets"])),
                ("negative", lambda d: d["other"].update(data_offsets=[-64, 0])),
                ("overflow", lambda d: d["other"].update(shape=[2**62, 8])),
                ("offset", lambda d: d["other"].update(data_offsets=[2**64-64, 2**64])),
            ]:
                with self.subTest(name=name):
                    tensors, size = fixture()
                    edit(tensors)
                    write(root, tensors, size)
                    self.assertFalse(self.open(os.fsencode(root)))
            tensors, size = fixture()
            for delta, duplicate in [(-1, False), (1, False), (0, True)]:
                write(root, tensors, size + delta, duplicate)
                self.assertFalse(self.open(os.fsencode(root)))
            path.write_bytes(b"\xff" * 8)
            self.assertFalse(self.open(os.fsencode(root)))
            write(root, tensors, size)
            path.rename(root / "target")
            path.symlink_to("target")
            self.assertFalse(self.open(os.fsencode(root)))


if __name__ == "__main__":
    unittest.main()
