"""Offline shared expert checks: sparse fixtures and installed split headers only."""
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
FORMATS = ("lm5", "lm6", "lm8", "rtr3", "rtr4", "nvfp4r")
PACKED = ("codes", "scales", "s_in", "block_scales", "outer", "s_blk")
PROJS = ("gate", "up", "down")


class Part(C.Structure):
    _fields_ = [("offset", C.c_size_t), ("bytes", C.c_size_t)]


class Projection(C.Structure):
    _fields_ = [(k, C.c_uint32) for k in ("format", "m", "n", "lora_rank")] + [
        (k, Part) for k in PACKED + ("lut", "row_scale", "lora_a", "lora_b")]


class Layer(C.Structure):
    _fields_ = [(k, C.c_int) for k in ("fd", "steering_fd", "luts_fd")] + [
        (k, Projection) for k in PROJS] + [("shared_gate_w", Part)]


def spans(path):
    with path.open("rb", buffering=0) as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    return {k: (8 + n + a, b - a) for k, t in header.items() if k != "__metadata__"
            for a, b in [t["data_offsets"]]}


def sparse(path, tensors, corrupt=None):
    header = {}
    size = 0
    for name, (dtype, shape) in tensors.items():
        end = size + math.prod(shape) * {"U8": 1, "I8": 1, "F16": 2, "BF16": 2, "F32": 4}[dtype]
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[size, end])
        size = end
    if corrupt:
        corrupt(header)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as f:
        f.write(len(raw).to_bytes(8, "little") + raw)
        f.truncate(f.tell() + size)


def fixture(root):
    steering = {}
    for i in range(2):
        packed, linears = {}, {}
        steering[f"model.language_model.layers.{i}.mlp.shared_expert_gate.weight"] = ("BF16", [1, 2048])
        for proj in PROJS:
            sub = f"mlp.shared_expert.{proj}_proj"
            prefix = f"lin.{sub}."
            m, n = (2048, 512) if proj == "down" else (512, 2048)
            steering[f"lora.{i}.{sub}.A"] = ("F16", [16, n])
            steering[f"lora.{i}.{sub}.B"] = ("F16", [m, 16])
            linears[sub] = dict(fmt="lm8", shape=[m, n], out_rot=False, lora_rank=16)
            if i == 1 and proj == "gate":
                linears[sub].update(fmt="nvfp4r", has_row_scale=True)
                steering[f"stage4_row_scale.{i}.{sub}"] = ("F16", [m])
                packed[prefix + "codes"] = ("U8", [m, n // 2])
                packed[prefix + "outer"] = ("F32", [1])
                packed[prefix + "block_scales"] = ("U8", [m, n // 16])
                packed[prefix + "s_blk"] = ("I8", [16])
            else:
                packed[prefix + "codes"] = ("U8", [m, n])
                packed[prefix + "scales"] = ("F16", [m])
                packed[prefix + "s_in"] = ("I8", [n])
        meta = dict(layer_idx=i, is_split=True, linears=linears)
        (root / f"layer_{i:02}_meta.json").write_text(json.dumps(meta))
        sparse(root / f"layer_{i:02}_packed.safetensors", packed)
    sparse(root / "steering.safetensors", steering)
    sparse(root / "luts.safetensors", {"lm8": ("F32", [256])})
    return meta, packed, steering


class SharedIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "shared.dylib"
        subprocess.run(["clang", "-dynamiclib", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                        "native_qwen4_shared_index.m", "-framework", "Foundation", "-o", lib],
                       cwd=ROOT, check=True)
        dll = C.CDLL(str(lib))
        cls.open = dll.native_qwen4_shared_index_open
        cls.open.argtypes, cls.open.restype = [C.c_char_p, C.c_size_t], C.c_void_p
        cls.layer = dll.native_qwen4_shared_index_layer
        cls.layer.argtypes, cls.layer.restype = [C.c_void_p, C.c_uint32], C.POINTER(Layer)
        cls.destroy = dll.native_qwen4_shared_index_destroy
        cls.destroy.argtypes, cls.destroy.restype = [C.c_void_p], None

    def check_model(self, root, count):
        def check(p, directory, name):
            self.assertEqual((p.offset, p.bytes), directory.get(name, (0, 0)), name)

        steering = spans(root / "steering.safetensors")
        luts = spans(root / "luts.safetensors")
        index = self.open(bytes(root), count)
        self.assertTrue(index)
        fds = set()
        try:
            self.assertFalse(self.layer(index, count))
            for i in range(count):
                layer = self.layer(index, i).contents
                path = root / f"layer_{i:02}_packed.safetensors"
                packed = spans(path)
                meta = json.loads((root / f"layer_{i:02}_meta.json").read_text())["linears"]
                for fd, file in [(layer.fd, path), (layer.steering_fd, root / "steering.safetensors"),
                                 (layer.luts_fd, root / "luts.safetensors")]:
                    self.assertTrue(os.path.samefile(fd, file))
                    self.assertEqual(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)
                    fds.add(fd)
                check(layer.shared_gate_w, steering, f"model.language_model.layers.{i}.mlp.shared_expert_gate.weight")
                for proj in PROJS:
                    p = getattr(layer, proj)
                    sub = f"mlp.shared_expert.{proj}_proj"
                    info = meta[sub]
                    self.assertEqual((FORMATS[p.format], [p.m, p.n], p.lora_rank),
                                     (info["fmt"], info["shape"], 16))
                    for key in PACKED:
                        check(getattr(p, key), packed, f"lin.{sub}.{key}")
                    check(p.lut, luts, info["fmt"])
                    check(p.row_scale, steering, f"stage4_row_scale.{i}.{sub}")
                    check(p.lora_a, steering, f"lora.{i}.{sub}.A")
                    check(p.lora_b, steering, f"lora.{i}.{sub}.B")
        finally:
            self.destroy(index)
        for fd in fds:
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_installed(self):
        if not MODEL.exists() and "QWEN4_SPLIT_MODEL" not in os.environ:
            self.skipTest("set QWEN4_SPLIT_MODEL for installed headers")
        self.check_model(MODEL, 40)

    def test_sparse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            self.check_model(root, 2)
            for n in (0, 3, 41):
                self.assertFalse(self.open(bytes(root), n))

    def test_reject_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for change in [dict(fmt="lm8"), dict(shape=[2048, 512]), dict(out_rot=0),
                           dict(lora_rank=16.0), dict(has_row_scale=False)]:
                with self.subTest(change=change):
                    meta, _, _ = fixture(root)
                    meta["linears"]["mlp.shared_expert.gate_proj"].update(change)
                    (root / "layer_01_meta.json").write_text(json.dumps(meta))
                    self.assertFalse(self.open(bytes(root), 2))

    def test_reject_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate = "lin.mlp.shared_expert.gate_proj."
            for file, key, replacement in [
                ("layer_01_packed", gate + "s_blk", ("U8", [16])),
                ("layer_01_packed", gate + "outer", ("F32", [])),
                ("layer_01_packed", gate + "codes", ("U8", [1024, 512])),
                ("layer_01_packed", gate + "block_scales", ("U8", [512, 64])),
                ("layer_01_packed", gate + "s_out", ("I8", [512])),
                ("steering", "lora.1.mlp.shared_expert.up_proj.B", ("F16", [16, 512])),
                ("steering", "stage4_row_scale.1.mlp.shared_expert.gate_proj", None),
                ("steering", "model.language_model.layers.1.mlp.shared_expert_gate.weight", ("F16", [1, 2048])),
                ("luts", "lm8", ("F32", [128])),
            ]:
                with self.subTest(key=key):
                    _, packed, steering = fixture(root)
                    tensors = {"layer_01_packed": packed, "steering": steering, "luts": {}}[file]
                    if replacement:
                        tensors[key] = replacement
                    else:
                        del tensors[key]
                    sparse(root / (file + ".safetensors"), tensors)
                    self.assertFalse(self.open(bytes(root), 2))

    def test_reject_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, packed, _ = fixture(root)
            path = root / "layer_01_packed.safetensors"
            for start in (0, -1, 1.5, 2**64):
                def corrupt(header):
                    header["lin.mlp.shared_expert.gate_proj.outer"]["data_offsets"] = [start, start + 4]
                sparse(path, packed, corrupt)
                self.assertFalse(self.open(bytes(root), 2))
            sparse(path, packed)
            os.truncate(path, path.stat().st_size - 1)
            self.assertFalse(self.open(bytes(root), 2))


if __name__ == "__main__":
    unittest.main()
