"""CPU-only split attention index: compare installed headers and sparse fixtures."""
from collections import Counter
import ctypes as C
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tests.qwen4.experts.test_native_qwen4_shared_index import MODEL, FORMATS, Part, Projection, spans


LINEAR = ("in_proj_qkv", "in_proj_z", "out_proj")
FULL = ("q_proj", "k_proj", "v_proj", "o_proj")
STEERING = {
    "q_norm": ("q_norm.weight", [256]),
    "k_norm": ("k_norm.weight", [256]),
    "idx_qk_w": ("indexer.index_qk_proj.weight", [640, 2048]),
    "idx_q_norm": ("indexer.q_layernorm.weight", [128]),
    "idx_k_norm": ("indexer.k_layernorm.weight", [128]),
}


class Layer(C.Structure):
    _fields_ = [(k, C.c_int) for k in ("fd", "steering_fd", "luts_fd")] + [
        ("full_attention", C.c_uint32)] + [(k, Projection) for k in LINEAR + FULL] + [
        (k, Part) for k in STEERING]


def sparse(path, tensors, edit=None):
    header, size = {}, 0
    for key, (dtype, shape) in tensors.items():
        end = size + math.prod(shape) * {"U8": 1, "I8": 1, "F16": 2, "BF16": 2, "F32": 4, "I32": 4}[dtype]
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[size, end])
        size = end
    if edit:
        edit(header)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as f:
        f.write(len(raw).to_bytes(8, "little") + raw)
        f.truncate(f.tell() + size)


def fixture(root):
    steering = {}
    sparse(root / "luts.safetensors", {fmt: ("F32", [4096 if fmt.startswith("rtr") else 2**int(fmt[-1])])
                                       for fmt in FORMATS[:5]})
    for i, codecs in enumerate(["rtr3 rtr3 lm6", "lm5 rtr4 lm6", "lm5 rtr4 lm6", "rtr4 lm8 lm8 lm5"]):
        packed, linears = {}, {}
        if i == 3:
            for name, shape in STEERING.values():
                steering[f"model.language_model.layers.{i}.self_attn.{name}"] = ("BF16", shape)
        for field, fmt in zip(FULL if i == 3 else LINEAR, codecs.split()):
            sub = ("self_attn." if i == 3 else "linear_attn.") + field
            m, n = {"in_proj_qkv": (8192, 2048), "in_proj_z": (4096, 2048),
                    "q_proj": (8192, 2048), "k_proj": (512, 2048),
                    "v_proj": (512, 2048)}.get(field, (2048, 4096))
            linears[sub] = dict(fmt=fmt, shape=[m, n], out_rot=False)
            if field != "in_proj_qkv":
                linears[sub]["lora_rank"] = 16
                steering[f"lora.{i}.{sub}.A"] = ("F16", [16, n])
                steering[f"lora.{i}.{sub}.B"] = ("F16", [m, 16])
            word = fmt not in ("lm6", "lm8")
            packed[f"lin.{sub}.codes"] = ("I32" if word else "U8", [m, n * int(fmt[-1]) // (32 if word else 8)])
            packed[f"lin.{sub}.scales"] = ("F16", [m])
            packed[f"lin.{sub}.s_in"] = ("I8", [n])
        (root / f"layer_{i:02}_meta.json").write_text(json.dumps(dict(layer_idx=i, is_split=True, linears=linears)))
        sparse(root / f"layer_{i:02}_packed.safetensors", packed)
    sparse(root / "steering.safetensors", steering)
    return steering, packed


class AttentionIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "attn.dylib"
        subprocess.run(["clang", "-dynamiclib", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                        "native_qwen4_attn_index.m", "-framework", "Foundation", "-o", lib],
                       cwd=ROOT, check=True)
        dll = C.CDLL(str(lib))
        cls.open = dll.native_qwen4_attn_index_open
        cls.open.argtypes, cls.open.restype = [C.c_char_p, C.c_size_t], C.c_void_p
        cls.layer = dll.native_qwen4_attn_index_layer
        cls.layer.argtypes, cls.layer.restype = [C.c_void_p, C.c_uint32], C.POINTER(Layer)
        cls.destroy = dll.native_qwen4_attn_index_destroy
        cls.destroy.argtypes, cls.destroy.restype = [C.c_void_p], None

    def check_model(self, root, count):
        steering = spans(root / "steering.safetensors")
        luts = spans(root / "luts.safetensors")
        formats, fds = Counter(), set()
        index = self.open(os.fsencode(root), count)
        self.assertTrue(index)

        def check(part, expected=(0, 0)):
            self.assertEqual((part.offset, part.bytes), expected)

        try:
            for i in range(count):
                layer = self.layer(index, i).contents
                full = i % 4 == 3
                self.assertEqual(layer.full_attention, full)
                file = root / f"layer_{i:02}_packed.safetensors"
                packed = spans(file)
                for fd, path in [(layer.fd, file), (layer.steering_fd, root / "steering.safetensors"),
                                 (layer.luts_fd, root / "luts.safetensors")]:
                    self.assertTrue(os.path.samestat(os.fstat(fd), path.stat()))
                    self.assertFalse(os.get_inheritable(fd))
                    self.assertEqual(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE, os.O_RDONLY)
                    fds.add(fd)
                linears = json.loads((root / f"layer_{i:02}_meta.json").read_text())["linears"]
                for field in LINEAR + FULL:
                    p = getattr(layer, field)
                    if full != (field in FULL):
                        self.assertEqual(bytes(p), bytes(Projection()))
                        continue
                    sub = ("self_attn." if full else "linear_attn.") + field
                    info = linears[sub]
                    formats[info["fmt"]] += 1
                    self.assertEqual(FORMATS[p.format], info["fmt"])
                    self.assertEqual([p.m, p.n], info["shape"])
                    self.assertEqual(p.lora_rank, info.get("lora_rank", 0))
                    for key in ("codes", "scales", "s_in"):
                        check(getattr(p, key), packed[f"lin.{sub}.{key}"])
                    check(p.lut, luts[info["fmt"]])
                    for key in ("block_scales", "outer", "s_blk", "row_scale"):
                        check(getattr(p, key))
                    for key in "AB":
                        check(getattr(p, "lora_" + key.lower()), steering.get(f"lora.{i}.{sub}.{key}", (0, 0)))
                for field, (name, _) in STEERING.items():
                    check(getattr(layer, field), steering.get(f"model.language_model.layers.{i}.self_attn.{name}", (0, 0)))
            self.assertEqual(len(fds), count + 2)
            self.assertFalse(self.layer(index, count))
            self.assertFalse(self.layer(index, 0xffffffff))
        finally:
            self.destroy(index)
        for fd in fds:
            with self.assertRaises(OSError):
                os.fstat(fd)
        return formats

    @unittest.skipUnless(MODEL.is_dir(), "Qwen4 split model unavailable")
    def test_installed(self):
        self.assertEqual(self.check_model(MODEL, 40), dict(lm5=28, lm6=38, lm8=36, rtr3=2, rtr4=26))

    def test_sparse(self):
        self.assertFalse(self.open(None, 1))
        self.assertFalse(self.layer(None, 0))
        self.destroy(None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            for n in (0, 5, 41):
                self.assertFalse(self.open(os.fsencode(root), n))
            self.check_model(root, 1)
            self.check_model(root, 4)

    def test_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            steering, packed = fixture(root)
            meta = root / "layer_00_meta.json"
            raw = meta.read_text()
            for before, after in [('false', '0'), ('"rtr3"', '"rtr4"'), ('8192', '8192.0'),
                                  ('false', 'false, "lora_rank": 16'), ('16', '8'),
                                  ('"layer_idx":', '"layer_idx": 1, "layer_idx":')]:
                meta.write_text(raw.replace(before, after, 1))
                self.assertFalse(self.open(os.fsencode(root), 4), after)
            meta.write_text(raw)
            aux = root / "steering.safetensors"
            sparse(aux, {**steering, "lora.0.linear_attn.in_proj_qkv.A": ("F16", [16, 2048])})
            self.assertFalse(self.open(os.fsencode(root), 4))
            sparse(aux, steering, lambda d: d["lora.3.self_attn.o_proj.B"].update(dtype="BF16"))
            self.assertFalse(self.open(os.fsencode(root), 4))
            sparse(aux, steering)
            path = root / "layer_03_packed.safetensors"
            k, v = ("lin.self_attn." + s + "_proj.codes" for s in "kv")
            for edit in [lambda d: d[k].update(shape=[2048, 512]),
                         lambda d: d[k].update(shape=[2**62, 4]),
                         lambda d: d[k].update(dtype="I8"),
                         lambda d: d[k].update(data_offsets=d[v]["data_offsets"]),
                         lambda d: d.update({"lin.linear_attn.out_proj.codes": d.pop(k)})]:
                sparse(path, packed, edit)
                self.assertFalse(self.open(os.fsencode(root), 4))
            sparse(path, {**packed, "lin.self_attn.q_proj.s_out": ("I8", [8192])})
            self.assertFalse(self.open(os.fsencode(root), 4))
            sparse(path, packed)
            path.rename(root / "target")
            path.symlink_to("target")
            self.assertFalse(self.open(os.fsencode(root), 4))


if __name__ == "__main__":
    unittest.main()
