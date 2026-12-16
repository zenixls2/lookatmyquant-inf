"""CPU-only transaction tests and parity with the pinned NumPy codec."""
import ast
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
UPSTREAM = Path.home() / "qwen4-upstream-review"
PIN = "0abf32d8cfdf5a4c414297c353867d416ef0cd96"
U32 = ct.c_uint32
Rows = U32 * 16


class State(ct.Structure):
    _fields_ = [("position", U32), ("history", U32 * 2), ("token", U32), ("pending", U32)]


class PleIds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "ple.so"
        subprocess.run(["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", "native_qwen4_ple_ids.c", "-o", lib],
                       cwd=ROOT, check=True)
        cls.api = ct.CDLL(str(lib))
        ptr = ct.POINTER(State)
        cls.api.native_qwen4_ple_ids_init.argtypes = [ptr]
        cls.api.native_qwen4_ple_ids_init.restype = None
        cls.api.native_qwen4_ple_ids_next.argtypes = [ptr, U32, U32, ct.POINTER(U32)]
        cls.api.native_qwen4_ple_ids_finish.argtypes = [ptr, U32, ct.c_int]

    def setUp(self):
        self.state = State()
        self.api.native_qwen4_ple_ids_init(self.state)
        self.reserve = self.api.native_qwen4_ple_ids_next
        self.finish = self.api.native_qwen4_ple_ids_finish

    def test_rollback(self):
        s, ids = self.state, Rows()
        self.assertEqual(list(s.history), [248044, 248044])
        self.assertFalse(self.finish(s, 0, 1))
        self.assertTrue(self.reserve(s, 0, 42, ids))
        self.assertEqual(list(ids), [
            5998820, 14601799, 24612208, 37333136, 42379258, 50490979, 65956499, 74891934,
            89619142, 92046996, 108749534, 110789850, 124470921, 136329843, 141801273, 152159428])
        self.assertTrue(self.finish(s, 0, 1))
        committed = bytes(s)
        self.assertFalse(self.reserve(s, 0, 1, ids))
        self.assertFalse(self.reserve(s, 1, 248320, ids))
        self.assertFalse(self.reserve(s, 1, 1, None))
        self.assertEqual(bytes(s), committed)
        self.assertTrue(self.reserve(s, 1, 248319, ids))
        pending, original = bytes(s), bytes(ids)
        self.assertFalse(self.reserve(s, 1, 99, ids))
        self.assertFalse(self.finish(s, 2, 1))
        self.assertFalse(self.finish(s, 1, -1))
        self.assertEqual((bytes(s), bytes(ids)), (pending, original))
        self.assertTrue(self.finish(s, 1, 0))
        self.assertEqual(bytes(s), committed)
        self.assertTrue(self.reserve(s, 1, 248319, ids))
        self.assertEqual(bytes(ids), original)
        self.assertTrue(self.finish(s, 1, 1))
        self.assertEqual(list(s.history), [42, 248319])

    @unittest.skipUnless(UPSTREAM.is_dir() and MODEL.is_dir(), "requires pinned checkout and T1")
    def test_pinned_codec(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required for pinned reference")
        # Extract only the NumPy function, avoiding CUDA/MLX module initialization.
        source = subprocess.check_output(
            ["git", "show", f"{PIN}:runtime_cuda/qwen4/codec.py"], cwd=UPSTREAM)
        name = "compute_qwen4_ngram_ids_np"
        node = next(n for n in ast.parse(source).body if getattr(n, "name", "") == name)
        scope = {"np": np}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "codec.py", "exec"), scope)
        cfg = json.loads((MODEL / "config.json").read_text())["text_config"]
        self.assertEqual(cfg["ple_layer_ids"], [2])
        eos, vocab = cfg["eos_token_id"], cfg["vocab_size"]
        with (MODEL / "steering.safetensors").open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            start = f.tell()

            def vector(key):
                desc = header["model.language_model.layers.1.ple.ple_embedding." + key]
                self.assertEqual(desc["dtype"], "I64")
                a, b = desc["data_offsets"]
                f.seek(start + a)
                return np.frombuffer(f.read(b - a), dtype="<i8")

            args = [vector(k) for k in ("layer_multipliers", "ngram_heads_vocab_sizes",
                                         "ngram_heads_offsets")]
        tokens = np.random.default_rng(42).integers(vocab, size=(1, 2048))
        tokens[0, :9] = [42, vocab-1, eos, 42, 0, eos, eos, 0, 1]
        tokens[0, 53::53] = eos
        expected, ctx = scope[name](tokens, [[eos, eos]], *args, eos,
                                    cfg["ngram_size"], cfg["heads_per_ngram"])
        s, ids = self.state, Rows()
        for pos, token in enumerate(tokens[0]):
            if pos % 3 == 0:
                self.assertTrue(self.reserve(s, pos, eos, ids))
                self.assertTrue(self.finish(s, pos, 0))
            self.assertTrue(self.reserve(s, pos, int(token), ids))
            self.assertEqual(list(ids), expected[0, pos].tolist(), f"position {pos}")
            self.assertTrue(self.finish(s, pos, 1))
        self.assertEqual(list(s.history), ctx[0].tolist())


if __name__ == "__main__":
    unittest.main()
