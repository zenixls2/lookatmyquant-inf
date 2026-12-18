import unittest
import tempfile
from pathlib import Path
import numpy as np

from pack import encoder, encode, signs, factor
from verify import inverse, unpack


class NativeCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.fn = encoder(Path(cls.tmp.name))

    def test_round_trip(self):
        rng = np.random.default_rng(1)
        for n in (256, 2304, 5120, 6912, 9216):
            x = rng.normal(size=(5, n)).astype(np.float32)
            x[0] = 0
            raw = (x.view(np.uint32) >> 16).astype(np.uint16)
            x = (raw.astype(np.uint32) << 16).view(np.float32)
            sign = signs(n, 101)
            for bits in (3, 4, 5, 6, 8):
                with self.subTest(n=n, bits=bits):
                    lut = (rng.normal(size=4096) if bits == 3 else np.linspace(-4, 4, 1 << bits)).astype(
                        np.float32
                    )
                    c, s, error = encode(self.fn, raw, sign, lut, bits)
                    v = inverse(lut[unpack(c, n, bits)] * s[:, None], sign)
                    measured = np.sum((x - v) ** 2) / np.sum(x.astype(float) ** 2)
                    self.assertAlmostEqual(error, measured, places=5)
                    self.assertFalse(np.any(v[0]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            factor(7)
        x = np.full((1, 256), 0x7F80, np.uint16)
        with self.assertRaises(ValueError):
            encode(self.fn, x, signs(256, 1), np.arange(16, dtype=np.float32), 4)


class PredictorFiles(unittest.TestCase):
    def test_inkling_conversion(self):
        from unittest.mock import patch
        from pack import main, save, tensors
        from restore import restore
        from verify import verify

        for kind, filename, count in (
            ("dspark", "mtp.safetensors", 54),
            ("dflash2", "model.safetensors", 81),
        ):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp)
                out, tables = src / "packed", src / "tables.safetensors"
                config = src / "config.json"
                config.write_text("{}")
                save(tables, {"lm6": np.linspace(-4, 4, 64, dtype=np.float32)})
                arrays = {str(i): np.array([i], np.uint16) for i in range(count - 1)}
                arrays["proj"] = np.zeros((512, 512), np.uint16)
                if kind == "dflash2":
                    x = np.random.default_rng(42).normal(size=(512, 512)).astype(np.float32)
                    arrays["proj"][:] = x.view(np.uint32) >> 16
                save(src / filename, arrays)
                args = ["pack.py", kind, str(src), str(out), "--tables", str(tables)]
                with patch("sys.argv", args):
                    main()
                    with self.assertRaises(FileExistsError):
                        main()
                verify(src / filename, out, tables)
                expanded = src / "expanded"
                with self.assertRaisesRegex(ValueError, "LUT mismatch"):
                    restore(out, config, expanded)
                self.assertFalse(expanded.exists())
                restore(out, tables, expanded)
                result = tensors(expanded / filename)
                self.assertEqual(result.keys(), arrays.keys())
                for key, original in arrays.items():
                    if key != "proj":
                        np.testing.assert_array_equal(result[key], original)
                decoded = (result["proj"].astype(np.uint32) << 16).view(np.float32)
                if kind == "dspark":
                    # Inverse rotation may produce a signed zero.
                    np.testing.assert_array_equal(decoded, 0.0)
                else:
                    self.assertLess(np.mean((x - decoded) ** 2), 0.005)
