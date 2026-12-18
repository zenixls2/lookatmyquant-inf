"""CPU-only alignment and verifier tests for the Qwen4 diffusion extension."""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from prefix_bundle import copy_weight
from prefix_data import digest
from prefix_eval import commit
from prefix_model import fit_prior
from prefix_train import prefix_counts, windows


class PrefixTests(unittest.TestCase):
    def test_residual_prior_uses_causal_states(self):
        context = np.random.default_rng(7).standard_normal((4, 8192), dtype=np.float32)
        x, _, y, _ = np.split(context, 4, axis=1)
        clean = np.stack([0.5 * x + 0.25 * y, 0.75 * y - x], axis=1)
        expected = [[0.5, 0.25], [-1, 0.75]]
        np.testing.assert_allclose(fit_prior(context, clean), expected, atol=1e-6)
        context[:, 2048:4096] = 0
        context[:, 6144:] = 0
        np.testing.assert_allclose(fit_prior(context, clean), expected, atol=1e-6)

    def test_independent_weight_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in (16, 1024 * 1024):
                src, out = root / f"weight {n}", root / f"bundle {n}"
                src.write_bytes(b"x" * n)
                copy_weight(src, out)
                self.assertEqual(digest(src), digest(out))
                self.assertFalse(src.samefile(out))
                with out.open("r+b") as f:
                    f.write(b"y")
                self.assertEqual(src.read_bytes(), b"x" * n)

    def test_verified_prefix(self):
        ref = [2, 4, 6, 8]
        for i in range(4):
            draft = ref[:i] + [99] * (3 - i)
            self.assertEqual(commit(draft, ref), ref[: i + 1])
        with self.assertRaises(ValueError):
            commit([3], [3])

    def test_no_credit_after_error(self):
        truth = np.array([[1, 2, 3], [4, 5, 6], [1, 2, 3]])
        picks = np.array([[0, 2, 3], [4, 7, 6], [1, 2, 3]])
        self.assertEqual(prefix_counts(truth, picks).tolist(), [2, 1, 1])

    def test_two_token_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for start, split in enumerate(("train", "valid")):
                path = root / (split + "-0.npz")
                np.savez(
                    path,
                    ids=[start, 1, 2, 3, 4, 5, 6, 7],
                    start=2,
                    first=[[3, 4], [4, 9], [5, 6], [6, 7], [7, 8]],
                    hidden=np.arange(5)[:, None] * np.ones((5, 2048)),
                    context=np.zeros((5, 8192)),
                )
                files[path.name] = digest(path)
            train, valid = windows(root, dict(files=files, near=2), 2)
            self.assertEqual(train[1][:, :, 0].tolist(), [[2, 3]])
            self.assertEqual(train[2].tolist(), [[3, 4, 5, 6]])
            self.assertEqual(valid[2].tolist(), [[3, 4, 5, 6], [4, 5, 6, 7]])
            self.assertEqual(valid[3].tolist(), [[3, 4], [4, 9]])
            with self.assertRaisesRegex(ValueError, "malformed"):
                windows(root, dict(files=files), 2)

    def test_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}

            def write(split, start):
                path = root / (split + "-0.npz")
                np.savez(
                    path,
                    ids=[start, 1, 2, 3, 4, 5, 6],
                    start=2,
                    first=[3, 9, 5, 6],
                    hidden=np.arange(4)[:, None] * np.ones((4, 2048)),
                    context=np.arange(4)[:, None] * np.ones((4, 8192)),
                )
                files[path.name] = digest(path)

            write("train", 0)
            write("valid", 4)
            train, valid = windows(root, dict(files=files), 2)
            self.assertEqual(train[0][:, 0].tolist(), [0])
            self.assertEqual(train[1][0, :, 0].tolist(), [1, 2])
            self.assertEqual(train[2].tolist(), [[3, 4, 5]])
            self.assertEqual(valid[2].tolist(), [[3, 4, 5], [4, 5, 6]])
            self.assertEqual(valid[3].tolist(), [3, 9])
            write("valid", 0)
            with self.assertRaises(ValueError):
                windows(root, dict(files=files), 2)
            files["valid-0.npz"] = "bad"
            with self.assertRaisesRegex(ValueError, "hash"):
                windows(root, dict(files=files), 2)


if __name__ == "__main__":
    unittest.main()
