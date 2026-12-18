"""CPU-only alignment and verifier tests for the Qwen4 diffusion extension."""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from prefix_data import digest
from prefix_eval import commit
from prefix_train import prefix_counts, windows


class PrefixTests(unittest.TestCase):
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
