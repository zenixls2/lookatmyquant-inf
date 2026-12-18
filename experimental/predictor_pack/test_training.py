"""Small offline regressions. Full model smoke tests run separately under the guard."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import repack_originals
from pack import encoder, encode, signs
from verify import inverse, unpack


class ScratchInputs(unittest.TestCase):
    def test_metadata_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"{}"
            sha = hashlib.sha256(data).hexdigest()
            for kind in ("dspark", "dflash2"):
                repo = (
                    "repo",
                    "rev",
                    {"config.json": sha, "weights.safetensors": "never"},
                )
                with (
                    patch.dict(repack_originals.REPOS, {kind: repo}),
                    patch.object(repack_originals, "urlopen") as fetch,
                ):
                    import io

                    fetch.return_value = io.BytesIO(data)
                    folder = repack_originals.obtain(
                        root, kind, False, config_only=True
                    )
                    self.assertEqual(fetch.call_count, 1)
                    self.assertEqual(
                        [x.name for x in folder.iterdir()], ["config.json"]
                    )
                    (folder / "config.json").write_bytes(b"bad")
                    with self.assertRaises(ValueError):
                        repack_originals.obtain(root, kind, True, config_only=True)

    def test_refined_reconstruction(self):
        rng = np.random.default_rng(51)
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / name for name in ("base", "refined")]
            for d in dirs:
                d.mkdir()
            fns = [encoder(d, i == 1) for i, d in enumerate(dirs)]
            for n in (512, 2304):
                raw = (
                    rng.normal(size=(7, n)).astype(np.float32).view(np.uint32) >> 16
                ).astype(np.uint16)
                source = (raw.astype(np.uint32) << 16).view(np.float32)
                sign = signs(n, 11)
                for bits in (3, 4, 5, 6, 8):
                    table = (
                        rng.normal(size=4096)
                        if bits == 3
                        else np.linspace(-4, 4, 1 << bits)
                    ).astype(np.float32)
                    losses = []
                    for fn in fns:
                        codes, scale, error = encode(fn, raw, sign, table, bits)
                        y = inverse(
                            table[unpack(codes, n, bits)] * scale[:, None], sign
                        )
                        losses.append(np.sum((source - y) ** 2, axis=1))
                        self.assertAlmostEqual(
                            error, losses[-1].sum() / np.sum(source**2), places=5
                        )
                    self.assertTrue(np.all(losses[1] <= losses[0] + 1e-5))

    def test_validation_split(self):
        from train import check_split

        check_split([[1, 2]], [[2, 3]])
        check_split([[1, 2]], [])
        for validation in ([[1, 2]], [[2, 3], [2, 3]]):
            with self.assertRaisesRegex(ValueError, "Repeated validation tokens"):
                check_split([[1, 2]], validation)

    def test_window_coverage(self):
        from train import window_start

        for count in (1, 8, 12, 15, 60, 248):
            for stride in (1, 4, 7, 32):
                starts = [window_start(count, stride, i) for i in range(count)]
                self.assertEqual(sorted(starts), list(range(count)))
                self.assertEqual(window_start(count, stride, count), 0)
