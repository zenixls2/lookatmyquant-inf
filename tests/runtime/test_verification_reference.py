import tempfile
import unittest
from pathlib import Path

import numpy as np

from verification_reference import ReferenceLogits


class ReferenceLogitsTests(unittest.TestCase):
    def test_lossless_reuse_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "reference"
            identity = {"tokens": [1, 2, 3], "checkpoint": "original"}
            expected = np.array([[0.1, -2.3], [4.5, 0.0]], dtype=np.float32)
            writer = ReferenceLogits(path, identity)
            self.assertFalse(writer.hit)
            writer.record(0, expected[0], {"reference_nll": 1.0})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                writer.finish()
            writer.record(1, expected[1])
            writer.finish()
            reader = ReferenceLogits(path, identity)
            self.assertTrue(reader.hit)
            np.testing.assert_array_equal(reader.array, expected)
            self.assertEqual(reader.witnesses[0]["sha256"], reader.logit_hash(expected[0]))
            self.assertEqual(reader.witnesses[0]["metrics"], {"reference_nll": 1.0})
            changed = expected[0].copy()
            changed[0] = np.nextafter(changed[0], np.float32(1))
            self.assertNotEqual(reader.witnesses[0]["sha256"], reader.logit_hash(changed))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                ReferenceLogits(path, {**identity, "checkpoint": "changed"})
