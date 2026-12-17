"""CPU counterexamples for the production mean-key page selector, not model quality."""
import tempfile
import unittest

import numpy as np

from tests.ssd.test_native_ssd_slot import Native, build, END


class RankingFailureModes(unittest.TestCase):
    def test_mean_key_can_drop_page_with_nearly_all_attention_mass(self):
        with tempfile.TemporaryDirectory() as directory:
            native = Native(build(directory), directory, 32)
            try:
                kv = np.zeros((2, 8, 24, 128), dtype=np.float16)
                kv[0, :, :8, 0] = -4
                kv[0, :, 0, 0] = 20  # Salient token; page mean is -1.
                kv[0, :, 8:16, 0] = .5
                q = np.zeros((1, 8, 128), dtype=np.float32)
                q[:, :, 0] = 8
                native.append(0, kv)
                _, descriptors, selection = native.run(q, [(24, 24, 24)], 0, 1)
                selected = descriptors[selection[0, 0][selection[0, 0] != END], 0].tolist()
                self.assertEqual(selected, [8])
                logits = kv[0, 0, :, 0].astype(np.float64) * 8 / np.sqrt(128)
                probabilities = np.exp(logits - logits.max())
                probabilities /= probabilities.sum()
                omitted_mass = float(probabilities[:8].sum())
                self.assertGreater(omitted_mass, .9999)
                print(f"mean-key counterexample: selected={selected}, omitted attention mass={omitted_mass:.8f}")
            finally:
                native.close()

    def test_no_selection_loss_until_budget_is_exceeded(self):
        with tempfile.TemporaryDirectory() as directory:
            native = Native(build(directory), directory, 128)
            try:
                rng = np.random.default_rng(72)
                native.append(0, rng.normal(size=(2, 8, 104, 128)).astype(np.float16))
                q = rng.normal(size=(1, 8, 128)).astype(np.float32)
                for visible in (8, 32, 64, 96):
                    _, descriptors, selection = native.run(q, [(visible, visible, visible)], 32, 8)
                    chosen = descriptors[selection[0, 0][selection[0, 0] != END], 0].tolist()
                    self.assertEqual(chosen, list(range(0, visible, 8)))
                _, _, selection = native.run(q, [(104, 104, 104)], 32, 8)
                self.assertEqual(int((selection[0, 0] != END).sum()), 12)
            finally:
                native.close()


if __name__ == "__main__":
    unittest.main()
