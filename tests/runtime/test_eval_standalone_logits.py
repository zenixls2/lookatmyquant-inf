"""Check the baseline and candidate quality gates on witnessed synthetic logits."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.evaluation.eval_standalone_logits import evaluate
from verification_reference import ReferenceLogits


class StandaloneQualityTests(unittest.TestCase):
    def test_baseline_and_regression(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference"
            identity = {"tokens": [0, 1, 1], "environment": {}}
            logits = np.array([[0, 2], [0, 2]], dtype=np.float32)
            writer = ReferenceLogits(path, identity)
            for index, row in enumerate(logits):
                writer.record(index, row)
            writer.finish()
            reference = ReferenceLogits(path, identity)
            report = {"mode": "teacher", "shared_loop_kv": True,
                      "full_logits_input_ids": [0, 1],
                      "prefill_picks": [1], "output_ids": [1, 1]}
            baseline = evaluate(report, logits, reference)
            self.assertTrue(baseline["summary"]["quality_gate_passed"])
            self.assertIsNone(baseline["summary"]["cumulative_gate_passed"])
            exact = evaluate(report, logits, reference, baseline)
            self.assertTrue(exact["summary"]["quality_gate_passed"])
            changed = logits.copy()
            changed[:, 1] -= np.float32(.001)
            regression = evaluate(report, changed, reference, baseline)
            self.assertFalse(regression["summary"]["cumulative_gate_passed"])
            self.assertFalse(regression["summary"]["quality_gate_passed"])
            with self.assertRaisesRegex(ValueError, "complete corpus"):
                evaluate({**report, "full_logits_input_ids": [0]}, logits[:1], reference)
            reference.witnesses[0]["sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "witness mismatch"):
                evaluate(report, logits, reference, baseline)


if __name__ == "__main__":
    unittest.main()
