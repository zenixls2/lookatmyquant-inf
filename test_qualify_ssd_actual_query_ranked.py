import unittest
from pathlib import Path

import numpy as np

from qualify_ssd_actual_query_ranked import retrieval_score


class QualificationTest(unittest.TestCase):
    def test_retrieval_scores_only_answer_not_history(self):
        logits = np.array([[9, 0, 0], [0, 9, 0], [0, 0, 9], [0, 9, 0]], dtype=np.float32)
        report = dict(prompt_ids=[1, 2, 3], output_ids=[2, 1])
        score = retrieval_score(report, logits, [2, 1])
        self.assertTrue(score["exact"])
        self.assertEqual(score["predicted"], [2, 1])
        self.assertTrue(all(0 < n < .001 for n in score["nll"]))
        self.assertFalse(retrieval_score(report, logits, [1, 2])["exact"])

    def test_retrieval_rejects_incomplete_or_wrong_device_picks(self):
        report = dict(prompt_ids=[1, 2], output_ids=[1, 0])
        with self.assertRaises(ValueError):
            retrieval_score(report, np.zeros((2, 3), dtype=np.float32), [1, 0])
        with self.assertRaises(ValueError):
            retrieval_score(report, np.zeros((3, 3), dtype=np.float32), [1, 0])

    def test_teacher_feature_contract(self):
        source = Path(__file__).with_name("bench_native_target_checkpoint.m").read_text()
        self.assertIn('!teacher_draft || (!greedy && [spec[@"ssd_actual_q_ranked"] boolValue]', source)
        block = source[source.index("if (teacher_draft) {"):source.index("NSUInteger before=output.count;")]
        self.assertIn("propose(", block)
        self.assertIn("propose_dspark(", block)
        self.assertIn("arrayWithObject:teacher[pos]", block)
        self.assertIn("[inputs addObjectsFromArray:[teacher subarrayWithRange:", block)
        self.assertNotIn("[inputs addObjectsFromArray:proposals]", block)
        self.assertNotIn("if (feature_prefetch)", block)


if __name__ == "__main__":
    unittest.main()
