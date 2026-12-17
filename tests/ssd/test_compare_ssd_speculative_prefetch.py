import copy
import unittest

from compare_ssd_speculative_prefetch import compare


class ComparePrefetch(unittest.TestCase):
    def setUp(self):
        self.base = dict(output_ids=[1, 2], windows=[{"accepted": 1}],
                         decode_tokens_per_second=10, kv_ssd_read_bytes=4096,
                         kv_ssd_slots=8, context=1152)
        self.candidate = dict(self.base, ssd_speculative_prefetch=True,
                              decode_tokens_per_second=11)

    def test_exact(self):
        r = compare([self.base], [self.candidate])
        self.assertAlmostEqual(r["throughput_change_percent"], 10)
        self.assertEqual(r["tokens_compared"], 4)

    def test_reject_diagnostic_throughput(self):
        for key, value in (("ssd_feature_replay", True),
                           ("benchmark_kind", "frozen-query-replay"),
                           ("production_throughput_valid", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare([self.base], [dict(self.candidate, **{key: value})])

    def test_mismatch(self):
        for key, value in (("context", 4096), ("output_ids", [1, 3]),
                           ("windows", []), ("ssd_speculative_prefetch", False)):
            candidate = copy.deepcopy(self.candidate)
            candidate[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare([self.base], [candidate])

    def test_feature_comparison_requires_observation_control(self):
        control = dict(self.base, ssd_feature_observe=True,
                       ssd_feature_profile=dict(enabled=1, failures=0, diagnostic_read_bytes=0))
        candidate = dict(control, ssd_feature_prefetch=True, decode_tokens_per_second=11)
        result = compare([control], [candidate])
        self.assertEqual(result["prefetch_kind"], "feature")
        self.assertAlmostEqual(result["throughput_change_percent"], 10)
        with self.assertRaises(ValueError):
            compare([self.base], [candidate])
        candidate["ssd_speculative_prefetch"] = True
        with self.assertRaises(ValueError):
            compare([control], [candidate])


if __name__ == "__main__":
    unittest.main()
