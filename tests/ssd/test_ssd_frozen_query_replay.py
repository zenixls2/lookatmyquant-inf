import copy
import unittest

from tools.checks.check_ssd_frozen_query_replay import check


class ReplayReportTest(unittest.TestCase):
    def fixture(self):
        p = dict(visits=2, failures=0, parity_failures=0)
        for arm in ("baseline", "preload", "demand"):
            p.update({f"{arm}_{key}": value for key, value in
                      (("read_bytes", 4096), ("cache_hits", 1),
                       ("cache_misses", 1), ("seconds", 0.01))})
        return dict(benchmark_kind="frozen-query-replay", production_throughput_valid=False,
                    ssd_feature_replay=True, kv_ssd_slots=4,
                    ssd_feature_profile=dict(predicted_rows=8, failures=0),
                    ssd_feature_replay_profile=p)

    def test_total_includes_preload(self):
        result = check(self.fixture())
        self.assertEqual(result["preload_plus_demand_read_bytes"], 8192)
        self.assertEqual(result["total_to_baseline_read_ratio"], 2)
        self.assertEqual(result["demand_hit_rate"], 0.5)
        self.assertFalse(result["actual_query_end_to_end"])

    def test_reject_incomplete_failed_or_unexercised(self):
        for key, value in (("visits", 0), ("failures", 1), ("parity_failures", 1),
                           ("baseline_read_bytes", 0), ("demand_cache_hits", -1),
                           ("preload_seconds", float("nan"))):
            r = self.fixture()
            r["ssd_feature_replay_profile"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(r)
        r = self.fixture()
        del r["ssd_feature_replay_profile"]["demand_cache_hits"]
        with self.assertRaises(ValueError):
            check(r)
        r = copy.deepcopy(self.fixture())
        r["ssd_feature_profile"]["predicted_rows"] = 0
        with self.assertRaises(ValueError):
            check(r)
