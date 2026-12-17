import copy
import unittest

from tools.checks.check_ssd_feature_memory_fit import check


class MemoryFitTest(unittest.TestCase):
    def fixture(self):
        report = dict.fromkeys((
            "kv_ssd_slots", "kv_ssd_read_bytes", "kv_ssd_write_bytes",
            "kv_ssd_ring_allocated_bytes", "kv_ssd_staging_allocated_bytes",
            "kv_ssd_cpu_staging_allocated_bytes", "kv_ssd_index_allocated_bytes",
            "ssd_feature_active", "ssd_feature_observe"), 0)
        report.update(output_ids=[1, 2], windows=[], prefill_picks=[1],
                      ssd_feature_prefetch=False,
                      ssd_feature_profile=dict.fromkeys((
                          "enabled", "allocated_bytes", "capture_bytes",
                          "hot_cache_bytes", "submitted", "extra_read_bytes"), 0))
        candidate = copy.deepcopy(report)
        candidate["ssd_feature_prefetch"] = True
        return report, candidate

    def test_noop(self):
        self.assertTrue(check(*self.fixture())["memory_fit_noop"])

    def test_reject_allocation_read_or_missing_counter(self):
        for key in ("allocated_bytes", "capture_bytes", "extra_read_bytes"):
            a, b = self.fixture()
            b["ssd_feature_profile"][key] = 1
            with self.assertRaises(ValueError):
                check(a, b)
        a, b = self.fixture()
        del b["kv_ssd_read_bytes"]
        with self.assertRaises(ValueError):
            check(a, b)

    def test_reject_output_or_configuration_difference(self):
        for key, value in (("output_ids", [2, 3]), ("context", 999)):
            a, b = self.fixture()
            b[key] = value
            with self.assertRaises(ValueError):
                check(a, b)


if __name__ == "__main__":
    unittest.main()
