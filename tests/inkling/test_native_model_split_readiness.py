import copy
import unittest

from tools.checks.check_native_model_split_readiness import check


class SplitReportTest(unittest.TestCase):
    def reports(self):
        keys = ("prompt_ids", "context", "width", "prefill_width", "mode",
                "shared_loop_kv", "loop_passes", "kernel_environment",
                "windows", "prefill_picks", "kv_ssd_sink_tokens",
                "kv_ssd_recent_pages", "kv_ssd_resident_recent", "kv_ssd_read_bytes",
                "kv_ssd_write_bytes", "kv_global_allocated_bytes", "kv_sliding_allocated_bytes")
        control = dict.fromkeys(keys, 0)
        control.update(output_ids=[1, 2], kv_ssd_slots=4, split_contract_visits=0,
                       split_contract_commands=0, ssd_split_contract_test=False)
        candidate = copy.deepcopy(control)
        candidate.update(benchmark_kind="split-readiness-contract",
                         production_throughput_valid=False, split_contract_visits=8,
                         split_contract_commands=2, ssd_split_contract_test=True)
        return control, candidate

    def test_contract(self):
        self.assertEqual(check(*self.reports())["completed_q_visits"], 8)

    def test_reject_mismatch_unexercised_and_performance_claim(self):
        for key, value in (("output_ids", [3]), ("production_throughput_valid", True),
                           ("kv_ssd_read_bytes", 4096), ("split_contract_visits", 0),
                           ("kernel_environment", {}), ("dspark_backend", "other")):
            a, b = self.reports()
            b[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(a, b)

    def test_memory_fit_requires_zero_resources_and_commands(self):
        a, b = self.reports()
        for report in (a, b):
            for key in ("kv_ssd_slots", "kv_ssd_ring_allocated_bytes",
                        "kv_ssd_staging_allocated_bytes", "kv_ssd_cpu_staging_allocated_bytes",
                        "kv_ssd_index_allocated_bytes", "split_contract_visits", "split_contract_commands"):
                report[key] = 0
            report["ssd_feature_profile"] = {"allocated_bytes": 0, "read_bytes": 0}
        self.assertTrue(check(a, b, True)["memory_fit_noop"])
        b["ssd_feature_profile"]["allocated_bytes"] = 1
        with self.assertRaises(ValueError):
            check(a, b, True)
