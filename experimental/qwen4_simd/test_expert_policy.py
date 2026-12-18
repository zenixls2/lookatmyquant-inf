"""Offline policy, trace and speculative suffix checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import expert_policy as policy
from test_mtp_adaptive import trace
from run_mtp_adaptive import verify


class PolicyTests(unittest.TestCase):
    def test_auto(self):
        for budget, free, result in [(0, 10, "standard"), (1400, 4, "standard"),
                                     (1400, 6, "wide"), (1300, 8, "standard")]:
            mode, flags = policy.choose("auto", None, None, 0, budget, free << 30)
            self.assertEqual(mode, result)
            self.assertEqual("LAMQ_EXPERT_WIDE" in flags, result == "wide")

    def test_memory_preflight(self):
        bounds = [1318912] * 40
        policy.preflight(8, "demand", bounds, 10 << 30)
        with self.assertRaises(ValueError):
            policy.preflight(40, "standard", bounds, 10 << 30)

    def test_combinations(self):
        with TemporaryDirectory() as tmp:
            plan = Path(tmp) / "weights.pins"
            plan.touch()
            for mode, path, capture, n in [
                ("auto", plan, None, 0), ("wide", plan, None, 0),
                ("fixed", None, None, 0), ("standard", None, plan, 0),
                ("demand", plan, plan, 2), ("standard", None, None, 41),
            ]:
                with self.assertRaises(ValueError):
                    policy.choose(mode, path, capture, n, 0, 0)
            for mode in ("fixed", "lru", "demand"):
                _, flags = policy.choose(mode, plan, None, 4, 0, 0)
                self.assertEqual(flags["Q4_RESIDENT_LAYERS"], "4")
                self.assertEqual(flags["LAMQ_EXPERT_PLAN"], str(plan.resolve()))
                self.assertEqual("LAMQ_EXPERT_ON_DEMAND" in flags, mode == "demand")
                self.assertEqual("LAMQ_EXPERT_LRU_ONLY" in flags, mode == "lru")

    def test_profile_accounting(self):
        rows = [r.replace("slots=1280", "slots=1281").replace("1444937728", "1444941824")
                for r in trace()] + ["q4profile 1 1 1444941824 0 0", "q4promoted 1"]
        self.assertEqual(verify(rows, [7]*128, False, policy="demand"), (32, 95, 95))
        for bad in (rows[:-1], rows[:-1] + ["q4promoted 2"], rows + [rows[-2]]):
            with self.assertRaises(ValueError):
                verify(bad, [7]*128, False, policy="demand")

    def test_eight_suffix(self):
        rows = [s for s in trace() if not s.startswith(("q4stop ", "q4extra ", "q4warm_schedule "))]
        rows += ["q4warm_schedule 189 24", "q4stop 64 8 8 4 7 7 7", "q4extra 64 -1 7"]
        rows += [f"q4isolated 0 {i} 1 2" for i in range(0, 56, 8)]
        with self.assertRaisesRegex(ValueError, "Missing speculative suffix"):
            verify(rows, [7]*128, True, policy="wide", eight=True)
        rows.append("q4draft8 64 7 7 9 7")
        with self.assertRaisesRegex(ValueError, "Acceptance disagrees"):
            verify(rows, [7]*128, True, policy="wide", eight=True)


if __name__ == "__main__":
    unittest.main()
