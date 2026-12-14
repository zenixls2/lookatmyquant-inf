import unittest
import numpy as np

from qwen4_moe_oracle import Case
from qwen4_routed_compare import compare


class RoutedComparison(unittest.TestCase):
    def replay(self, fault=None):
        def row(i):
            x = np.full((1, 2048), i, np.uint16)
            return Case(x, np.arange(i, i+8, dtype=np.uint32)[None, :],
                        np.full((1, 8), .125, np.float32), x.copy(),
                        np.zeros((1, 8, 2048), np.float32), x.copy())
        rows = [row(0), row(1)]
        sizes = {i: 10+i for i in range(5, 227)}
        hot = dict(layers=1, experts=34, slab_bytes=128, sign_bytes=2048,
                   payload_bytes=2176, payload_preads=2)
        cold = dict(slots=8, slab_bytes=256, slot_bytes=32, hits=0, misses=0, read_bytes=0)
        self.stats = lambda: (hot, cold)
        seen = set()

        def run(x, shared):
            ref = rows[int(x[0, 0])]
            for e in ref.ids[0]:
                if e in sizes:
                    if e in seen and fault != "reload":
                        cold["hits"] += 1
                    else:
                        cold["misses"] += 1
                        cold["read_bytes"] += sizes[e]
                        seen.add(e)
            if fault == "hot":
                hot["payload_preads"] += 1
            result = [getattr(ref, key).copy() for key in ("ids", "weights", "routes", "final")]
            if fault == "order":
                result[0][0, :2] = result[0][0, 1::-1]
            if fault == "zero":
                result[2][0, 1, 0] = -0.
            return result
        run.stats = self.stats
        return compare(rows, run, sizes)

    def test_replay(self):
        report = self.replay()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["cold_end"]["misses"], 4)
        self.assertEqual(report["cold_end"]["hits"], 10)
        for fault in ("reload", "hot", "order", "zero"):
            with self.subTest(fault=fault):
                self.assertFalse(self.replay(fault)["ok"])
