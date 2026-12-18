from pathlib import Path
import json
import os
import unittest
from experimental.qwen4_aot.plan import plan, layer_plan
from build_qwen4_native import MODEL


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Path(os.getenv("QWEN4_SPLIT_MODEL", MODEL))
        if not cls.model.exists():
            raise unittest.SkipTest("Qwen4 split weights unavailable")

    def test_reachable(self):
        doc = plan(self.model)
        for side, data in doc["projections"].items():
            self.assertIn(data["union"], data["masks"])
            for layer in doc["layers"]:
                mask = layer[side]["mask"]
                for m in range(1, 128):
                    if m & mask == m:
                        self.assertIn(m, data["masks"])

    def test_invalid(self):
        meta = json.loads((self.model / "layer_00_meta.json").read_text())
        meta["experts"]["hidden_size"] = 4096
        with self.assertRaises(ValueError):
            layer_plan(meta, 0)
        meta["experts"]["hidden_size"] = 2048
        one = next(iter(meta["experts"]["cold_index"].values()))
        one["gu_fmt"] = "rtr4"
        with self.assertRaises(ValueError):
            layer_plan(meta, 0)
