"""Check that the experimental draft screen is isolated and reproducible."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import build_mtp_adaptive as builder


class CascadeTests(unittest.TestCase):
    def test_requires_pressure(self):
        builder.validate_cascade(False, False)
        builder.validate_cascade(True, True)
        for enabled, pressure in [(1, True), (None, False), (True, False), (True, 1)]:
            with self.assertRaises(ValueError):
                builder.validate_cascade(enabled, pressure)

    def test_inventory(self):
        parent = {"build": "parent"}
        recipe = builder.cascade_inputs(parent)
        self.assertEqual(parent, {"build": "parent"})
        self.assertEqual(len(recipe), 4)
        for name in ("dispatch.inc", "screen.metal.in", "head.patch"):
            self.assertEqual(recipe["mtp_adaptive/cascade/" + name],
                             builder.digest(builder.ADAPTIVE / "cascade" / name))

    def test_insertion(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(builder.mtp, "apply"):
            src = Path(tmp)
            head = src / "native_qwen4_head.m"
            for count in (0, 2):
                head.write_text("@Q4_CASCADE_SHADER" * count)
                with self.assertRaises(ValueError):
                    builder.install_cascade(src)
            head.write_text("@Q4_CASCADE_SHADER")
            builder.install_cascade(src)
            self.assertIn("kernel void q4_screen_decide", head.read_text())
            self.assertNotIn("@Q4_CASCADE_SHADER", head.read_text())
            self.assertIn("dispatchThreadgroupsWithIndirectBuffer",
                          (src / "draft_cascade.inc").read_text())
