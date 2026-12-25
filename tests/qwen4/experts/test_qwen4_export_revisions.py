"""Offline checks for the two supported Qwen4 emitter revisions."""
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.exporters.export_qwen4_project import (
    CURRENT_REVISION, REVISION, pinned_revision, project_source,
)
from tools.exporters.export_qwen4_shared import shared_source


LEGACY = Path.home() / "qwen4-upstream-review"
CURRENT = Path.home() / "src/lookatmyquant"


class ExportRevisionTests(unittest.TestCase):
    def test_historical_oracle_pin(self):
        self.assertEqual(REVISION, "0abf32d8cfdf5a4c414297c353867d416ef0cd96")

    def test_unknown_head_rejected_before_loading_code(self):
        for export, args in ((project_source, (512, [4])), (shared_source, (512, [10]))):
            with self.subTest(export=export), patch("subprocess.check_output", return_value="a" * 40) as git:
                with self.assertRaisesRegex(ValueError, "Unsupported Qwen4 upstream HEAD"):
                    export("upstream", *args)
                git.assert_called_once()
                self.assertIn("--no-replace-objects", git.call_args.args[0])

    @unittest.skipUnless(CURRENT.is_dir(), "requires 0.8.14 checkout")
    def test_native_dense_dispatch_and_staged_tables(self):
        self.assertEqual(pinned_revision(CURRENT), CURRENT_REVISION)
        source = shared_source(CURRENT, 2048, [10, 11])
        for fid, vectors, words in ((10, 16, 3), (11, 64, 4)):
            self.assertIn(f"case {fid}u: for (uint i = tid; i < {vectors}u;", source)
            self.assertIn(f"case {fid}u: dstage_f{fid}(", source)
            self.assertIn(f"wpr + c * {words}u;", source)
        self.assertEqual(source.count("(levels + d[5])"), 2)
        rtr = shared_source(CURRENT, 512, [6])
        self.assertIn("((const device half4*)scalar_luts)[i]", rtr)
        self.assertIn("threadgroup half4 lv4[1024]", rtr)

    @unittest.skipUnless(CURRENT.is_dir() and LEGACY.is_dir(), "requires both checkouts")
    def test_native_routed_code_preserved_including_periodic_lut_order(self):
        self.assertEqual(pinned_revision(LEGACY), REVISION)
        for columns, ids in ((2048, range(7)), (512, [17, 12, 4, 5, 6, 13, 14, 15, 16])):
            with self.subTest(columns=columns):
                self.assertEqual(project_source(CURRENT, columns, ids),
                                 project_source(LEGACY, columns, ids))
