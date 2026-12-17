"""CPU encoder mock; set QWEN4_UPSTREAM for offline pinned shader compilation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tools.exporters.export_qwen4_project import project_source

BUILD = ROOT / "build"


class NativeQwen4ProjectTests(unittest.TestCase):
    def test_mock_encode(self):
        BUILD.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            exe = Path(tmp) / "project"
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            ROOT / "native_qwen4_project.m", ROOT / "tests/qwen4/experts/test_native_qwen4_project.m",
                            "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_reject_unsupported_formats(self):
        for ids in ([], [4, 4], [True], [7], [11], [18]):
            with self.assertRaises(ValueError):
                project_source(None, 512, ids)

    @unittest.skipUnless(os.getenv("QWEN4_UPSTREAM"), "set QWEN4_UPSTREAM for pinned export")
    def test_offline_export(self):
        BUILD.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            path = Path(tmp) / "project.metal"
            for columns, ids in ((2048, range(7)), (512, [4, 5, 6, 12, 13, 14, 15, 16, 17])):
                source = project_source(os.environ["QWEN4_UPSTREAM"], columns, ids)
                self.assertTrue(source.startswith(
                    f"// qwen4_project_v1 {columns} {sum(1 << i for i in ids)}\n"))
                self.assertEqual(source.count("[[buffer("), 16)
                path.write_text(source)
                subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                                "-c", path, "-o", path.with_suffix(".air")], check=True)
