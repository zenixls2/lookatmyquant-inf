"""Set QWEN4_UPSTREAM to compile the pinned shaders offline; no GPU dispatch."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests import ROOT
from tools.exporters.export_qwen4_shared import attn_source, shared_source


MODEL = Path(os.environ.get("QWEN4_SPLIT_MODEL", ROOT / "models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"))
UPSTREAM = os.getenv("QWEN4_UPSTREAM")


class SharedExportTests(unittest.TestCase):
    def test_invalid_specializations(self):
        for args in ((1024, [11]), (512.0, [11]), (2048, []), (2048, [11, 11]),
                     (2048, [True]), (512, [10.0]), (2048, [7]), (2048, [12]),
                     (512, [10, 11]), (512, [11], 2), (2048, [11], 0),
                     (2048, [11], True), (2048, [5, 10], 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                shared_source(None, *args)
        for args in ((4096, 512, 11), (2048, 2048, 10), (512, 2048, 6),
                     (2048, 8192, 9), (2048, 512, True), (2048, 4096.0, 5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                attn_source(None, *args)

    @unittest.skipUnless(UPSTREAM, "set QWEN4_UPSTREAM for pinned export")
    def test_attention_offline_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attention.metal"
            for n, m, sg in ((2048, 512, 4), (2048, 4096, 8), (2048, 8192, 8), (4096, 2048, 4)):
                for fid in (5, 6, 10, 11):
                    with self.subTest(n=n, m=m, fid=fid):
                        source = attn_source(UPSTREAM, n, m, fid)
                        self.assertTrue(source.startswith(f"// qwen4_attn_v1 {n} {m} {1 << fid}\n"))
                        self.assertIn("#define N_MATS 1\n", source)
                        self.assertIn(f"#define SG {sg}u\n#define RPS 2u\n#define TBLK 1u", source)
                        path.write_text(source)
                        subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                                        "-c", path, "-o", path.with_suffix(".air")], check=True)

    @unittest.skipUnless((MODEL / "layer_00_meta.json").is_file(), "requires split metadata")
    def test_layer_zero_formats(self):
        linears = json.loads((MODEL / "layer_00_meta.json").read_text())["linears"]
        for proj in ("gate", "up", "down"):
            item = linears[f"mlp.shared_expert.{proj}_proj"]
            self.assertEqual(item["fmt"], "lm8")
            self.assertEqual(item["shape"], [2048, 512] if proj == "down" else [512, 2048])

    @unittest.skipUnless(UPSTREAM, "set QWEN4_UPSTREAM for pinned export")
    def test_offline_compile(self):
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            path = Path(tmp) / "shared.metal"
            for columns, ids, count in ((2048, [11], 2), (512, [11], 1),
                                        (2048, [10, 5], 2), (512, [6], 1),
                                        (2048, [6], 1)):
                with self.subTest(columns=columns, ids=ids):
                    source = shared_source(UPSTREAM, columns, ids,
                                           1 if columns == 2048 and count == 1 else None)
                    mask = sum(1 << i for i in ids)
                    self.assertTrue(source.startswith(f"// qwen4_shared_v1 {columns} {mask} {count}\n"))
                    self.assertIn(f"#define N_MATS {count}\n", source)
                    self.assertIn("#define SG 4u\n#define RPS 2u\n#define TBLK 1u", source)
                    self.assertEqual(source.count("[[buffer("), 14)
                    self.assertIn("device const uint *dims [[buffer(4)]]", source)
                    self.assertIn("device float *y [[buffer(13)]]", source)
                    for fid in ids:
                        self.assertIn(f"case {fid}u: dstage_f{fid}(", source)
                    if 5 in ids:
                        self.assertIn("threadgroup half tv_rtr3[4096]", source)
                    path.write_text(source)
                    subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math",
                                    "-c", path, "-o", path.with_suffix(".air")], check=True)
