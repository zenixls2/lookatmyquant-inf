"""Synthetic fixture validation and offline linking. Never opens a device."""
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tests import ROOT
import parity_native_qwen4_project as parity


def manifest(side, fid=4):
    m, n = parity.SHAPES[side]
    size = m*n*parity.RATES[fid]//32 + 2*m
    return dict(upstream_revision=parity.REVISION, m=m, n=n, groups=160,
                fids=[fid]*8, records=[
                    dict(key=str(i), bytes=size, offset=i*size, codes=0, scales=size-2*m)
                    for i in range(8)])


class ProjectParityTests(unittest.TestCase):
    def test_offline_link(self):
        build = parity.ROOT / "build"
        build.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            parity.build(Path(tmp))
            exe = Path(tmp) / "mock_fence"
            subprocess.run(["clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                            "-framework", "Foundation", "-framework", "Metal",
                            "native_qwen4_project.m", "native_qwen4_route_project.m",
                            "tests/qwen4/parity/test_parity_native_qwen4_project.m", "-o", exe],
                           cwd=parity.ROOT, check=True)
            subprocess.run([exe], check=True)

    def test_bridge_constraints(self):
        parity.validate_bridge(manifest("dn", 6), "dn")
        with self.assertRaises(ValueError):
            parity.validate_bridge(manifest("gu", 6), "gu")
        meta = manifest("gu")
        meta["records"][7]["scales"] += 2
        with self.assertRaises(ValueError):
            parity.validate_bridge(meta, "gu")

    def test_malformed_metadata(self):
        for key, bad in (("upstream_revision", "other"), ("groups", 0), ("m", 2048),
                         ("n", 2048.0), ("fids", [7]*8), ("records", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                parity.validate(dict(manifest("gu"), **{key: bad}), "gu", 1 << 30)
        for key, bad in (("offset", 0), ("bytes", 24), ("codes", 1), ("scales", 0),
                         ("offset", -1), ("offset", 1 << 30), ("key", "0")):
            meta = manifest("gu")
            meta["records"][1][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                parity.validate(meta, "gu", 1 << 30)
        self.assertEqual(parity.validate(manifest("dn", 13), "dn", 1 << 30),
                         [4, 5, 6, 12, 13, 14, 15, 16])

    def test_all_prefixes_and_poison(self):
        for rows, _ in parity.SHAPES.values():
            expected = bytes(8*rows*4)
            batches = bytearray().join(bytes(r*rows*4) + b"\xff"*((8-r)*rows*4)
                                       for r in range(1, 9))
            self.assertEqual(parity.compare(expected, batches), [r*rows for r in range(1, 9)])
            stats = parity.compare_paths(expected, batches*2)
            for name in ("direct", "route_project"):
                self.assertEqual(stats[name]["fp32_values"], rows*36)
                bad = batches*2
                bad[0 if name == "direct" else len(batches)] ^= 1
                with self.assertRaisesRegex(ValueError, name):
                    parity.compare_paths(expected, bad)
            for r in range(1, 9):
                index = (r-1)*len(expected) + r*rows*4 - 1
                batches[index] = 128  # +0 -> -0: numerically equal, different bits
                with self.assertRaisesRegex(ValueError, "bit mismatch"):
                    parity.compare(expected, batches)
                batches[index] = 0
            batches[4*rows] = 0
            with self.assertRaisesRegex(ValueError, "Inactive"):
                parity.compare(expected, batches)

    def test_requires_opt_in_guard_and_fresh_directory(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            parity.worker(None, None, None, None)
        with patch("sys.argv", ["runner", ".", ".", ".", "."]), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parity.main()
        with patch("sys.argv", ["runner", "--gpu", ".", ".", ".", "."]):
            with self.assertRaises(FileExistsError):
                parity.main()

    @unittest.skipUnless(os.getenv("QWEN4_UPSTREAM"), "set QWEN4_UPSTREAM for pinned export")
    def test_synthetic_archives(self):
        upstream = os.environ["QWEN4_UPSTREAM"]
        for side, (m, n) in parity.SHAPES.items():
            with self.subTest(side=side), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                meta = manifest(side)
                archive = root / "synthetic"
                meta["archive"] = str(archive)
                archive.write_bytes(bytes(8*meta["records"][0]["bytes"]))
                (root / "fixture.json").write_text(json.dumps(meta))
                source = parity.project_source(upstream, n, [4])
                (root / "project.metal").write_text(source.split("\n", 1)[1])
                for name, size in zip(["x", *parity.INPUTS[6:13], "expected"],
                                      [16*n, 1024, 1024, 1024, 1024, 65536, 1024, 1024, 32*m]):
                    (root / f"{name}.bin").write_bytes(bytes(size))
                shader, data, expected = parity.fixture(upstream, root, side)
                self.assertEqual(shader, source.encode())
                self.assertEqual(len(expected), 32*m)
                self.assertEqual(len(data), 14)
                for c, s in zip(struct.unpack("<8I", data[4]), struct.unpack("<8I", data[5])):
                    self.assertEqual(c*4 % 4096, 0)
                    self.assertEqual(s*2 - c*4, m*n//4)
                    self.assertLessEqual(s*2 + 2*m, len(data[1]))
                (root / "project.metal").write_text("untrusted")
                with self.assertRaises(ValueError):
                    parity.fixture(upstream, root, side)
