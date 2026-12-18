"""Offline checks for adaptive verification, independent of GPU or weights."""

import ctypes as C
import os
import subprocess
import sys
from pathlib import Path
import unittest
from test_mtp_packed import Record

import build_mtp_adaptive as build
from run_mtp_adaptive import verify


def trace():
    lines = [
        "q4warm_schedule 2520 320",
        "q4pairdot 65536",
        "q4retry_enabled 1",
        "q4screen 98304 113639424 0 0.1",
        "q4served 32 95 95",
        "q4banks slots=32 slab=1444937728",
        "qwen4_layer_cache slots=1280 stride=1318912 hits=40636 misses=4 bytes=400",
    ]
    lines += [f"q4warm {i} hash" for i in range(64)]
    lines += ["q4i8 matrix"] * 9 + ["q4steer8 matrix"] * 4
    for i in range(32):
        a = 64 + i * 4
        n = min(4, 191 - a)
        lines += [
            f"q4stop {a} {n} {n} 3 7 7 7",
            f"q4extra {a} " + ("3 7" if n == 4 else "-1 0"),
            f"q4verify_tile {a} 51 {51 * n}",
        ]
        for layer in range(40):
            misses = 4 if a == 64 and not layer else 0
            lines.append(f"q4parts {a} {layer} {n} {misses} {100 * misses}")
            if layer >= 3:
                lines.append(f"q4event {a} {layer} {i * 37 + layer - 2} 1 0 0")
    lines.append("q4hits 64 0 4 4 6 1 2")
    return lines


class AdaptiveTests(unittest.TestCase):
    def test_schedule(self):
        rows = trace()
        self.assertEqual(verify(rows, [7] * 128, False), (32, 95, 95))
        with self.assertRaises(ValueError):
            verify(rows, [7] * 128, True)
        rows.extend(
            f"q4isolated {layer} {i} 1 2" for layer in range(39) if layer != 1 for i in range(0, 56, 8)
        )
        self.assertEqual(verify(rows, [7] * 128, True), (32, 95, 95))

    def test_reject_corrupt_trace(self):
        lines = trace()
        for key in (
            "q4parts",
            "q4verify_tile",
            "q4event",
            "q4stop",
            "q4extra",
            "q4banks",
            "q4screen",
            "q4served",
            "q4pairdot",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = lines.copy()
                bad.pop(next(i for i, line in enumerate(bad) if line.startswith(key + " ")))
                verify(bad, [7] * 128, False)
        for tail in ("64 0 4 4 7 1 2", "64 0 5 5 5 1 2", "64 1 4 4 1 1 2", "64 0 4 4 1 2 1"):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                verify(lines[:-1] + ["q4hits " + tail], [7] * 128, False)
        with self.assertRaises(ValueError):
            verify(lines + [lines[-1]], [7] * 128, False)
        with self.assertRaises(ValueError):
            verify(lines, [7, 8] + [7] * 126, False)

    def test_resident_schedule(self):
        rows = [line for line in trace() if not line.startswith("q4hits ")
                and not (line.startswith("q4parts ") and line.split()[2] == "0")]
        rows = [line.replace("hits=40636 misses=4 bytes=400", "hits=39624 misses=0 bytes=0")
                for line in rows]
        rows.append("q4resident_init 236978176 211402752 80000000")
        rows += [f"q4resident {pos} {min(4, 191-pos)} 16 2000000 0.001"
                 for pos in range(64, 191, 4)]
        self.assertEqual(verify(rows, [7]*128, False, True), (32, 95, 95))
        with self.assertRaises(ValueError):
            verify(rows, [7]*128, False)
        for bad in (rows[:-1], rows + [rows[-1]], rows[:-1] + ["q4resident 188 3 25 1 1"],
                    rows[:-1] + ["q4resident 188 3 8 1 nan"],
                    [line for line in rows if not line.startswith("q4resident_init ")]):
            with self.assertRaises(ValueError):
                verify(bad, [7]*128, False, True)

    def test_shader_inventory(self):
        recipe = build.inputs()
        patch = (build.ADAPTIVE / "target.patch").read_text()
        for name in ("routes.metal", "encode.inc", "target.patch"):
            self.assertIn("mtp_adaptive/resident/" + name, recipe)
        for shader in build.SHADERS:
            self.assertIn("mtp_adaptive/" + shader + ".metal.in", recipe)
            self.assertEqual(patch.count("@" + shader.upper() + "_SOURCE"), 1)


@unittest.skipUnless(os.getenv("Q4_ADAPTIVE_BUILD"), "Requires an adaptive export")
class BankTests(unittest.TestCase):
    def test_32_slots_and_guard(self):
        # The packed and adaptive libraries define the same Objective-C
        # classes. Isolate the second library when running both suites.
        if __name__ != "__main__" and os.getenv("Q4_PACKED_BUILD"):
            subprocess.run(
                [sys.executable, "-B", __file__, "BankTests.test_32_slots_and_guard"], check=True
            )
            return
        _, bundle = build.check(Path(os.environ["Q4_ADAPTIVE_BUILD"]))
        lib = C.CDLL(str(bundle / build.packed.LIB))
        plan = lib.q4_verify_plan
        plan.argtypes = [C.POINTER(Record), C.c_size_t, C.c_size_t, C.POINTER(C.c_size_t)]
        plan.restype = C.c_int
        records = (Record * 10240)()
        banks = (C.c_size_t * 41)()
        for i, record in enumerate(records):
            record.file = i % 80
            record.bytes = 4096 + int(i == 40)
        self.assertEqual(plan(records, len(records), 80, banks), 1)
        self.assertEqual(list(banks), [0] + [i * 4096 * 32 for i in range(2, 42)])
        original = list(banks)
        records[0].file = 80
        self.assertEqual(plan(records, len(records), 80, banks), 0)
        self.assertEqual(list(banks), original)


if __name__ == "__main__":
    unittest.main()
