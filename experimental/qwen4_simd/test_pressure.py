"""CPU tests for the pressure build and independent ranked bank replay."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from build_mtp_adaptive import parse_args, pressure_inputs, validate_pressure
import run_mtp_adaptive
from run_pressure import audit, visit, check_history, check_checkpoints


def fixture():
    lines = []

    def route(layer, offset):
        return "".join(f"{layer * 256 + i:04x}" for i in range(offset, offset + 8))

    for layer in range(40):
        for p in range(0, 63, 8):
            w = min(8, 63 - p)
            n = 8 if p == 0 else 0
            lines.append(f"q4visit {p} {layer} {w} {n} " + route(layer, 0) * w)
            lines.append(f"q4prefill {layer} {p} {w} {n} {n} 0 0 0")
    lines.append("q4stop 64 2 2 1 1 2 0")
    for layer in range(40):
        sample = 4 <= layer <= 7
        miss = 8 if layer < 4 else int(sample)
        lines.append(f"q4visit 64 {layer} 2 {miss} " + route(layer, int(sample)) * 2)
        lines.append(f"q4parts 64 {layer} 2 {miss} 0 0 0 250001 0 0 0 0 0")
        if sample:
            moved, mask = (7, 0x7F7F) if layer == 7 else (0, 0)
            lines.append(f"q4grant 64 {layer} 1 {moved} {mask}")
    return lines + ["q4expand 64 7 1 1 7 0.1 0.2", "q4resdown 2 7 8 14"]


class Pressure(unittest.TestCase):
    def test_default_profile(self):
        args = ["--base", "tiles", "--out", "fresh"]
        default = parse_args(args)
        self.assertEqual(default, parse_args(args + ["--pressure-overlap"]))
        self.assertTrue(default.packed_draft and default.async_history and
                        default.output_grid and default.ranked_experts)
        self.assertFalse(default.mtp_fused_mid or default.audit_logits)
        for variant in ("--no-pressure-overlap", "--eight", "--warm-chain"):
            self.assertFalse(parse_args(args + [variant]).pressure_overlap)

    def test_default_launcher(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = Path(root) / "build.json"
            manifest.write_text('{"pressure_overlap":true}')
            args = ["--gpu", "--build", root, "--weights", root, "--prompt", root, "--out", root]
            with patch("run_pressure.run") as launch:
                run_mtp_adaptive.main(args)
                self.assertTrue(launch.call_args.kwargs["down"])
                run_mtp_adaptive.main(args + ["--no-prefill-down"])
                self.assertFalse(launch.call_args.kwargs["down"])
            manifest.write_text('{}')
            with patch.object(run_mtp_adaptive, "run") as legacy:
                run_mtp_adaptive.main(args)
                self.assertEqual(legacy.call_args.args[7], "standard")

    def test_recipe(self):
        validate_pressure(True, True, True, True, True, False)
        for i in range(1, 6):
            args = [True] * 5 + [False]
            args[i] = not args[i]
            with self.assertRaises(ValueError):
                validate_pressure(*args)
        self.assertEqual(len(pressure_inputs({})), 6)
        self.assertEqual(set(pressure_inputs({}, True)) - set(pressure_inputs({})),
                         {"mtp_fused_mid.patch"})

    def test_log_recipe(self):
        args = ["--base", "tiles", "--out", "fresh"]
        self.assertFalse(parse_args(args).gdn_log)
        log = parse_args(args + ["--gdn-log"])
        self.assertTrue(log.gdn_log and log.pressure_overlap and log.temporal_gdn)
        self.assertFalse(log.audit_logits or log.mtp_fused_mid)
        self.assertEqual(set(pressure_inputs({}, gdn_log=True)) - set(pressure_inputs({})),
                         {"mtp_adaptive/temporal/log." + ext for ext in ("inc", "metal", "patch")})

    def test_checkpoint_placement(self):
        stops = ["q4stop 64 2 1", "q4stop 65 2 2", "q4stop 67 3 2", "q4stop 69 1 1"]
        logs = [s.replace("q4stop", "ntlog") for s in stops[:3]]
        first = ["ntfirst 64 2 1", "ntfirst 65 2 2"]
        check_checkpoints(stops, False, False)
        check_checkpoints(stops + logs, True, False)
        check_checkpoints(stops + logs + first, True, True)
        for markers in (first[:1], first[::-1], first + ["ntfirst 67 3 2"]):
            with self.assertRaises(ValueError):
                check_checkpoints(stops + logs + markers, True, True)
        with self.assertRaises(ValueError):
            check_checkpoints(stops + logs + first, True, False)
        with self.assertRaises(ValueError):
            check_checkpoints(stops, False, True)

    def test_history(self):
        lines = fixture()
        self.assertEqual(audit(lines), dict(verify_packets=7, down_packets=7))
        for old, new in [
            ("250001", "250000"),
            ("0.1 0.2", "0.2 0.1"),
            ("7 32639", "7 32638"),
            ("2 7 8 14", "2 7 8 13"),
            ("q4visit 0 0", "q4visit 8 0"),
        ]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                audit([row.replace(old, new) for row in lines])
        for changed in [lines[:-1], lines + lines[-1:], lines[1:]]:
            with self.assertRaises(ValueError):
                audit(changed)

    def test_kv_digests(self):
        rows = [
            f"{'prompt_kv' if i < 63 else 'repair_kv'} {i} " + "ab" * 64
            for i in range(190)
        ]
        check_history(rows)
        for changed in (
            rows[1:],
            rows[:-1],
            rows + rows[-1:],
            rows[::-1],
            rows[:-1] + [rows[-1][:-1]],
        ):
            with self.assertRaises(ValueError):
                check_history(changed)

    def test_pinned_and_repeated(self):
        bank = {k: (k, k) for k in range(64)}
        result = visit(bank, [0, 1, 2, 3, 4, 5, 6, 64] * 8, 64, False)
        self.assertEqual(result, (1, 0x7F7F7F7F7F7F7F7F, 14, 16))
        self.assertNotIn(7, bank)
        self.assertIn(0, bank)
        self.assertEqual(len(bank), 64)


if __name__ == "__main__":
    unittest.main()
