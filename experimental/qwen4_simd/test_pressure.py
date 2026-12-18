"""CPU tests for the pressure build and independent ranked bank replay."""

import unittest

from build_mtp_adaptive import pressure_inputs, validate_pressure
from run_pressure import audit, visit, check_history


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
    def test_recipe(self):
        validate_pressure(True, True, True, True, True, False)
        for i in range(1, 6):
            args = [True] * 5 + [False]
            args[i] = not args[i]
            with self.assertRaises(ValueError):
                validate_pressure(*args)
        self.assertEqual(len(pressure_inputs({})), 6)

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
