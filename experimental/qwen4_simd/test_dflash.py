"""CPU-only regression checks for the concurrent live worker's audit."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from audit_dflash import audit, intersection


class ConcurrencyTest(unittest.TestCase):
    def test_union(self):
        self.assertEqual(intersection(2, 9, [(5, 10), (6, 7), (1, 4)]), 6)

    def test_serial_or_bad_timing(self):
        for ranges in ([], [(1, 2), (3, 4)], [(4, 2)], [(2, float("nan"))]):
            with self.assertRaises(ValueError):
                intersection(2, 3, ranges)

    def test_one_serial_round_fails_whole_run(self):
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/"worker"
            out.mkdir()
            (out/"result.json").write_text(json.dumps({"output_ids":[0]*128}))
            ref=out.parent/"select1"
            ref.mkdir()
            np.zeros((127,7), np.uint32).tofile(ref/"predictions")
            lines=[]
            for p in range(64,190,2):
                lines.extend([f"q4stop {p} 2 2", f"dfjoin {p} 5 0",
                              f"dfgpu {p} {p} {p+1} 0 0 0 0 0 0 0"])
                start=p+1 if p==66 else p
                lines.extend(f"q4chain {p} {i} 1 0 {start} {start+.5} {start+.5} {start+1}"
                             for i in range(40))
            lines.append("q4stop 190 1 1")
            (out/"worker.log").write_text("\n".join(lines))
            report = out / "overlap.json"
            report.write_text('{"overlapping": 63}')
            with self.assertRaisesRegex(ValueError, "Position 66"):
                audit(out,shadow=True,write=False)
            self.assertTrue(report.exists())
            with self.assertRaisesRegex(ValueError, "Position 66"):
                audit(out,shadow=True)
            self.assertFalse((out/"overlap.json").exists())


if __name__=="__main__":
    unittest.main()
