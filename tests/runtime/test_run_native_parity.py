"""All parity subprocesses, device activity and watchdog samples are mocked."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_native_parity as runner


NAMES = ["gu_input", "project_layer0", "project_layer3_39", "cold_encode",
         "scatter_reduce", "lm5", "mixed_moe", "stock_router", "routed_moe",
         "mixed_moe_tail", "routed_moe_tail", "gdn"]


def reports(name):
    watchdog = dict(completed=True, limit_bytes=16 << 30, stop_bytes=10 << 30,
                    peak_sampled_footprint_bytes=1234, minimum_free_percent=40,
                    free_floor_percent=30, required_pressure=1)
    identity = dict(upstream_revision=runner.cold.REVISION, mlx=runner.cold.MLX)
    if name == "gu_input":
        cases = [dict(rows=r, slots=list(s), fp16_values=2048*len(s),
                      untouched_tail_values=2048*(9-len(s)), bit_differences=0)
                 for r, s in runner.gu.CASES]
        report = dict(**identity, cases=cases, fixture_sha256="a"*64)
    elif name.startswith("project"):
        report = dict(upstream_revision=runner.cold.REVISION)
        for side, width in (("gu", 1024), ("dn", 2048)):
            report[side] = dict(fixture_sha256=("b" if name.endswith("0") else "c")*64)
            for mode in ("direct", "route_project"):
                report[side][mode] = dict(fp32_by_route=list(range(width, 9*width, width)),
                                          fp32_values=width*36, bit_differences=0)
    elif name == "cold_encode":
        sizes = dict(gu_raw=8192, gu_rot=8192, mid=4096, dn_in=4096, dn_raw=16384,
                     dn_rot=16384, scatter=16384)
        cases = {n: {s: dict(checked=v, bit_mismatched_values=0) for s, v in sizes.items()}
                 for n in ("1", "8")}
        report = dict(**identity, passed=True, model_revision=runner.cold.MODEL, layer=0,
                      archive_sha256=runner.cold.ARCHIVE, metadata_sha256=runner.cold.META,
                      fixtures=runner.cold.FIXTURES, cases=cases)
    elif name == "scatter_reduce":
        cases = [dict(rows=r, fp32_values=16384*r, bf16_values=2048*r,
                      fp32_bit_differences=0, bf16_bit_differences=0) for r in range(1, 5)]
        report = dict(**identity, cases=cases, fixture_sha256="e"*64)
    elif name.startswith(("mixed_moe", "routed_moe")):
        hot = dict(layers=1, experts=34, sign_bytes=2048, slab_bytes=30000000,
                   payload_bytes=29000000, payload_preads=44)
        end = dict(slots=8, slot_bytes=1318912, slab_bytes=10551296,
                   hits=12, misses=8, read_bytes=6868480)
        runs = {}
        for case in ("all_hot", "all_cold", "mixed", "repeated", "repeated_warm"):
            n = 4 if case.startswith("repeated") else 1
            cold = case == "all_cold"
            runs[case] = dict(hot=hot.copy(), route_mismatches=[[0]*8 for _ in range(n)],
                              final_mismatches=[0]*n,
                              cold_delta=dict(hits=0 if case.startswith("all_") else 4,
                                              misses=8 if cold else 0, read_bytes=6868480 if cold else 0))
        report = dict(**identity, layer=0, metadata_sha256=runner.cold.META, ok=True,
                      errors=[], runs=runs, hot_setup=hot, cold_end=end)
        report["reduce_tail"] = name.endswith("_tail")
        if name.startswith("routed_moe"):
            report["runs"] = [dict(ids=list(range(i//2, i//2+8)), weights_mismatches=0,
                                   ids_mismatches=0, routes_mismatches=0, final_mismatches=0,
                                   cold_delta=dict(hits=h, misses=m, read_bytes=m*800000))
                              for i, (h, m) in enumerate(((0, 6), (6, 0), (5, 1), (6, 0)))]
            end.update(hits=17, misses=7, read_bytes=5600000)
    elif name == "gdn":
        report = dict(**identity, seed=42, zero_start=True, ok=True, steps=[
            dict(position=p, accepted=a, conv_in_mismatches=0, rec_in_mismatches=0,
                 normalized_mismatches=0, y_mismatches=0, core_mismatches=0,
                 conv_out_mismatches=0, rec_out_mismatches=0, core_bf16_mismatches=0)
            for p, a in [(0, True), (1, True), (2, False), (2, True), (3, True)]])
    elif name == "stock_router":
        cases = {}
        for key in ("stock", "equal", "tied_eighth", "rounded_tie", "stable_witness"):
            ids = [251, 183, 147, 111, 87, 55, 8, 3] if key in ("tied_eighth", "rounded_tie") else list(range(8))
            cases[key] = dict(logits_mismatches=0, probs_mismatches=0, weights_mismatches=0,
                              ids_mismatches=0, reference_ids=ids, actual_ids=ids.copy())
        report = dict(**identity, layer=0, ok=True, cases=cases)
    else:
        report = dict(layer_indices=list(range(17)), fp32_values=417792, bit_differences=0,
                      reference_revision=runner.cold.REVISION, mlx=runner.cold.MLX, full_model=False,
                      packed_inputs_sha256="d"*64, config={"NATIVE_QWEN4_LM5_T1": "1"})
    return watchdog, report


class RunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)/"new"
        self.args = ["--gpu", str(self.output)]
        self.calls = []
        self.edit = lambda name, guard, report: None
        mock = patch.object(subprocess, "run", side_effect=self.child)
        mock.start()
        self.addCleanup(mock.stop)
        stdout = redirect_stdout(io.StringIO())
        self.stream = stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)

    def child(self, cmd, check, stdout, stderr):
        self.assertTrue(check)
        self.assertEqual(stderr, subprocess.STDOUT)
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[2], "--gpu")
        directory = Path(cmd[-1])
        name = directory.name
        self.assertEqual("--reduce-tail" in cmd, name.endswith("_tail"))
        self.assertEqual(name, NAMES[len(self.calls)])
        self.calls.append(name)
        stdout.write(b"child diagnostics\n")
        directory.mkdir()
        watchdog, report = reports(name)
        self.edit(name, watchdog, report)
        (directory/"guard.json").write_text(json.dumps(watchdog))
        (directory/"parity.json").write_text(json.dumps(report))

    def test_default_plan_and_guard_lane(self):
        runner.main([])
        plan = json.loads(self.stream.getvalue())
        self.assertTrue(plan["dry_run"])
        self.assertEqual(list(plan["commands"]), NAMES)
        self.assertEqual(self.calls, [])
        for name, pair in zip(NAMES[1:3], [("gu", "dn"), ("layer3-gu", "layer39-dn")]):
            self.assertEqual(tuple(Path(p).name for p in plan["commands"][name][-3:-1]), pair)
        ps = f"999999 12 {sys.executable} {runner.__file__} --gpu NEW_OUTPUT\n"
        with patch.object(subprocess, "check_output", side_effect=["AC Power", ps]):
            runner.guard.check_lane()

    def test_gdn_retry_must_preserve_state(self):
        for index, key, value in [(2, 'accepted', True), (3, 'rec_in_mismatches', 1),
                                  (4, 'core_bf16_mismatches', 1)]:
            _, report = reports("gdn")
            report["steps"][index][key] = value
            with self.assertRaises(ValueError):
                runner.validate("gdn", report)

    def test_success_and_refuse_reuse(self):
        runner.main(self.args)
        summary = runner.load(self.output/"summary.json")
        self.assertTrue(summary["completed"])
        self.assertEqual(summary["validated"], NAMES)
        with self.assertRaises(FileExistsError):
            runner.main(self.args)
        self.assertEqual(self.calls, NAMES)

    def test_failure_preserves_log(self):
        def fail(name, watchdog, report):
            if name == "project_layer0":
                raise subprocess.CalledProcessError(7, name)
        self.edit = fail
        with self.assertRaises(subprocess.CalledProcessError):
            runner.main(self.args)
        self.assertEqual(self.calls, NAMES[:2])
        self.assertIn("diagnostics", (self.output/"project_layer0.log").read_text())
        summary = runner.load(self.output/"summary.json")
        self.assertFalse(summary["completed"])
        self.assertEqual(summary["validated"], ["gu_input"])

    def test_bad_reports_stop_immediately(self):
        for index, corrupt in [
            (0, lambda g, r: g.update(completed=False)),
            (0, lambda g, r: g.update(peak_sampled_footprint_bytes=0)),
            (0, lambda g, r: g.update(minimum_free_percent=29)),
            (9, lambda g, r: r.update(reduce_tail=False)),
            (0, lambda g, r: g.update(peak_sampled_footprint_bytes=10 << 30)),
            (0, lambda g, r: r["cases"][0].update(untouched_tail_values=0)),
            (1, lambda g, r: r["gu"]["direct"]["fp32_by_route"].pop()),
            (2, lambda g, r: r["dn"]["route_project"].update(bit_differences=1)),
            (2, lambda g, r: r["gu"].update(fixture_sha256="b"*64)),
            (3, lambda g, r: r["cases"]["8"]["mid"].update(checked=1)),
            (4, lambda g, r: r["cases"][-1].update(bf16_bit_differences=False)),
            (5, lambda g, r: r.update(fp32_values=0)),
            (6, lambda g, r: r["runs"]["mixed"]["hot"].update(payload_preads=45)),
            (6, lambda g, r: r["runs"]["repeated_warm"]["cold_delta"].update(misses=1)),
            (6, lambda g, r: r["runs"]["repeated"]["route_mismatches"][3].pop()),
            (6, lambda g, r: r["cold_end"].update(read_bytes=0)),
            (6, lambda g, r: r["cold_end"].update(slots=16, slab_bytes=16*1318912)),
            (7, lambda g, r: r["cases"]["stock"].update(weights_mismatches=1)),
            (8, lambda g, r: r["runs"][0].update(routes_mismatches=1)),
            (8, lambda g, r: r["runs"][1]["cold_delta"].update(misses=1, read_bytes=800000)),
            (8, lambda g, r: r["cold_end"].update(hits=0)),
            (8, lambda g, r: [row["ids"].reverse() for row in r["runs"][:2]]),
            (7, lambda g, r: r["cases"]["stock"].update(reference_ids=[0]*8, actual_ids=[0]*8)),
            (7, lambda g, r: r["cases"]["rounded_tie"]["actual_ids"].reverse()),
            (7, lambda g, r: r["cases"]["stable_witness"].update(
                reference_ids=[*range(7), 8], actual_ids=[*range(7), 8])),
        ]:
            with self.subTest(index=index):
                self.calls.clear()
                self.edit = lambda name, g, r: corrupt(g, r) if name == NAMES[index] else None
                with tempfile.TemporaryDirectory() as base, self.assertRaises(ValueError):
                    runner.main(["--gpu", str(Path(base)/"run")])
                self.assertEqual(self.calls, NAMES[:index+1])


if __name__ == "__main__":
    unittest.main()
