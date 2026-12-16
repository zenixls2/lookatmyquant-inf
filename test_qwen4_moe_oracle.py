"""CPU-only contract tests: no runtime imports or checkpoint files."""
import os
import io
import json
import unittest
from unittest.mock import MagicMock, patch

import qwen4_moe_oracle as oracle


def _moe_reduce_c(routes, weights, shared, n, k, h):
    return (routes, weights, shared, n, k, h)


class Stream:
    def _stream_experts(self, x, ids, weights, shared):
        ordered = [x[r] + eid for r, row in enumerate(ids) for eid in row]
        return _moe_reduce_c(ordered, weights, shared, len(ids), 8, 2048)


class OracleTest(unittest.TestCase):
    def test_stock_header_only(self):
        for mode in ("fast", "stock"):
            header = json.dumps({f"split.routers.{mode}.layer_00":
                                 {"dtype": "BF16", "shape": [256, 2048]}}).encode()
            stream = io.BytesIO(len(header).to_bytes(8, "little") + header + b"payload")
            path = MagicMock()
            path.open.return_value.__enter__.return_value = stream
            if mode == "stock":
                oracle.check_stock(path)
            else:
                with self.assertRaisesRegex(ValueError, "stock"):
                    oracle.check_stock(path)
            path.open.assert_called_once_with("rb", buffering=0)
            self.assertEqual(stream.tell(), 8 + len(header))

    def test_patterns(self):
        slots = [i // 3 if i % 3 == 1 else -1 for i in range(256)]
        cases = oracle.patterns(slots, slots)
        for name, count in (("all_hot", 8), ("all_cold", 0), ("mixed", 4), ("repeated", 4)):
            rows = cases[name]
            self.assertEqual(len(rows), 4 if name == "repeated" else 1)
            for row in rows:
                self.assertEqual(len(row), 8)
                self.assertEqual(len(set(row)), 8)
                self.assertEqual(sum(slots[i] >= 0 for i in row), count)
        self.assertEqual(len(set(cases["repeated"])), 4)
        for row in cases["repeated"]:
            self.assertCountEqual(row, cases["mixed"][0])

    def test_invalid_pack(self):
        for gu, dn in (([0], [0]), ([0]*256, [-1]*256), ([-1]*256, [-1]*256),
                       ([0]*256, [0]*256)):
            with self.assertRaises(ValueError):
                oracle.patterns(gu, dn)

    def test_capture_preserves_slot_order_and_reducer(self):
        ids = [tuple(range(8)), tuple(reversed(range(8)))]
        original = _moe_reduce_c
        routes, final = oracle._stream(Stream(), [0, 100], ids, "weights", "shared")
        self.assertEqual(routes, list(range(8)) + list(range(107, 99, -1)))
        self.assertEqual(final, (routes, "weights", "shared", 2, 8, 2048))
        self.assertIs(original, _moe_reduce_c)

    def test_direct_guard_before_io(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(oracle, "subprocess") as sub:
            with self.assertRaisesRegex(RuntimeError, "Direct watchdog"):
                oracle.references("upstream", "pack")
            with self.assertRaisesRegex(RuntimeError, "Direct watchdog"):
                oracle.stock_references("upstream", "pack")
            sub.check_output.assert_not_called()

    @patch.object(oracle, "require_guard")
    def test_stock_t1_replay_and_exact_upstream_check(self, guard):
        import numpy as np
        from types import SimpleNamespace

        # Half precision stands in only for the 16-bit storage contract.
        mx = SimpleNamespace(array=np.array, bfloat16=np.float16, float32=np.float32,
                             uint16=np.uint16, uint32=np.uint32, sum=np.sum,
                             take_along_axis=np.take_along_axis, eval=lambda *args: None,
                             sigmoid=lambda a: np.ones_like(a))
        model = SimpleNamespace(mx=mx, np=np, nn=SimpleNamespace(silu=lambda a: a))
        gate = np.zeros((256, 2048), np.float16)
        gate[:, 0] = np.arange(256)
        moe = MagicMock()
        moe.router_w = gate.astype(np.float32)
        moe.shared_gate_w = np.zeros((1, 2048), np.float16)
        moe.shared_gu_fused.side_effect = lambda x: (x, np.ones_like(x))
        moe.shared_down.side_effect = lambda x: x
        moe.side_effect = lambda x: np.zeros_like(x)
        probs = np.arange(1, 257, dtype=np.float32)[None, :]
        probs /= probs.sum()
        mx.softmax = MagicMock(return_value=probs)
        ordered = np.array([[255, 253, 254, 252, 251, 250, 249, 248]], np.uint32)
        mx.argpartition = MagicMock(return_value=ordered)

        def stream(layer, x, ids, weights, shared):
            return np.broadcast_to(ids.T, (8, 2048)).astype(np.float32), np.zeros_like(x)

        with patch.object(oracle, "_stream", side_effect=stream):
            bits, cases = oracle._stock_cases(model, moe, gate)
            np.testing.assert_array_equal(bits, gate.view(np.uint16))
            self.assertEqual(list(cases), ["stock_0", "stock_1"])
            self.assertEqual(moe.call_count, 2)
            self.assertFalse(np.array_equal(cases["stock_0"].x, cases["stock_1"].x))
            for i, case in enumerate(cases.values()):
                actual_x, = moe.call_args_list[i].args
                self.assertEqual(actual_x.shape, (1, 1, 2048))
                np.testing.assert_array_equal(actual_x[0].view(np.uint16), case.x)
                np.testing.assert_array_equal(case.shared, case.x)
                np.testing.assert_array_equal(case.ids, ordered)
                selected = probs[0, ordered]
                np.testing.assert_array_equal(case.weights, selected / selected.sum())
                np.testing.assert_array_equal(case.routes[:, :, 0], ordered)
                for a in vars(case).values():
                    self.assertTrue(a.flags.owndata and a.flags.c_contiguous)
                call = mx.argpartition.call_args_list[i]
                np.testing.assert_array_equal(call.args[0], -probs)
                self.assertEqual((call.args[1], call.kwargs["axis"]), (8, -1))
            moe.side_effect = lambda x: -np.zeros_like(x)
            with self.assertRaisesRegex(ValueError, "row 0 differs"):
                oracle._stock_cases(model, moe, gate)
            moe.cfg.norm_topk_prob = False
            with self.assertRaisesRegex(ValueError, "normalized"):
                oracle._stock_cases(model, moe, gate)

    @patch.object(oracle, "require_guard")
    def test_wrong_revision_before_payload(self, guard):
        with patch.object(oracle.subprocess, "check_output", return_value="wrong"), \
                patch.object(oracle, "read") as read:
            with self.assertRaisesRegex(ValueError, "revision"):
                oracle.references("upstream", "pack")
            read.assert_not_called()

    @patch.object(oracle, "require_guard")
    def test_case_precision_and_shared_gate(self, guard):
        model, moe = MagicMock(), MagicMock()
        mx = model.mx
        mx.bfloat16, mx.float32 = "bf16", "fp32"
        x, ids, weights, shared, routes, final = (MagicMock() for _ in range(6))
        mx.array.side_effect = [x, ids]
        x.shape = shared.shape = final.shape = (1, 2048)
        shared.dtype = final.dtype = "bf16"
        weights.shape, weights.dtype = (1, 8), "fp32"
        routes.shape, routes.dtype = (1, 8, 2048), "fp32"
        moe.shared_gu_fused.return_value = ("gate", "up")
        mx.sigmoid.return_value.__mul__.return_value = shared
        mx.take_along_axis.return_value.__truediv__.return_value = weights
        with patch.object(oracle, "_stream") as stream:
            stream.return_value = (MagicMock(reshape=lambda *args: routes), final)
            case = oracle._case(model, moe, [tuple(range(8))])
            stream.assert_called_once_with(moe, x, ids, weights, shared)
            self.assertEqual(mx.array.call_args_list[0].kwargs["dtype"], "bf16")
            x.astype.assert_called_once_with("fp32")
            self.assertIs(case.routes, routes)
            self.assertIs(case.final, final)
            mx.eval.assert_called_once_with(weights, shared, routes, final)
            final.dtype = "fp32"
            mx.array.side_effect = [x, ids]
            with self.assertRaisesRegex(ValueError, "precision"):
                oracle._case(model, moe, [tuple(range(8))])
