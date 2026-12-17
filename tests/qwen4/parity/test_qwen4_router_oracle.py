"""Offline T1 checks with a NumPy stand-in and synthetic steering bytes."""
import io
import json
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import qwen4_router_oracle as oracle


class CPU:
    # Exact fixture values fit in BF16. Use float16 storage for the mock
    # buffer-export test only; the tiny witness is tested in FP32 below.
    bfloat16 = np.float16
    uint16 = np.uint16
    float32 = np.float32
    take_along_axis = staticmethod(np.take_along_axis)
    sum = staticmethod(np.sum)

    @staticmethod
    def eval(*outputs):
        pass

    @staticmethod
    def softmax(x, axis):
        assert x.dtype == np.float32 and x.shape == (1, 256)
        exp = np.exp(x - x.max(axis=axis, keepdims=True))
        return exp / exp.sum(axis=axis, keepdims=True)

    @staticmethod
    def argpartition(x, kth, axis):
        assert kth == 8 and axis == -1
        return np.argsort(x, axis=axis, kind="stable").astype(np.uint32)


class RouterTest(unittest.TestCase):
    def test_guard_and_pins(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "watchdog"):
            oracle.references(None, None)
        with patch.object(oracle, "require_guard"), patch.object(oracle, "_stock_bits") as read, \
                patch.object(oracle.subprocess, "check_output", return_value="wrong") as git:
            with self.assertRaisesRegex(ValueError, "revision"):
                oracle.references(None, None)
            git.return_value = oracle.REVISION
            with patch.object(oracle, "version", side_effect=[oracle.MLX, "wrong"]), \
                    self.assertRaisesRegex(ValueError, "mlx-metal"):
                oracle.references(None, None)
            read.assert_not_called()

    @patch.object(oracle, "require_guard")
    def test_stock_only(self, guard):
        n = 256 * 2048 * 2
        fast = dict(shape=[256, 2048], dtype="BF16", data_offsets=[0, n])
        stock = dict(fast, data_offsets=[n, 2*n])
        path = MagicMock()

        def fake_file(entry):
            header = json.dumps({"split.routers.fast.layer_00": fast, oracle.STOCK: entry}).encode()
            f = io.BytesIO(len(header).to_bytes(8, "little") + header + bytes(n)
                           + b"\x80\x3f" * (n//2) + b"trailing")
            path.open.return_value.__enter__.return_value = f
            return f

        stream = fake_file(stock)
        bits = oracle._stock_bits(path)
        self.assertEqual(bits.shape, (256, 2048))
        self.assertTrue((bits == 0x3f80).all())
        self.assertEqual(stream.read(), b"trailing")
        for entry in ({}, dict(stock, dtype="F16"), dict(stock, data_offsets=[n, n+1])):
            fake_file(entry)
            with self.assertRaises(ValueError):
                oracle._stock_bits(path)

    def test_exact_and_rounded_boundary(self):
        for rounded in (False, True):
            x, w = oracle._boundary(rounded)
            logits, probs, ids, weights = oracle._route(CPU, x, w)
            self.assertEqual(logits[0, 3] < logits[0, 233], rounded)
            self.assertEqual(probs[0, 3], probs[0, 233])
            self.assertEqual(np.count_nonzero(probs > probs[0, 3]), 7)
            self.assertEqual(np.count_nonzero(probs == probs[0, 3]), 2)
            selected = probs[0, ids[0]]
            np.testing.assert_array_equal(weights[0], selected / selected.sum())
            self.assertLess(selected.sum(), 1)

    def test_probability_not_logit_ranking(self):
        x, w = oracle._stable_witness()
        self.assertTrue((w.view(np.uint32) & 0xffff == 0).all())
        logits, probs, ids, _ = oracle._route(CPU, x, w)
        self.assertEqual(np.argsort(-logits, kind="stable")[0, 7], 8)
        self.assertEqual(probs[0, 7], probs[0, 8])
        self.assertEqual(ids.tolist(), [list(range(8))])

    @patch.object(oracle, "require_guard")
    def test_equal_and_export(self, guard):
        x = np.zeros((1, 2048), np.float16)
        w = np.ones((2048, 256), np.float16).T
        c = oracle._case(CPU, x, w)
        for a in vars(c).values():
            self.assertTrue(a.flags.c_contiguous and a.flags.owndata)
        np.testing.assert_array_equal(c.router_w, w.view(np.uint16))
        self.assertTrue((c.probs == 1/256).all())
        self.assertTrue((c.weights == 1/8).all())
        with self.assertRaisesRegex(ValueError, "BF16"):
            oracle._case(CPU, x.astype(np.float32), w)
