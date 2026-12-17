"""Offline link, guard refusal and synthetic Python ABI checks only."""
import ctypes as C
import errno
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import qwen4_moe_bridge as bridge


class BridgeTests(unittest.TestCase):
    def test_link_and_guard(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QWEN4_MEMORY_GUARD_PID", None)
            lib = bridge._build(Path(tmp))
            self.assertFalse(lib.moe_fixture_create(None, None, None, None))
            self.assertEqual(C.get_errno(), errno.EPERM)
            self.assertFalse(lib.moe_fixture_run(None, 0, *([None]*7)))
            self.assertEqual(C.get_errno(), errno.EPERM)
            self.assertFalse(lib.moe_fixture_create_routed(*([None]*5), 0))
            self.assertEqual(C.get_errno(), errno.EPERM)
            self.assertFalse(lib.moe_fixture_run_routed(*([None]*8)))
            self.assertEqual(C.get_errno(), errno.EPERM)
            self.assertFalse(lib.moe_fixture_stats(None, None, None))
            self.assertEqual(C.get_errno(), errno.EINVAL)
            with self.assertRaises(RuntimeError), bridge.open_bridge(None, None, tmp):
                self.fail("entered without watchdog")

    def test_vector_lut_layout(self):
        lut = np.arange(4096, dtype=np.float16)
        tables = bridge._tables(dict(rtr2=lut, rtr3=lut, rtr4=lut))
        self.assertEqual(list(map(len, tables)), [1024]*3 + [131072, 65536, 131072, 8192])
        self.assertEqual(tables[-1], lut.tobytes())
        for bits in (2, 3):
            pairs = np.frombuffer(tables[bits+2], np.float16).reshape(-1, 2)
            for i in (0, 4095, 4096, 7152, len(pairs)-1):
                self.assertEqual(tuple(pairs[i]), (lut[i >> bits], lut[i % 4096]))

    @patch.object(bridge, "require_guard")
    @patch.object(bridge, "_inputs", return_value=([b"s"]*7, [b"t"]*14))
    @patch.object(bridge, "_build")
    def test_persistent_calls(self, build, inputs, guard):
        lib = build.return_value
        lib.moe_fixture_create.return_value = 123

        def stats(handle, hot, cold):
            self.assertEqual(handle, 123)
            hot._obj.layers = 1
            cold._obj.hits = 2**34
            cold._obj.slots = 8
            return 1

        def run(handle, n, x, ids, weights, shared, routes, output, sizes):
            self.assertEqual(handle, 123)
            self.assertEqual(list(sizes), [n*i for i in (4096, 32, 32, 4096, 65536, 4096)])
            C.memmove(output, shared, sizes[5])
            C.memset(routes, 0, sizes[4])
            return 1

        lib.moe_fixture_stats.side_effect = stats
        lib.moe_fixture_run.side_effect = run
        with bridge.open_bridge(".", ".", ".") as call:
            for n in (1, 4):
                x = np.zeros((n, 2048), np.uint16)
                ids = np.arange(n*8, dtype=np.uint32).reshape(n, 8)
                weights = np.ones((n, 8), np.float32)
                shared = np.full_like(x, 0x4321)
                routes, out = call(x, ids, weights, shared)
                self.assertEqual(routes.shape, (n, 8, 2048))
                self.assertEqual(routes.dtype, np.float32)
                self.assertFalse(routes.any())
                np.testing.assert_array_equal(out, shared)
                self.assertEqual(call.stats()[1]["hits"], 2**34)
                with self.assertRaises(ValueError):
                    call(x, ids, weights[:, ::-1], shared)
        lib.moe_fixture_create.assert_called_once()
        lib.moe_fixture_destroy.assert_called_once_with(123)
        with self.assertRaises(RuntimeError):
            call.stats()

    @patch.object(bridge, "require_guard")
    @patch.object(bridge, "_inputs", return_value=([b"s"]*7, [b"t"]*14))
    @patch.object(bridge, "_build")
    def test_routed(self, build, inputs, guard):
        gate = np.full((256, 2048), 0x3f80, np.uint16)
        for bad in (gate[:-1], gate[:, ::-1], gate.view(np.float16)):
            with self.assertRaises(ValueError), bridge.open_bridge(".", ".", ".", gate=bad):
                self.fail("invalid gate")
        build.assert_not_called()
        lib = build.return_value
        lib.moe_fixture_create_routed.return_value = 321
        x = np.zeros((1, 2048), np.uint16)
        shared = np.full_like(x, 0xabcd)
        ordered = np.array([[255, 1, 12, 33, 0, 14, 3, 4]], np.uint32)
        w = np.linspace(.25, 0, 8, dtype=np.float32).reshape(1, 8)
        r = np.arange(8*2048, dtype=np.float32).reshape(1, 8, 2048)

        def stats(handle, hot, cold):
            self.assertEqual(handle, 321)
            cold._obj.slots = 8
            cold._obj.hits = lib.moe_fixture_run_routed.call_count
            return 1

        def run(handle, xp, ids, weights, sp, routes, output, sizes):
            self.assertEqual((handle, xp, sp), (321, x.ctypes.data, shared.ctypes.data))
            self.assertEqual(list(sizes), [4096, 32, 32, 4096, 65536, 4096])
            for dest, a in zip((ids, weights, routes, output), (ordered, w, r, shared)):
                C.memmove(dest, a.ctypes.data, a.nbytes)
            return 1

        lib.moe_fixture_stats.side_effect = stats
        lib.moe_fixture_run_routed.side_effect = run
        with bridge.open_bridge(".", ".", ".", gate=gate) as call:
            args = lib.moe_fixture_create_routed.call_args.args
            self.assertEqual(args[1][7], (bridge.ROOT / "qwen4_router.metal").read_bytes())
            self.assertEqual(args[-2:], (gate.ctypes.data, gate.nbytes))
            for bad in (gate, x[:, ::-1], x.view(np.float16)):
                with self.assertRaises(ValueError):
                    call(bad, shared)
            with self.assertRaises(ValueError):
                call(x, gate)
            first = call(x, shared)
            shared.fill(0xbeef)
            second = call(x, shared)
            self.assertTrue((first[-1] == 0xabcd).all())
            for a, expected in zip(second, (ordered, w, r, shared)):
                self.assertEqual(a.dtype, expected.dtype)
                np.testing.assert_array_equal(a, expected)
            self.assertEqual(call.stats()[1]["hits"], 2)
            lib.moe_fixture_run_routed.side_effect = None
            lib.moe_fixture_run_routed.return_value = 0
            C.set_errno(errno.EIO)
            with self.assertRaises(OSError) as exc:
                call(x, shared)
            self.assertEqual(exc.exception.errno, errno.EIO)
        inputs.assert_called_once()
        lib.moe_fixture_create_routed.assert_called_once()
        lib.moe_fixture_create.assert_not_called()
        lib.moe_fixture_run.assert_not_called()
        lib.moe_fixture_destroy.assert_called_once_with(321)
        with self.assertRaises(RuntimeError):
            call(x, shared)

    def test_small_stage_released(self):
        lib = Mock()
        lib.moe_fixture_create.return_value = 99
        with (patch.object(bridge, "require_guard"), patch.object(bridge, "_build", return_value=lib),
              patch.object(bridge, "_inputs", return_value=([b"s"]*7, [b"t"]*14)),
              self.assertRaises(ValueError), bridge.open_bridge(".", ".", ".")):
            self.fail("too few slots")
        lib.moe_fixture_destroy.assert_called_once_with(99)


if __name__ == "__main__":
    unittest.main()
