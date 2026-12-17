"""Exercise the MTP loopback protocol and cache without weights or a GPU."""
import json
from pathlib import Path
import subprocess
import tempfile
import struct
import time
import unittest

from run_mtp import prompt_ids, receive
from run_port import add_router_option
import argparse


class Reply(list):
    status = 200


def stream(tokens):
    return Reply(b'data: '+json.dumps(row).encode()+b'\n' for row in tokens)


class ProjectedCacheTest(unittest.TestCase):
    def test_optional_build(self):
        import build_mtp_compact as compact
        expected = {str(p.relative_to(compact.ROOT))
                    for p in (compact.CACHE_PATCH, compact.CACHE_HEADER)}
        self.assertEqual(set(compact.inputs(True)) - set(compact.inputs()), expected)
        with tempfile.TemporaryDirectory() as tmp:
            for enabled in (False, True):
                src = Path(tmp)/str(enabled)
                compact.prepare(src, enabled)
                self.assertEqual((src/compact.CACHE_HEADER.name).exists(), enabled)
                self.assertEqual('Q4_PROJECTED' in (src/'decode.cpp').read_text(), enabled)

    def test_bf16_storage(self):
        from build_port import ROOT
        with tempfile.TemporaryDirectory() as tmp:
            check = Path(tmp)/'check'
            subprocess.run(['clang++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-I', ROOT, ROOT/'tests/shared/test_lamq_projected_cache.cpp',
                            '-o', check], check=True)
            subprocess.run([check], check=True)


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.events = [dict(tokens=[i],stop=False) for i in range(128)]
        self.end = dict(stop=True,timings=dict(prompt_n=64,cache_n=0,predicted_n=128,feedback_n=127))
        self.events.append(self.end)

    def test_router_option(self):
        parser = argparse.ArgumentParser()
        add_router_option(parser)
        self.assertEqual(parser.parse_args([]).router_mode, 'stock')
        for mode in ('stock', 'fast'):
            self.assertEqual(parser.parse_args(['--router-mode', mode]).router_mode, mode)

    def test_prompt(self):
        ids = [0,248319]*32
        raw = struct.pack('<64I',*ids)
        self.assertEqual(prompt_ids(raw),ids)
        for bad in (raw[:-4],raw+b'a',b'\xff'*256):
            with self.assertRaises(ValueError):
                prompt_ids(bad)

    def test_stream(self):
        r = receive(stream(self.events), time.perf_counter())
        self.assertEqual(r['output_ids'],list(range(128)))
        self.assertEqual(r['timed_decode_forwards'],127)
        self.assertAlmostEqual(r['client_decode_tps']*r['client_decode_seconds'],127)
        self.assertFalse(r['quality_qualified'])

    def test_incomplete(self):
        for rows in (self.events[:-1], self.events[1:], self.events+[self.end]):
            with self.assertRaises(ValueError):
                receive(stream(rows),time.perf_counter())
        self.end['timings']['cache_n'] = 1
        with self.assertRaises(ValueError):
            receive(stream(self.events),time.perf_counter())

    def test_bad_tokens(self):
        for group in ([],[1,2],[248044],[248046],[-1],[False],[248320]):
            self.events[27]['tokens'] = group
            with self.assertRaises(ValueError):
                receive(stream(self.events),time.perf_counter())


if __name__ == '__main__':
    unittest.main()
