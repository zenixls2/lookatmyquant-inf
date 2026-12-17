"""Rebuild the RTR4 overlay and validate its optional runtime counters."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import build_mtp_packed as build
from check_mtp_rtr4 import verify_tiles, verify_events, verify_rotation


class Rtr4Tests(unittest.TestCase):
    def test_schedule(self):
        base = ['q4joint 64 4 2 0', 'q4joint 66 4 1 1']
        for verify in (False, True):
            for prompt in (False, True):
                rows = base + ['q4rtr 0 63 '+('192 1512' if prompt else '0 0')]
                rows.extend('q4rtr '+pos+' 3 '+('24 72' if verify else '0 0')
                            for pos in ('64', '66'))
                verify_tiles(rows, verify, prompt)
                tail = rows + ['q4parts 189 0 2', 'q4rtr 189 2 0 0']
                verify_tiles(tail, verify, prompt)
                for bad in (rows[:-1], rows + rows, tail[:-1], rows + ['q4rtr 189 2 0 0']):
                    with self.assertRaises(ValueError):
                        verify_tiles(bad, verify, prompt)
                with self.assertRaises(ValueError):
                    verify_tiles(rows, not verify, prompt)
                with self.assertRaises(ValueError):
                    verify_tiles(rows, verify, not prompt)

    def test_event_order(self):
        with self.assertRaises(ValueError):
            build.inputs(route_event=True)
        self.assertEqual(set(build.inputs(ple_ring=True, route_event=True))
                         - set(build.inputs(ple_ring=True)), {build.EVENT})
        base = ['q4joint 64 4 2 0', 'q4joint 66 4 1 1']
        events = [f'q4event {pos} {layer} {37*i+layer-2} 1 1024 234'
                  for i, pos in enumerate((64, 66)) for layer in range(3, 40)]
        verify_events(base + events, True)
        verify_events(base, False)
        with self.assertRaises(ValueError):
            verify_events(base + events, False)
        for bad in (events[:-1], events[::-1], events + events, [],
                    events[:37] * 2, ['q4event 64 3 2 1 1024 234'] + events[1:]):
            with self.assertRaises(ValueError):
                verify_events(base + bad, True)

    def test_rotation(self):
        self.assertEqual(set(build.inputs(rotation=True))-set(build.inputs()),
                         {build.ROTATION_PATCH, build.ROTATION_SHADER})
        for mode in (False, True):
            rows = [f'q4rotation {n} {int(mode)}' for n in (2048, 4096, 512, 2048, 2048)]
            verify_rotation(rows, mode)
            with self.assertRaises(ValueError):
                verify_rotation(rows, not mode)
            for bad in (rows[:-1], rows + rows, rows[1:] + ['q4rotation 4096 0']):
                with self.assertRaises(ValueError):
                    verify_rotation(bad, mode)

    def test_prompt_tiles(self):
        from run_mtp_prompt import verify_prompt
        with self.assertRaises(ValueError):
            build.inputs(prompt_tiles=True)
        options = dict(ple_ring=True, rtr4=True, route_event=True, rotation=True)
        self.assertEqual(set(build.inputs(**options, prompt_tiles=True))-set(build.inputs(**options)),
                         {build.PROMPT_PATCH, build.PROMPT_MIX, build.PROMPT_FOUR})
        for tiled in (False, True):
            mode, groups = ('F', 320) if tiled else ('A', 375)
            lines = ['q4joint 64 4 3 0', f'q4six {mode} 64 74',
                     'q4tile dispatches=408 projections=3213',
                     'q4group dispatches=216 projections=1701', 'q4overlap prefixes=266',
                     f'q4bulk n=63 width=8 groups={groups} hits=16677 misses=3483 bytes=3399767872']
            if tiled:
                lines += ['q4warm_schedule 2520 320', 'q4prompt_read 63 1', 'q4prompt_hc 1110 74']
                lines += [f'q4prompt_ple {i} 8' for i in range(0, 56, 8)] + ['q4prompt_ple 56 7']
            else:
                lines += ['q4warm_schedule 2457 375', 'q4prompt_hc 0 0']
            verify_prompt(lines, tiled)
            verify_prompt(lines + ['q4parts 189 0 2 1', f'q4six {mode} 189 0'], tiled)
            for bad in (lines[:-1], lines + lines[-1:], lines + ['q4parts 189 0 2 1'],
                        [l.replace('3483', '3484') for l in lines]):
                with self.assertRaises(ValueError):
                    verify_prompt(bad, tiled)
            with self.assertRaises(ValueError):
                verify_prompt(lines, not tiled)

    def test_build(self):
        self.assertEqual(set(build.inputs(rtr4=True))-set(build.inputs()),
                         {build.RTR4_PATCH, build.RTR4_SHADER})
        for mode in ('packed', 'prepare', 'ring'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp)
                build.build_mtp.sources(src, '// fixture\n')
                build.build_mtp.apply(src, build.warm.PATCH)
                build.warm.add_joint(src, build.inventory(src))
                build.build_mtp.apply(src, build.PATCH)
                if mode == 'ring':
                    build.add_ring(src, build.inventory(src))
                if mode == 'prepare':
                    build.build_mtp.apply(src, build.PREPARE)
                build.add_rtr4(src, build.inventory(src))
                if mode == 'ring':
                    build.build_mtp.apply(src, build.EVENT)
                build.add_rotation(src, build.inventory(src))
                affected = build.RTR4_HOST | {build.ROTATION_HOST}
                if mode == 'ring':
                    build.add_prompt(src, build.inventory(src))
                    affected |= build.PROMPT_HOST
                    shader = build.prompt_shader(src)
                    for width in (3, 4):
                        for op in ('start', 'end', 'spin'):
                            self.assertEqual(shader.count(f'kernel void hc_{op}{width}('), 1)
                    for marker in ('START_ARGS', 'END_ARGS', 'ROT_ARGS', 'START_BIND', 'END_BIND', 'ROT_BIND', 'CONFIG_SLOT', 'ROT_BODY'):
                        self.assertNotIn(marker, shader)
                units = [src/n for n in sorted(affected) if not n.endswith('.h')]
                subprocess.run(['clang', '-fsyntax-only', '-DNATIVE_QWEN4_PIPELINE=1',
                                '-fobjc-arc', '-fblocks', *units], check=True)


if __name__ == '__main__':
    unittest.main()
