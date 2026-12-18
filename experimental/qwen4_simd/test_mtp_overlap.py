"""Verify that the optional MTP overlap recipe cannot be silently interchanged."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import build_mtp_adaptive as build


class OverlapTests(unittest.TestCase):
    def test_recipe(self):
        with self.assertRaises(ValueError):
            build.inputs(True, True)
        base = build.inputs()
        extra = set(build.inputs(overlap=True)) - set(base)
        self.assertEqual(extra, {'mtp_adaptive/overlap/'+name for name in
                                 (*build.OVERLAP_TARGET, *build.OVERLAP_WORKER,
                                  'worker.patch', 'target.patch')})

    def test_concurrent_recipe(self):
        with self.assertRaises(ValueError):
            build.inputs(eight=True, concurrent=True)
        with TemporaryDirectory() as tmp, patch.object(build.packed, 'check', return_value=(1, 2)):
            root = Path(tmp)
            for overlap in (False, True):
                recipe = build.inputs(overlap=overlap, concurrent=True)
                self.assertEqual(set(recipe) - set(build.inputs(overlap=overlap)), {
                    'mtp_adaptive/concurrent/target.patch', 'mtp_adaptive/concurrent/project.inc'})
                doc = dict(adaptive=True, prompt_tiles=True, packed_inputs=recipe, eight=False,
                           mtp_overlap=overlap, concurrent_projections=True, verify_slots_per_layer=32)
                (root/'build.json').write_text(json.dumps(doc))
                self.assertEqual(build.check(root), (1, 2))
                for invalid in (dict(concurrent_projections=False), dict(concurrent_projections=1),
                                dict(mtp_overlap=not overlap), dict(eight=True),
                                dict(packed_inputs=build.inputs(overlap=overlap))):
                    (root/'build.json').write_text(json.dumps({**doc, **invalid}))
                    with self.assertRaises(ValueError):
                        build.check(root)

    def test_concurrent_moe(self):
        with self.assertRaises(ValueError):
            build.inputs(moe=True)
        with TemporaryDirectory() as tmp, patch.object(build.packed, 'check', return_value=(1, 2)):
            root = Path(tmp)
            for overlap in (False, True):
                recipe = build.inputs(overlap=overlap, concurrent=True, moe=True)
                self.assertEqual(set(recipe) - set(build.inputs(overlap=overlap, concurrent=True)), {
                    'mtp_adaptive/concurrent/moe.patch', 'mtp_adaptive/concurrent/router.inc',
                    'mtp_adaptive/concurrent/shared.inc'})
                doc = dict(adaptive=True, prompt_tiles=True, packed_inputs=recipe, eight=False,
                           mtp_overlap=overlap, concurrent_projections=True, concurrent_moe=True,
                           verify_slots_per_layer=32)
                (root/'build.json').write_text(json.dumps(doc))
                self.assertEqual(build.check(root), (1, 2))
                for invalid in (dict(concurrent_moe=False), dict(concurrent_moe=1),
                                dict(concurrent_projections=False), dict(eight=True),
                                dict(packed_inputs=build.inputs(overlap=overlap, concurrent=True))):
                    (root/'build.json').write_text(json.dumps({**doc, **invalid}))
                    with self.assertRaises(ValueError):
                        build.check(root)

    def test_grouped_boundaries(self):
        with self.assertRaises(ValueError):
            build.inputs(concurrent=True, boundaries=True)
        with TemporaryDirectory() as tmp, patch.object(build.packed, 'check', return_value=(1, 2)):
            root = Path(tmp)
            for overlap in (False, True):
                options = dict(concurrent=True, moe=True, overlap=overlap)
                base = build.inputs(**options)
                recipe = build.inputs(**options, boundaries=True)
                self.assertEqual(set(recipe) - set(base), {
                    'mtp_adaptive/concurrent/boundary.patch',
                    'mtp_adaptive/concurrent/ple_rows.inc'})
                doc = dict(adaptive=True, prompt_tiles=True, packed_inputs=recipe,
                           mtp_overlap=overlap, concurrent_projections=True, concurrent_moe=True,
                           grouped_boundaries=True, verify_slots_per_layer=32)
                (root/'build.json').write_text(json.dumps(doc))
                self.assertEqual(build.check(root), (1, 2))
                for invalid in (dict(grouped_boundaries=False), dict(grouped_boundaries=1),
                                dict(concurrent_moe=False), dict(eight=True),
                                dict(packed_inputs=base)):
                    (root/'build.json').write_text(json.dumps({**doc, **invalid}))
                    with self.assertRaises(ValueError):
                        build.check(root)

    def test_ple_tiles(self):
        for width in (1, 5, 8):
            with self.assertRaises(ValueError):
                build.ple_kernel(width)
        for width in (2, 3, 4):
            source = build.ple_kernel(width)
            self.assertIn(f'kernel void ple_rows_{width}(', source)
            self.assertNotIn('@', source)
            self.assertEqual(source.count('w[k]=half('), 2)
            for i in range(width):
                self.assertIn(f'rot{i} [[buffer({2+3*i})]]', source)
                self.assertIn(f'key{i} [[buffer({3+3*i})]]', source)
                self.assertIn(f'value{i} [[buffer({4+3*i})]]', source)
                self.assertEqual(source.count(f'simd_shuffle_xor(v{i},'), 4)
        with self.assertRaises(ValueError):
            build.inputs(concurrent=True, moe=True, ple_tiles=True)
        with TemporaryDirectory() as tmp, patch.object(build.packed, 'check', return_value=(1, 2)):
            root = Path(tmp)
            options = dict(boundaries=True, concurrent=True, moe=True, overlap=True)
            previous = build.inputs(**options)
            recipe = build.inputs(**options, ple_tiles=True)
            self.assertEqual(set(recipe) - set(previous),
                             {'mtp_adaptive/ple/'+f for f in build.PLE_FILES})
            doc = dict(adaptive=True, prompt_tiles=True, packed_inputs=recipe,
                       mtp_overlap=True, concurrent_projections=True, concurrent_moe=True,
                       grouped_boundaries=True, ple_tiles=True, verify_slots_per_layer=32)
            (root/'build.json').write_text(json.dumps(doc))
            self.assertEqual(build.check(root), (1, 2))
            for invalid in (dict(ple_tiles=False), dict(ple_tiles=1), dict(eight=True),
                            dict(grouped_boundaries=False), dict(packed_inputs=previous)):
                (root/'build.json').write_text(json.dumps({**doc, **invalid}))
                with self.assertRaises(ValueError):
                    build.check(root)

    def test_export_contract(self):
        with TemporaryDirectory() as tmp, patch.object(build.packed, 'check', return_value=(1, 2)):
            root = Path(tmp)
            def check(recipe, enabled, eight=False):
                doc = dict(adaptive=True, prompt_tiles=True, packed_inputs=recipe,
                           eight=eight, mtp_overlap=enabled, verify_slots_per_layer=64 if eight else 32)
                (root/'build.json').write_text(json.dumps(doc))
                return build.check(root)

            for eight in (False, True):
                for recipe in build.compatible_inputs(eight):
                    self.assertEqual(check(recipe, False, eight), (1, 2))
                    with self.assertRaises(ValueError):
                        check(recipe, True, eight)
            overlap = build.inputs(overlap=True)
            self.assertEqual(check(overlap, True), (1, 2))
            for flag in (False, 'true', 1, None):
                with self.assertRaises(ValueError):
                    check(overlap, flag)
            overlap['mtp_adaptive/overlap/anchor_pick.h'] = 'changed'
            with self.assertRaises(ValueError):
                check(overlap, True)


if __name__ == '__main__':
    unittest.main()
