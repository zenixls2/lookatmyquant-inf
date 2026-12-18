"""Check generated RTR3 Metal shifts against a single-row integer oracle."""
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest.mock import patch
import re
import unittest
import build_mtp_adaptive as build


class WarmChainTests(unittest.TestCase):
    window_builder = 'cf5d00d3d99ced2262c44605d406b380314ec2f6052854592643b0be433aca8b'
    stage_builder = '639e7bb6020eff10a8ac27b1f087c2439c87d6aac73dd336d1f498a81af82d43'
    preload_builder = 'f9b88c7afa190ddd3e54c7a1126521e29d7e0ac33f2983aa203c4e154bcb09a2'
    history_builder = 'c5d05d977d108c4fa52cf3eb24c6a822306c789450e5e3a9dc4e06fbf71e8257'
    cross_builder = 'ac53f5eb058583b8a56dab3dd359fe268f1b113d9babbd52abde4695d25bc147'
    hc8_builder = 'b49cc5a5b666c619f46c5763914ef587a0098dc060575c52f17ba156b6d78191'
    packed_builder = '0671cbd4466a26f7ee65a00a126b152eb3f4adc57e9f804b89327e927d88e4d8'
    previous_builder = 'f3fdf7aff0e64a565f1ab2a0454dc5e8a933fd9164cee2c62083e9276c0437d5'

    def expected_recipes(self, recipe, *older):
        return [recipe, *({**recipe, 'build_mtp_adaptive.py': digest}
                          for digest in (self.window_builder, self.stage_builder, self.preload_builder, self.history_builder, self.cross_builder, self.hc8_builder, *older))]

    def test_requires_compatible_pipeline(self):
        with self.assertRaises(ValueError):
            build.inputs(warm_chain=True, overlap=True)
        with self.assertRaises(ValueError):
            build.inputs(warm_chain=True, ple_tiles=True)
        with self.assertRaises(ValueError):
            build.inputs(eight=True, warm_chain=True, ple_tiles=True, overlap=True,
                         concurrent=True, moe=True, boundaries=True)

    def test_recipe_isolated(self):
        options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True, overlap=True)
        previous = build.inputs(**options)
        current = build.inputs(**options, warm_chain=True)
        self.assertEqual(set(current) - set(previous),
                         {'mtp_adaptive/warm/target.patch', 'mtp_adaptive/warm/rtr3.metal'})
        recipes = build.compatible_inputs(**options, warm_chain=True)
        self.assertEqual(recipes, self.expected_recipes(
            current, self.packed_builder, self.previous_builder,
            '0868841f02abf3b19d2dc815a66245001249a4549f601bab4c0ba57964fb460c',
            '3c126af18c0da5d247b6c67d9798eadc2f64da49527d52cc7e2c2311ec645e75'))
        self.assertNotIn(current, build.compatible_inputs(**options))

    def test_temporal_recipe(self):
        with self.assertRaises(ValueError):
            build.inputs(temporal=True)
        options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True,
                       overlap=True, warm_chain=True)
        recipe = build.inputs(**options, temporal=True)
        self.assertEqual(set(recipe) - set(build.inputs(**options)),
                         {'mtp_adaptive/temporal/' + n for n in
                          ('target.patch', 'temporal.inc', 'temporal.metal')})
        self.assertEqual(build.compatible_inputs(**options, temporal=True),
                         self.expected_recipes(recipe, self.packed_builder, self.previous_builder,
                             '0868841f02abf3b19d2dc815a66245001249a4549f601bab4c0ba57964fb460c'))
        self.assertNotIn(recipe, build.compatible_inputs(**options))

    def test_causal_recipe(self):
        with self.assertRaises(ValueError):
            build.inputs(causal=True)
        options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True,
                       overlap=True, warm_chain=True, temporal=True)
        recipe = build.inputs(**options, causal=True)
        self.assertEqual(set(recipe) - set(build.inputs(**options)),
                         {'mtp_adaptive/causal/target.patch', 'mtp_adaptive/causal/causal.inc'})
        self.assertEqual(build.compatible_inputs(**options, causal=True),
                         self.expected_recipes(recipe, self.packed_builder, self.previous_builder))
        self.assertNotIn(recipe, build.compatible_inputs(**options))

    def test_packed_draft(self):
        with self.assertRaises(ValueError):
            build.inputs(packed_draft=True)
        options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True,
                       overlap=True, warm_chain=True, temporal=True, causal=True)
        recipe = build.inputs(**options, packed_draft=True)
        self.assertEqual(set(recipe) - set(build.inputs(**options)), {'mtp_adaptive/packed_draft/target.patch'})
        self.assertEqual(build.compatible_inputs(**options, packed_draft=True),
                         self.expected_recipes(recipe, self.packed_builder))
        self.assertNotIn(recipe, build.compatible_inputs(**options))

    def test_prompt_hc8(self):
        with self.assertRaises(ValueError):
            build.inputs(prompt_hc8=True)
        for draft in (False, True):
            options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True, packed_draft=draft,
                           overlap=True, warm_chain=True, temporal=True, causal=True)
            recipe = build.inputs(**options, prompt_hc8=True)
            self.assertEqual(set(recipe) - set(build.inputs(**options)),
                             {'mtp_adaptive/hc8/' + n for n in ('target.patch', 'hc8.inc', 'hc8.metal')})
            self.assertEqual(build.compatible_inputs(**options, prompt_hc8=True),
                             self.expected_recipes(recipe))
            self.assertNotIn(recipe, build.compatible_inputs(**options))

    def test_cross_prompt(self):
        options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True,
                       overlap=True, warm_chain=True, temporal=True, causal=True)
        with self.assertRaises(ValueError):
            build.inputs(**options, cross_prompt=True)
        for draft in (False, True):
            options.update(prompt_hc8=True, packed_draft=draft)
            base = build.inputs(**options)
            new = build.inputs(**options, cross_prompt=True)
            self.assertEqual(set(new)-set(base),
                             {'mtp_adaptive/warm/cross.patch', 'mtp_adaptive/warm/preload.patch'})
            old = new.copy()
            del old['mtp_adaptive/warm/preload.patch']
            self.assertEqual(build.compatible_inputs(**options, cross_prompt=True),
                             [new, {**new, 'build_mtp_adaptive.py': self.window_builder},
                          {**new, 'build_mtp_adaptive.py': self.stage_builder},
                          {**new, 'build_mtp_adaptive.py': self.preload_builder},
                              {**old, 'build_mtp_adaptive.py': self.history_builder},
                              {**old, 'build_mtp_adaptive.py': self.cross_builder}])
            self.assertNotIn(old, build.compatible_inputs(**options, cross_prompt=True))
            self.assertNotIn(new, build.compatible_inputs(**options))

    def test_async_history(self):
        with self.assertRaises(ValueError):
            build.inputs(async_history=True)
        base = build.inputs(overlap=True)
        current = build.inputs(overlap=True, async_history=True)
        self.assertEqual(set(current)-set(base), {'mtp_adaptive/overlap/history.patch'})
        self.assertEqual(build.compatible_inputs(overlap=True, async_history=True),
                         [current, {**current, 'build_mtp_adaptive.py': self.window_builder},
                          {**current, 'build_mtp_adaptive.py': self.stage_builder},
                          {**current, 'build_mtp_adaptive.py': self.preload_builder},
                          {**current, 'build_mtp_adaptive.py': self.history_builder}])
        self.assertNotIn(current, build.compatible_inputs(overlap=True))

    def test_prepare_stage(self):
        with self.assertRaises(ValueError):
            build.inputs(prepare_stage=True)
        options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True,
                       overlap=True, warm_chain=True, temporal=True, causal=True,
                       prompt_hc8=True, cross_prompt=True, async_history=True)
        before = build.inputs(**options)
        current = build.inputs(**options, prepare_stage=True)
        self.assertEqual(set(current)-set(before), {'mtp_adaptive/warm/stage.patch'})
        self.assertEqual(build.compatible_inputs(**options, prepare_stage=True),
                         [current, {**current, 'build_mtp_adaptive.py': self.window_builder},
                          {**current, 'build_mtp_adaptive.py': self.stage_builder}])
        self.assertNotIn(current, build.compatible_inputs(**options))

    def test_prompt_experts(self):
        with self.assertRaises(ValueError):
            build.inputs(reuse_prompt_experts=True)
        options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True,
                       overlap=True, warm_chain=True, temporal=True, causal=True,
                       prompt_hc8=True, cross_prompt=True, prepare_stage=True)
        before = build.inputs(**options)
        current = build.inputs(**options, reuse_prompt_experts=True)
        self.assertEqual(set(current)-set(before), {'mtp_adaptive/warm/' + name for name in
                         ('window.patch', 'window.inc', 'window_stage.inc')})
        self.assertEqual(build.compatible_inputs(**options, reuse_prompt_experts=True),
                         [current, {**build.previous_windows(current), 'build_mtp_adaptive.py': self.window_builder}])
        self.assertNotIn(current, build.compatible_inputs(**options))

    def test_prompt_window_publication(self):
        from check_mtp_resident import prompt_windows
        rows = [f"q4window {i} 1" for i in range(4, 38)]
        join = ["stage_prepared 1 100"]
        self.assertFalse(prompt_windows(join))
        self.assertTrue(prompt_windows(rows + join))
        wide = rows + ["q4window 38 1", "q4window 39 1"]
        self.assertTrue(prompt_windows(wide + join, wide=True))
        with self.assertRaises(ValueError):
            prompt_windows(wide + join)
        with self.assertRaises(ValueError):
            prompt_windows(rows + join, wide=True)
        for trace in (rows, join + rows, rows[:-1] + join, rows[1:] + join,
                      rows[::-1] + join, rows + rows + join,
                      rows[:-1] + ["q4window 37 0"] + join):
            with self.assertRaises(ValueError):
                prompt_windows(trace)

    def test_stage_publication(self):
        from check_mtp_resident import stage_wait
        warm = "q4warm 0 digest"
        join = "stage_prepared 1 250"
        self.assertIsNone(stage_wait([warm], 0, False))
        self.assertEqual(stage_wait([join, warm], 0, False), 0.00025)
        for lines in ([warm, join], [join], [join, join, warm], ["stage_prepared 0 1", warm],
                      ["stage_prepared 1 -1", warm], ["stage_prepared", warm]):
            with self.assertRaises(ValueError):
                stage_wait(lines, 0, False)
        for resident, eight in ((1, False), (0, True)):
            with self.assertRaises(ValueError):
                stage_wait([join, warm], resident, eight)

    def test_resident_preload_join(self):
        from check_mtp_resident import preload_wait
        init = "q4resident_init 256 256 10"
        join = "resident_preload 2 1 2500"
        warm = "q4warm 0 digest"
        self.assertIsNone(preload_wait([warm], 0))
        self.assertIsNone(preload_wait([warm, init, init], 2))
        self.assertEqual(preload_wait([init, init, join, warm], 2), 0.0025)
        for lines in ([init, init, warm], [init, join, init, warm], [init, init, warm, join],
                      [init, init, join, join, warm], [init, init, "resident_preload 2 0 42", warm],
                      [init, init, "resident_preload 1 1 42", warm]):
            with self.assertRaises(ValueError):
                preload_wait(lines, 2)

    def test_packed_manifest(self):
        options = dict(concurrent=True, moe=True, boundaries=True, ple_tiles=True,
                       overlap=True, warm_chain=True, temporal=True, causal=True)
        doc = dict(adaptive=True, prompt_tiles=True, verify_slots_per_layer=32,
                   concurrent_projections=True, concurrent_moe=True, grouped_boundaries=True,
                   ple_tiles=True, mtp_overlap=True, warm_chain=True, temporal_gdn=True,
                   causal_rows=True, packed_draft=True,
                   packed_inputs=build.inputs(**options, packed_draft=True))
        with TemporaryDirectory() as tmp, patch.object(build.packed, 'check', return_value=(1, 2)):
            root = Path(tmp)
            manifest = root/'build.json'
            manifest.write_text(json.dumps(doc))
            self.assertEqual(build.check(root), (1, 2))
            for change in (dict(async_history=1), dict(async_history=True),
                           dict(cross_prompt=1), dict(cross_prompt=True), dict(prompt_hc8=1), dict(prompt_hc8=True), dict(packed_draft=1), dict(packed_draft=False), dict(causal_rows=False),
                           dict(eight=True), dict(packed_inputs=build.inputs(**options))):
                manifest.write_text(json.dumps({**doc, **change}))
                with self.assertRaises(ValueError):
                    build.check(root)

    def test_row(self):
        source=(build.ADAPTIVE/'warm/rtr3.metal').read_text()
        self.assertIn('uint w=(N-16-base)*3/32;',source)
        self.assertIn('tail=w+2<N*3/32?p[2]:0;',source)
        self.assertIn('if(base%32==0)',source)
        terms=re.findall(r'const uint bits=([^;]+);',source)
        self.assertEqual(len(terms),8)
        shifts=[]
        for term in terms:
            parsed=re.fullmatch(r'(low|high)>>(\d+)',term)
            if parsed:
                shifts.append((parsed[1],int(parsed[2]),None))
            else:
                parsed=re.fullmatch(r'\(low>>(\d+)\)\|\(high<<(\d+)\)',term)
                self.assertIsNotNone(parsed)
                shifts.append(('low',int(parsed[1]),int(parsed[2])))
        rng=random.Random(121)
        for row in [0,(1<<6144)-1]+[rng.getrandbits(6144) for _ in range(20)]:
            words=[(row>>(32*i))&0xffffffff for i in range(192)]
            for base in range(0,2048,16):
                w=(2048-16-base)*3//32
                low,high=words[w:w+2]
                tail=words[w+2] if w+2<len(words) else 0
                if base%32==0:
                    low=(low>>16)|(high<<16)
                    high=(high>>16)|(tail<<16)
                for j,(word,right,left) in enumerate(shifts):
                    bits=(low if word=='low' else high)>>right
                    if left is not None:bits|=high<<left
                    expected=[(row>>(3*(2047-base-2*j-k)))&4095 for k in (0,1)]
                    self.assertEqual([(bits>>3)&4095,bits&4095],expected)

if __name__=='__main__':
    unittest.main()
