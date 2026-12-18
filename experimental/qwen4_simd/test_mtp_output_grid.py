"""Check the opt-in shader configuration and its export identity."""
import os
from pathlib import Path
import unittest

import build_mtp_adaptive as build


class OutputGridTests(unittest.TestCase):
    def test_options(self):
        build.validate_grid(True, False, True, False)
        for args in [(1, False, True, False), (True, True, True, False),
                     (True, False, False, False), (True, False, True, True)]:
            with self.assertRaisesRegex(ValueError, 'Output grid'):
                build.validate_grid(*args)

    def test_recipe(self):
        recipe = build.draft_inputs({}, False, ranked=True)
        grid = build.draft_inputs({}, False, ranked=True, output_grid=True)
        key = 'mtp_adaptive/warm/output.patch'
        self.assertEqual(grid.pop(key), build.digest(build.ADAPTIVE/'warm/output.patch'))
        self.assertEqual(grid, recipe)

    @unittest.skipUnless(os.getenv('Q4_GRID_BUILD'), 'Set Q4_GRID_BUILD to test an export')
    def test_export(self):
        root = Path(os.environ['Q4_GRID_BUILD'])
        build.check(root)
        import json
        self.assertIs(json.loads((root/'build.json').read_text())['output_grid'], True)
