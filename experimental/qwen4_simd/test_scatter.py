"""Check the generated routed shader and its build manifest binding."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import build_mtp_adaptive as build


class ScatterTests(unittest.TestCase):
    def test_packet_template(self):
        shader = build.scatter_shader()
        self.assertEqual(shader.count('inline float scatter_row('), 1)
        self.assertEqual(shader.count('scatter_row('), 5)
        self.assertIn('tid&16u', shader)
        self.assertIn('threadgroup half4 table[1024]', shader)
        self.assertNotIn('q4_sum(', shader)

    def test_build_guard(self):
        with self.assertRaisesRegex(ValueError, 'prepared staging'):
            build.build(None, None, scatter=True)

    @unittest.skipUnless(os.environ.get('Q4_SCATTER_BUILD'), 'needs a compiled scatter export')
    def test_export(self):
        export = Path(os.environ['Q4_SCATTER_BUILD'])
        build.check(export)
        doc = json.loads((export/'build.json').read_text())
        self.assertIs(doc['scatter_rows'], True)
        self.assertEqual(doc['packed_inputs']['mtp_adaptive/scatter.patch'],
                         build.digest(build.ADAPTIVE/'scatter.patch'))
        with TemporaryDirectory() as tmp, patch.object(build.packed, 'check', return_value=(1, 2)):
            root = Path(tmp)
            for mutation in (dict(scatter_rows=False), dict(scatter_rows=1),
                             dict(prepare_stage=False), dict(packed_inputs={})):
                (root/'build.json').write_text(json.dumps({**doc, **mutation}))
                with self.assertRaises(ValueError):
                    build.check(root)
