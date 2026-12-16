import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import build_mtp_warm as build
import run_mtp_warm as run


class WarmTests(unittest.TestCase):
    def test_specialization_preserved(self):
        template = (build.HERE/build.TEMPLATE).read_text()
        for shape in build.SHAPES:
            header = '// qwen4_attn_v1 %d %d %d\n' % shape
            src = header+build.KERNEL+') { constexpr uint width=3; }\n'
            extended = build.extend(src,template,*shape)
            self.assertTrue(extended.startswith(src))
            self.assertEqual(extended.count('kernel void q4_dense_prompt('),1)
            self.assertNotIn('@',extended)
            for invalid in (extended,header,src.replace('width=3','width=2'),src+src):
                with self.assertRaises(ValueError):
                    build.extend(invalid,template,*shape)
            with self.assertRaises(ValueError):
                build.extend(src,template+'@UNKNOWN@',*shape)

    def test_log_counters(self):
        lines = ['q4warm_schedule 2457 375','q4tile dispatches=408 projections=3213',
                 'q4group dispatches=216 projections=1701']
        run.verify_log(lines,False)
        for invalid in (lines[1:], lines+lines[:1], [*lines[:-1],'q4group dispatches=0 projections=0']):
            with self.assertRaises(ValueError):
                run.verify_log(invalid,False)
        with self.assertRaises(ValueError):
            run.verify_log(lines,True)
        run.verify_log(['q4warm_schedule 0 0','q4tile dispatches=0 projections=0',lines[-1]],True)

    def test_environment_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'check'), patch.dict(os.environ):
            root = Path(tmp)
            os.environ.update(Q4_WARM_PIPE='stale', Q4_VERIFY_ROWS='12')
            before = dict(os.environ)
            for control in (False,True):
                def fail(*args):
                    for name in run.FEATURES:
                        self.assertEqual(os.environ.get(name),None if control else '1')
                    os.environ.update(run.run_mtp.FLAGS)
                    os.environ.pop('Q4_VERIFY_ROWS',None)
                    raise ValueError('worker failed')
                with patch.object(run.run_mtp,'run',side_effect=fail):
                    with self.assertRaisesRegex(ValueError,'worker failed'):
                        run.run(root,root,root,root,control)
                self.assertEqual(dict(os.environ),before)

    def test_router_forwarding(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'check'), patch.dict(os.environ):
            root = Path(tmp)
            for mode in ('stock', 'fast'):
                with patch.object(run.run_mtp, 'run', side_effect=RuntimeError('stop')) as launch:
                    with self.assertRaisesRegex(RuntimeError, 'stop'):
                        run.run(root,root,root,root,joint=True,router_mode=mode)
                    launch.assert_called_once_with(root,root,root,root,mode)
            with self.assertRaisesRegex(ValueError, 'stock or fast'):
                run.run(root,root,root,root,router_mode='bogus')

    def test_joint_commit_boundaries(self):
        serial = [f'q4vocab {pos} 9 0' for pos in range(64,190)]
        joint = [f'q4joint {pos} 4 3 {int(pos>64)} 9 0' for pos in range(64,190,3)]
        run.verify_head(serial,False)
        run.verify_head(joint,True)
        run.verify_head(joint[:-1]+['q4joint 187 4 2 1 9 0','q4vocab 189 9 0','q4vocab 190 9 0'],True)
        for invalid in (serial, joint[:-1], joint[1:], [*joint,'q4joint 190 4 1 1 9 0'],
                        [joint[0].replace(' 3 ',' 4 '),*joint[1:]]):
            with self.assertRaises(ValueError):
                run.verify_head(invalid,True)
        with self.assertRaises(ValueError):
            run.verify_head(joint,False)


if __name__ == '__main__':
    unittest.main()
