"""Synthetic checkpoints exercise the same planner, runtime loader and regeneration path."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from regenerate import HERE, regenerate

class TestResidency(unittest.TestCase):
    def test_rebuild(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            a,b,plan=d/'a',d/'b',d/'plan'
            a.write_text('LAMQ-ROUTES-1 '+'a'*64+' 2 4 2\n0 10 16\n1 40 64\n0 8 16\n1 32 64\n2 2 2\n2 0 2\n1 0\n1 1\n1 1\nEND\n')
            b.write_text('LAMQ-ROUTES-1 '+'b'*64+' 1 3 1\n0 9 16\n0 12 16\n0 15 16\n1 2\n1 2\nEND\n')
            regenerate(plan,16,[a],[])
            first=plan.read_bytes()
            self.assertEqual(first.split()[5:],[b'1',b'0'])
            with self.assertRaises(subprocess.CalledProcessError):
                regenerate(plan,16,[a,b],[])
            self.assertEqual(first,plan.read_bytes())
            broken=d/'broken'
            for bad in ['1 4\nEND','2 0 1\nEND','']:
                broken.write_text(a.read_text().replace('END',bad))
                with self.assertRaises(subprocess.CalledProcessError):
                    regenerate(plan,16,[broken],[])
                self.assertEqual(first,plan.read_bytes())
            exe=d/'load'
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-I',HERE,
                '-fsanitize=undefined','-x','c','-','-o',exe],check=True,text=True,input=r"""
#include <assert.h>
#include "residency.h"
int main(int argc,char **argv){
    assert(argc==3);
    const uint32_t layer[]={0,1,0,1};
    const size_t stride[]={16,64};
    lamq_residency p={0};
    char id[65];memset(id,'a',64);id[64]=0;
    assert(!lamq_residency_load(&p,argv[1],id,2,4,layer,stride,2,175));
    int ok=lamq_residency_load(&p,argv[1],id,2,4,layer,stride,2,256);
    assert(ok==atoi(argv[2]));
    if(ok){
        assert(p.bytes==176 && p.offset[1]==3 && p.offset[2]==5);
        assert(p.fixed[0]==1 && p.fixed[1]==0 && p.slot[0]==0 && p.slot[2]==UINT32_MAX);
        lamq_residency_free(&p);
    }
}
""")
            subprocess.run([exe,plan,'1'],check=True)
            for bad in [first.replace(b'a'*64,b'b'*64),first+b'7',first.replace(b'1\n0\n',b'2\n0\n0\n'),
                        first.replace(b'1\n0\n',b'1\n4\n')]:
                broken.write_bytes(bad)
                subprocess.run([exe,broken,'0'],check=True)
            regenerate(plan,16,[],[[sys.executable,'-c',
                'import os,sys,shutil;shutil.copyfile(sys.argv[1],os.environ["LAMQ_EXPERT_TRACE"])',str(b)]])
            self.assertEqual(plan.read_text().split()[1:],['b'*64,'1','3','1','1','2'])
            subprocess.run([exe,plan,'0'],check=True)
            regenerate(plan,0,[b],[])
            self.assertEqual(plan.read_text().split()[-1],'0')

if __name__=='__main__':unittest.main()
