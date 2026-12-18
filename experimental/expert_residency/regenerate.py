"""Rebuild a native residency plan atomically from traces or calibration commands."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent

def regenerate(output, extra_bytes, traces, commands):
    if extra_bytes < 0 or not (traces or commands):
        raise ValueError('Supply a nonnegative byte budget and at least one trace or calibration command')
    output = Path(output).absolute()
    if any(output.resolve() == Path(t).resolve() for t in traces):
        raise ValueError('Refusing to replace an input trace')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        compiler = work/'plan'
        subprocess.run([os.environ.get('CXX','c++'), '-std=c++17', '-O2',
                        HERE/'plan.cpp','-o',compiler],check=True)
        paths = list(traces)
        for i, argv in enumerate(commands):
            if not isinstance(argv,list) or not argv or not all(isinstance(s,str) for s in argv):
                raise ValueError('Each calibration command must be a nonempty JSON argument array')
            trace = work/f'{i}.routes'
            env = {k:v for k,v in os.environ.items() if not k.startswith('LAMQ_EXPERT_')}
            env['LAMQ_EXPERT_TRACE'] = str(trace)
            subprocess.run(argv, env=env, check=True)
            paths.append(trace)
        candidate = work/'new.pins'
        with candidate.open('xb') as f:
            subprocess.run([compiler, str(extra_bytes), *paths], stdout=f, check=True)
        os.replace(candidate,output)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('traces',type=Path,nargs='*')
    parser.add_argument('--extra-bytes',type=int,required=True)
    parser.add_argument('--run',type=json.loads,action='append',default=[],
                        help='JSON argv for one trace-aware native calibration run, repeatable')
    args = parser.parse_args()
    regenerate(args.output,args.extra_bytes,args.traces,args.run)
