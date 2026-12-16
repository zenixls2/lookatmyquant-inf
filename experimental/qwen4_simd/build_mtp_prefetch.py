"""Build the optional source-expanded LM5 verifier on a joint MTP export."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from build_port import HERE, ROOT, digest, inventory
from build_mtp import ARM
from run_mtp_warm import check

TEMPLATE = 'mtp_joint/lm5_prefetch.metal'
KEY = 'shaders/qwen4_attn_lm5'
PARENT = '7c54df8196cb30d1aa487cfe6feeee35ef67cebb4029c7c0ab78265b72c5edab'


def inputs():
    return {name: digest(HERE/name) for name in (TEMPLATE, 'build_mtp_prefetch.py')}


def expand(path):
    if digest(path) != PARENT:
        raise ValueError('Expected the original joint LM5 projection shader')
    text = path.read_text()
    start = text.index('template<uint S>\ninline void verifier3(')
    end = text.index('#define VERIFIER3(', start)
    return text[:start] + (HERE/TEMPLATE).read_text() + '\n' + text[end:]


def build(base, out):
    if base == out or base in out.parents or out.exists():
        raise ValueError('Use a fresh directory outside the parent export')
    manifest = base/'build.json'
    original = digest(manifest)
    _, bundle = check(base, joint=True)
    doc = json.loads(manifest.read_bytes())
    recipe = inputs()
    revision = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        dest = work/ARM
        shutil.copytree(bundle, dest)
        path = dest/(KEY+'.metal')
        path.write_text(expand(path))
        obj = work/'lm5.air'
        subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-fno-fast-math', '-Werror',
                        '-c', path, '-o', obj], check=True)
        subprocess.run(['xcrun', 'metallib', obj, '-o', path.with_suffix('.metallib')], check=True)
        obj.unlink()
        files = inventory(dest)
        before = doc['variants'][ARM]['files']
        expected = {KEY+'.metal', KEY+'.metallib'}
        if files.keys() != before.keys() or {k for k in files if files[k] != before[k]} != expected:
            raise ValueError('Unexpected change outside LM5')
        shutil.copy2(base/'stream', work/'stream')
        check(base, joint=True)
        if original != digest(manifest) or inputs() != recipe or digest(work/'stream') != doc['stream']:
            raise ValueError('Build inputs changed')
        doc.update(prefetch_inputs=recipe, prefetch_base=original, prefetch_revision=revision)
        doc['variants'][ARM]['files'] = files
        with (work/'build.json').open('x') as f:
            json.dump(doc, f, sort_keys=True, indent=2)
        check(work, joint=True)
        work.rename(out)
    print('Verified', len(files), 'target files. Only LM5 source and library changed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.base.resolve(strict=True), args.out.resolve())
