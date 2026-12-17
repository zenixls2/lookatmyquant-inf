"""Build a compact ARM64 companion worker beside an existing joint export."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import build_mtp
from build_port import HERE, ROOT, digest, inventory
from run_mtp_warm import check

HEADER = ROOT/'lamq_compact_gemv.hpp'
PATCH = HERE/'mtp/compact.patch'
CACHE_HEADER = ROOT/'lamq_projected_cache.hpp'
CACHE_PATCH = HERE/'mtp_projected.patch'


def inputs(projected=False):
    extra = (CACHE_HEADER, CACHE_PATCH) if projected else ()
    return {str(p.relative_to(ROOT)): digest(p) for p in (HEADER, PATCH, Path(__file__).resolve(), *extra)}


def prepare(src, projected=False):
    shutil.copytree(build_mtp.MTP, src)
    shutil.copy2(HEADER, src/HEADER.name)
    subprocess.run(['git', 'apply', '--no-index', PATCH], cwd=src, check=True)
    if projected:
        shutil.copy2(CACHE_HEADER, src/CACHE_HEADER.name)
        subprocess.run(['git', 'apply', '--no-index', CACHE_PATCH], cwd=src, check=True)


def build(base, out, projected=False):
    if out.exists() or base in out.parents:
        raise ValueError('Use a fresh directory outside the parent export')
    original = digest(base/'build.json')
    model, bundle = check(base, joint=True)
    doc = json.loads((base/'build.json').read_bytes())
    if 'compact_inputs' in doc:
        raise ValueError('Already a compact export')
    recipe = inputs(projected)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        src, result = work/'src', work/'export'
        prepare(src, projected)
        result.mkdir(mode=0o700)
        shutil.copytree(bundle, result/build_mtp.ARM)
        old = build_mtp.MTP
        try:
            build_mtp.MTP = src
            with (result/'build.log').open('x') as log:
                build_mtp.compile_worker(work, model, log)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError((result/'build.log').read_text()[-3000:]) from exc
        finally:
            build_mtp.MTP = old
        (work/'stream').rename(result/'stream')
        worker = digest(result/'stream')
        if worker == doc['stream'] or inventory(result/build_mtp.ARM) != inventory(bundle):
            raise ValueError('Expected only the draft worker to change')
        check(base, joint=True)
        if original != digest(base/'build.json') or inputs(projected) != recipe:
            raise ValueError('Inputs changed during build')
        doc.update(stream=worker, compact_parent=original, compact_inputs=recipe)
        (result/'build.json').write_text(json.dumps(doc, indent=2, sort_keys=True))
        check(result, joint=True)
        result.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--projected', action='store_true',
                        help='Include request-local projected embedding cache support')
    args = parser.parse_args()
    build(args.base.resolve(strict=True), args.out.resolve(), args.projected)
