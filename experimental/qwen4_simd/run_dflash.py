"""Build or run the guarded concurrent DFlash2 verifier."""
import argparse
import json
import os
from pathlib import Path

import build_mtp_adaptive as builder
import run_mtp_adaptive as runner
from audit_dflash import audit
from build_port import digest


def build(base, export, *, output_grid=False):
    builder.build(base, export, overlap=True, concurrent=True, moe=True, boundaries=True,
                  ple_tiles=True, warm_chain=True, temporal=True, causal=True,
                  packed_draft=True, prompt_hc8=True, cross_prompt=True,
                  async_history=True, prepare_stage=True, dflash=True,
                  reuse_prompt_experts=output_grid, ranked=output_grid, output_grid=output_grid)


def run(export, weights, prompt, out, draft, sha256, *, shadow=False, predictions=None):
    builder.check(export)
    manifest = json.loads((export/'build.json').read_bytes())
    if manifest.get('dflash2') is not True:
        raise ValueError('Expected concurrent DFlash2 export')
    if draft.stat().st_size != 404640032 or digest(draft) != sha256:
        raise ValueError('Wrong compact LM8 DFlash2 weights')
    flags = dict(DF_SRC=str(builder.DF), DF_WEIGHTS=str(draft.resolve()),
                 DF_CAPTURE=str((out/'features.bf16').resolve()))
    if shadow:
        flags['DF_SHADOW'] = '1'
    saved = {k:v for k,v in os.environ.items() if k.startswith('DF_')}
    try:
        for key in saved:
            del os.environ[key]
        os.environ.update(flags)
        policy = 'wide' if manifest.get('ranked_experts') else 'standard'
        result = runner.run(export, weights, prompt, out, policy=policy)
    finally:
        for key in flags:
            os.environ.pop(key, None)
        os.environ.update(saved)
    audit(out, shadow, predictions=predictions)
    print(result['client_decode_tps'], result['client_request_seconds'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    create = actions.add_parser('build')
    create.set_defaults(action=build)
    create.add_argument('base', type=Path)
    create.add_argument('export', type=Path)
    create.add_argument('--output-grid', action='store_true',
                        help='Use grouped output kernels and wide ranked expert retention')
    execute = actions.add_parser('run')
    execute.set_defaults(action=run)
    for name in ('export', 'weights', 'prompt', 'out', 'draft'):
        execute.add_argument(name, type=Path)
    execute.add_argument('sha256')
    execute.add_argument('--shadow', action='store_true')
    execute.add_argument('--predictions', type=Path)
    args = vars(parser.parse_args())
    args.pop('action')(**args)
