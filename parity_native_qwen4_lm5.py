"""Opt-in, guarded single-row LM5 device parity. Requires macOS and MLX 0.32.5."""
import argparse
import ctypes as C
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import types

from qwen4_lm5_guard import supervise

ROOT = Path(__file__).resolve().parent
REVISION = '0abf32d8cfdf5a4c414297c353867d416ef0cd96'
KEY = 'NATIVE_QWEN4_LM5_T1'
NAME = 'linear_attn.in_proj_qkv'
FACTORS = (.01, 1., 10.)


def build(tmp):
    air = tmp / 'lm5.air'
    subprocess.run(['xcrun', 'metal', '-std=metal3.1', '-c',
                    ROOT / 'qwen4_lm5_t1.metal', '-o', air], check=True)
    subprocess.run(['xcrun', 'metallib', air, '-o', tmp / 'lm5.metallib'], check=True)
    subprocess.run(['clang', '-fobjc-arc', '-Wall', '-Wextra', '-Werror', '-dynamiclib',
                    '-framework', 'Foundation', '-framework', 'Metal',
                    ROOT / 'native_qwen4_lm5.m', ROOT / 'parity_native_qwen4_lm5.m',
                    '-o', tmp / 'lm5.dylib'], check=True)


def inputs(config, upstream, model):
    if json.loads(config.read_text()) != {KEY: '1'}:
        raise ValueError(f'Explicit {KEY} opt-in required')
    git = ['git', '--no-replace-objects', '-C', upstream]
    if subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip() != REVISION:
        raise ValueError(f'Requires LookAtMyQuant {REVISION}')
    # Read the committed source directly, avoiding dirty files and package shadowing.
    source = subprocess.check_output([*git, 'show', f'{REVISION}:runtime_mlx/lamq.py'])
    if version('mlx') != '0.32.5':
        raise ValueError('Requires MLX 0.32.5')
    layers = []
    for i in range(40):
        meta = json.loads((model / f'layer_{i:02d}_meta.json').read_text())
        if meta['linears'].get(NAME, {}).get('fmt') == 'lm5':
            layers.append(i)
    if len(layers) != 17:
        raise ValueError('Expected 17 LM5 QKV layers')
    for name in ['luts.safetensors', *(f'layer_{i:02d}_packed.safetensors' for i in layers)]:
        path = model / name
        if not path.is_file() or path.stat().st_size < 8:
            raise ValueError(f'Missing or truncated {name}')
    return source, layers


def compare(a, b):
    import numpy as np
    for y in (a, b):
        if y.shape != (1, 8192) or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError('Invalid FP32 projection')
    return int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))


def require_guard():
    if (os.getppid() <= 1 or os.environ.get('QWEN4_MEMORY_GUARD_PID') != str(os.getppid())
            or os.getsid(0) != os.getpid() or 'QWEN4_LOCK_FD' not in os.environ
            or not os.path.samefile(int(os.environ['QWEN4_LOCK_FD']), Path.home() / '.qwen4-gpu.lock')):
        raise RuntimeError('Direct watchdog supervision required')


def worker(config, upstream, model, tmp):
    require_guard()
    source, layers = inputs(config, upstream, model)
    os.environ[KEY] = '1'
    import mlx.core as mx
    import numpy as np
    mx.set_memory_limit(1 << 30)
    mx.set_cache_limit(32 << 20)
    lamq = types.ModuleType('lamq')
    exec(compile(source, 'runtime_mlx/lamq.py', 'exec'), lamq.__dict__)
    native = C.CDLL(str(tmp / 'lm5.dylib')).project
    native.argtypes = [C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t)]
    native.restype = C.c_int
    levels = mx.load(str(model / 'luts.safetensors'))['lm5'].astype(mx.float32)
    rng = np.random.default_rng(73)
    digest = hashlib.sha256()
    count = different = 0
    for i in layers:
        require_guard()
        weights = mx.load(str(model / f'layer_{i:02d}_packed.safetensors'))
        codes = weights[f'lin.{NAME}.codes'].view(mx.uint32)
        scales = weights[f'lin.{NAME}.scales']
        lut = weights.get(f'lin.{NAME}.lut', levels)
        if (codes.shape != (8192, 320) or scales.size != 8192 or scales.dtype != mx.float16
                or lut.size != 32 or lut.dtype != mx.float32):
            raise ValueError(f'Invalid packed layout in layer {i}')
        packed = [np.ascontiguousarray(t) for t in (codes, lut, scales)]
        if not all(np.isfinite(t).all() for t in packed[1:]):
            raise ValueError('Nonfinite weights')
        digest.update(bytes([i]))
        for t in packed:
            digest.update(t)
        for factor in FACTORS:
            require_guard()
            x = (rng.normal(size=(1, 2048)) * factor).astype(np.float16)
            a = np.array(lamq.lm_gemm_few(mx.array(x), codes, lut, scales, 8192, 2048, 5))
            b = np.full((1, 8192), np.nan, dtype=np.float32)
            arrays = [x, *packed, b]
            pointers = (C.c_void_p * 5)(*(v.ctypes.data for v in arrays))
            sizes = (C.c_size_t * 5)(*(v.nbytes for v in arrays))
            if not native(os.fsencode(tmp / 'lm5.metallib'), pointers, sizes):
                raise RuntimeError('Native LM5 dispatch failed')
            different += compare(a, b)
            count += a.size
        del weights, codes, lut, scales, packed, arrays
        mx.clear_cache()
    require_guard()
    result = dict(layer_indices=layers, fp32_values=count, bit_differences=different,
                  reference_revision=REVISION, mlx='0.32.5', full_model=False,
                  packed_inputs_sha256=digest.hexdigest(), config={KEY: '1'})
    with (tmp / 'result.json').open('x') as out:
        json.dump(result, out)


def validate(result, layers):
    if (result['layer_indices'] != layers or len(layers) != 17
            or result['fp32_values'] != 17 * 3 * 8192 or result['bit_differences'] != 0
            or result['reference_revision'] != REVISION or result['full_model'] is not False
            or result['mlx'] != '0.32.5' or result['config'] != {KEY: '1'}
            or len(bytes.fromhex(result['packed_inputs_sha256'])) != 32):
        raise ValueError(f'LM5 parity failed: {result}')


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path, help='new directory for guard.json and parity.json')
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.config, args.upstream, args.model)]
    _, layers = inputs(*paths)
    args.output.mkdir(mode=0o700)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    directory = ROOT / 'build'
    directory.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as directory:
        tmp = Path(directory)
        build(tmp)
        command = [sys.executable, Path(__file__).resolve(), '--worker', *paths, tmp]
        supervise(command, args.output / 'guard.json')
        result = json.loads((tmp / 'result.json').read_text())
        validate(result, layers)
        with (args.output / 'parity.json').open('x') as out:
            json.dump(result, out, indent=2)
        print(result)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(*map(Path, sys.argv[2:]))
    else:
        main()
