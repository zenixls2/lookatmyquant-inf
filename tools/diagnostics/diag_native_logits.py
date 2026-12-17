"""Capture teacher-forced native or Unsloth logits for a fixed Qwen4 window."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = Path.home() / 'kv-cache-validation'
MODEL = ROOT / 'models/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB'
VOCAB = 248320
UPSTREAM = Path.home() / 'qwen4-upstream-review'
LAB = ROOT.parent / 'kv-cache-lab'


def inputs():
    ref = json.loads((ART / 'qwen4-lm5-t1-abba-v1/candidate0.json').read_text())
    return np.asarray(ref['prompt_ids'], dtype=np.int32), np.asarray(ref['output_ids'], dtype=np.uint32)


def native(path):
    prompt, expected = inputs()
    lib = C.CDLL(str(ROOT / 'build/qwen4/libqwen4_native.dylib'))
    lib.native_qwen4_model_open.argtypes = [C.c_char_p, C.c_char_p, C.c_uint]
    lib.native_qwen4_model_open.restype = C.c_void_p
    lib.native_qwen4_model_step.argtypes = [C.c_void_p, C.c_uint, C.c_uint32,
                                            C.POINTER(C.c_uint32), C.c_void_p]
    lib.native_qwen4_model_step.restype = C.c_int
    lib.native_qwen4_model_close.argtypes = [C.c_void_p]
    lib.native_qwen4_model_close.restype = C.c_int
    model = lib.native_qwen4_model_open(
        str(MODEL).encode(), str(ROOT / 'build/qwen4/shaders').encode(), 80)
    if not model:
        raise RuntimeError('Native model open failed')
    rows = np.empty((16, VOCAB), dtype=np.float32)
    try:
        for pos in range(79):
            token = int(prompt[pos]) if pos < 64 else int(expected[pos - 64])
            pick = C.c_uint32(VOCAB)
            dest = rows[pos - 63].ctypes.data if 63 <= pos <= 78 else None
            if not lib.native_qwen4_model_step(model, pos, token, C.byref(pick), dest):
                raise RuntimeError(f'Native step failed at position {pos}')
            if pick.value >= VOCAB:
                raise ValueError(f'Invalid token at position {pos}')
        np.save(path, rows, allow_pickle=False)
    finally:
        if not lib.native_qwen4_model_close(model):
            raise RuntimeError('Native model drain failed')


def reference(path):
    prompt, expected = inputs()
    plan = json.loads((ART / 'qwen4-unsloth-lmstudio-quality-raw/plan.json').read_text())
    lib = C.CDLL(str(ART / 'qwen4-quality-reference-src-59b7165.dylib'))
    lib.reference_open.argtypes = [C.c_char_p]
    lib.reference_open.restype = C.c_void_p
    lib.reference_step.argtypes = [C.c_void_p, C.c_int]
    lib.reference_step.restype = C.POINTER(C.c_float)
    lib.reference_close.restype = None
    if not lib.reference_open(plan['server_command'][2].encode()):
        raise RuntimeError('Unsloth reference load failed')
    rows = np.empty((16, VOCAB), dtype=np.float32)
    try:
        sequence = np.concatenate((prompt, expected[:15])).astype(np.int32, copy=False)
        for index in range(16):
            feed = sequence[:64] if index == 0 else sequence[63 + index:64 + index]
            ptr = lib.reference_step(feed.ctypes.data, int(feed.size))
            if not ptr:
                raise RuntimeError(f'Reference step failed at output {index}')
            rows[index] = np.ctypeslib.as_array(ptr, shape=(VOCAB,))
            if not np.isfinite(rows[index]).all():
                raise ValueError(f'Invalid logits at output {index}')
        np.save(path, rows, allow_pickle=False)
    finally:
        lib.reference_close()


def mlx_baseline(path):
    ref = json.loads((ART / 'qwen4-lm5-t1-abba-v1/candidate0.json').read_text())
    sys.path[0:0] = [str(LAB), str(UPSTREAM)]
    import mlx.core as mx
    from runtime_mlx.qwen4.model import load_qwen4
    from bench_qwen4_native_decode import NativeCold
    from qwen4_resident_experts import enable as enable_resident
    from qwen4_hot_reuse import enable as enable_hot
    from qwen4_lm5_t1 import enable as enable_lm5
    mx.set_memory_limit(8 << 30)
    mx.set_cache_limit(64 << 20)
    model, tokenizer = load_qwen4(str(MODEL), router_mode='stock')
    native = None
    try:
        text = ('Explain how photosynthesis works, including the light-dependent reactions, carbon fixation, '
                'and examples of plant adaptations. Provide a detailed scientific explanation with clear '
                'definitions and practical examples. ')
        prompt = tokenizer.encode(text * 4, add_special_tokens=False)[:64]
        if prompt != ref['prompt_ids']:
            raise ValueError('Prompt IDs differ from candidate0')
        cache = model.make_cache(max_seq=80)
        logits, hidden = model.prefill(prompt, cache)
        pick = mx.argmax(logits[0, -1])
        mx.eval(pick, hidden)
        generated = [int(pick.item())]
        rows = [np.asarray(logits[0, -1], dtype=np.float32)]
        if generated[0] != ref['output_ids'][0]:
            raise ValueError('Prefill pick differs from candidate0')
        for store in {layer.mlp.cold_store for layer in model.layers}:
            with store._lock:
                store._cache.clear()
                store.cur_bytes = 0
        native = NativeCold(model, MODEL, ART / 'qwen4-shared-slab/bridge.dylib',
                            256 << 20, 8, shared_slab=True,
                            overlap_shared=True, overlap_hot=True)
        enable_resident(model, MODEL, 2 << 30)
        enable_hot(model)
        counts = enable_lm5(model)
        for index in range(1, 16):
            step = np.array([[generated[-1]]], dtype=np.int64)
            logits, hidden = model(mx.array(step, dtype=mx.int32), cache=cache,
                                   return_hidden=True, ids_np=step)
            pick = mx.argmax(logits[0, -1])
            mx.eval(logits, hidden, pick)
            generated.append(int(pick.item()))
            rows.append(np.asarray(logits[0, -1], dtype=np.float32))
        if generated != ref['output_ids'][:16] or set(counts.values()) != {15}:
            raise ValueError('MLX/native decode differs from candidate0')
        np.save(path, np.stack(rows), allow_pickle=False)
    finally:
        mx.synchronize()
        if native:
            native.close()
        model.close()


def diagnostic_screen_report(path):
    source = ROOT / 'results/native-screen-001'
    output_path = source / 'output.json'
    guard_path = source / 'guard.json'
    output = json.loads(output_path.read_text())
    guard = json.loads(guard_path.read_text())
    ref = json.loads((ART / 'qwen4-lm5-t1-abba-v1/candidate0.json').read_text())
    prompt = list(struct.unpack('<64I', (source / 'prompt.bin').read_bytes()))
    expected = ref['output_ids'][:len(output['output_ids'])]
    observed = output['output_ids']
    if (not guard.get('completed') or guard.get('failure') or observed == expected
            or len(prompt) != 64 or len(observed) not in (16, 128)):
        raise ValueError('Screen result is not a completed mismatched guarded run')
    library = ROOT / 'build/qwen4/libqwen4_native.dylib'
    shader_dir = ROOT / 'build/qwen4/shaders'
    shaders = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(shader_dir.glob('*.metal*'))}
    report = dict(reference=str(ART / 'qwen4-lm5-t1-abba-v1/candidate0.json'),
                  prompt_ids=prompt, output_ids=expected, observed_output_ids=observed,
                  parity_dir=str((ROOT / 'results/native-parity-001').absolute()),
                  model=str(MODEL.resolve()), diagnostic_only=True, memory_guard=guard,
                  reduce_tail=output['reduce_tail'], profile_enabled=output['profile_enabled'],
                  library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                  shaders_sha256=shaders,
                  timing_scope='synchronous-in-process-token-availability-not-http',
                  exact_output_match=False,
                  measured_decode_tokens=output['measured_decode_tokens'],
                  decode_seconds=output['decode_seconds'], decode_tps=None,
                  quality_eligible_for_timing=False,
                  screen_output_path=str(output_path.absolute()),
                  screen_output_sha256=hashlib.sha256(output_path.read_bytes()).hexdigest(),
                  screen_guard_path=str(guard_path.absolute()),
                  screen_guard_sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest())
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('side', choices=('native', 'reference', 'mlx-baseline', 'diagnostic-screen'))
    p.add_argument('output', type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    {'native': native, 'reference': reference,
     'mlx-baseline': mlx_baseline,
     'diagnostic-screen': diagnostic_screen_report}[args.side](args.output)


if __name__ == '__main__':
    main()
