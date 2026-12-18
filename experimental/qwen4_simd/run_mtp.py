"""One guarded 64 + 128 raw-ID request with the native MTP verifier."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import struct
from threading import Event
import time

from build_mtp import ARM, TOKENIZER, inputs
from build_port import inventory, digest
from run_port import add_router_option, guard, validate_router, wait_for_native_memory

FLAGS = dict(NATIVE_QWEN4_LM5_T1='1', Q4_NEON='1', Q4_RECORD_EARLY='1',
             Q4_HC3='1', Q4_BANK24='1', Q4_DRAFT_ROWS='248320', Q4_POOL='1',
             Q4_CHAIN_SHARED='1', Q4_RANKED='1', Q4_TILE3='1', Q4_DIRECT3='1',
             Q4_GEMM='1', Q4_WARM='1')
WEIGHTS = {
    'layer_00_packed.safetensors': '0470f9ecc3919cdf497f8d7cc7ba1826156dfcbe5c0fabba311bcaf6be07402f',
    'steering.safetensors': '140664bf7611026b71f8c4bde7ebbba1434bc77f3f63f7c9b60eaa6bada3101b',
    'luts.safetensors': '30cf7a89e1ac2c15c87ceae5cdc54e39fb43dfe1e3d65416805b5b78241e0772',
}


def check(root):
    data = json.loads((root/'build.json').read_bytes())
    model = Path(data['model'])
    bundle = root/ARM
    current = inputs()
    # The standalone main is excluded from the MTP dynamic library.
    previous = {**current, 'inputs.json': 'd87cd8a08e8f8291653963b6b0733857ff716966107527ded45e077e79e9a51d'}
    if (data['inputs'] not in (current, previous) or digest(model/'tokenizer.json') != TOKENIZER
            or digest(root/'stream') != data['stream']
            or inventory(bundle) != data['variants'][ARM]['files']):
        raise ValueError('Changed MTP recipe, tokenizer or executable')
    return model, bundle


def prompt_ids(raw):
    if len(raw) != 64*4:
        raise ValueError('Expected 64 little-endian uint32 token IDs')
    ids = list(struct.unpack('<64I', raw))
    if max(ids) >= 248320:
        raise ValueError('Out-of-range Qwen4 token ID')
    return ids


def receive(reply, start):
    if reply.status != 200:
        raise RuntimeError('Worker refused the request')
    ids, times, events = [], [], []
    final = None
    for line in reply:
        if not line.startswith(b'data: '):
            continue
        event = json.loads(line[6:])
        now = time.perf_counter()
        if final is not None:
            raise ValueError('Event after end of response')
        events.append(event)
        if event.get('stop') is True:
            final = event['timings']
            continue
        token, = event['tokens']
        if type(token) is not int or not 0 <= token < 248320 or token in (248044, 248046):
            raise ValueError('Invalid token or early EOS in fixed-length benchmark')
        ids.append(token)
        times.append(now)
    wall = time.perf_counter() - start
    if (len(ids) != 128 or not final or times[-1] <= times[0]
            or [final[k] for k in ('prompt_n','cache_n','predicted_n','feedback_n')] != [64,0,128,127]):
        raise ValueError('Incomplete MTP request or prompt reuse')
    decode = times[-1]-times[0]
    return dict(output_ids=ids, raw_events=events, engine_timings=final,
                timed_decode_forwards=127, client_ttft_seconds=times[0]-start,
                client_request_seconds=wall, client_decode_seconds=decode,
                client_decode_tps=127/decode, quality_qualified=False)


def client(port_file, prompt, done):
    deadline = time.monotonic()+120
    while time.monotonic() < deadline and not done.wait(.02):
        if port_file.is_file() and (text := port_file.read_text()).endswith('\n'):
            port = int(text)
            if not 0 < port < 65536:
                raise ValueError('Invalid worker port')
            break
    else:
        raise RuntimeError('Worker failed to open loopback port')
    body = json.dumps(dict(prompt=prompt, n_predict=128, temperature=0, seed=0,
        ignore_eos=False, cache_prompt=False, stream=True, return_tokens=True,
        repeat_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0))
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=120)
    try:
        start = time.perf_counter()
        connection.request('POST', '/completion', body, {'Content-Type':'application/json'})
        with connection.getresponse() as reply:
            return dict(prompt_ids=prompt, **receive(reply,start))
    finally:
        connection.close()


def run(root, weights, prompt, out, router_mode='stock'):
    import hashlib
    validate_router(router_mode)
    raw = prompt.read_bytes()
    ids = prompt_ids(raw)
    model, bundle = check(root)
    for name, expected in WEIGHTS.items():
        p = weights/name
        h = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        if p.is_symlink() or h.hexdigest() != expected:
            raise ValueError('Unexpected MTP companion file '+name)
    os.environ.pop('Q4_VERIFY_ROWS', None)
    os.environ.update(FLAGS)
    wait_for_native_memory()
    out.mkdir(mode=0o700, parents=True)
    (out/'prompt.bin').write_bytes(raw)
    port, logits = out/'port', out/'first_logits.bin'
    lib = bundle/'libqwen4_native.dylib'
    done = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client,port,ids,done)
        with (out/'worker.log').open('xb') as log:
            saved = os.dup(2)
            try:
                os.dup2(log.fileno(),2)
                guard.supervise([root/'stream',lib,digest(lib),model,bundle/'shaders',weights,
                                 port,logits,router_mode], out/'guard.json')
            finally:
                os.dup2(saved,2)
                os.close(saved)
                done.set()
        result = pending.result()
    check(root)
    lines = (out/'worker.log').read_text().splitlines()
    if [line for line in lines if line.startswith('q4router ')] != [f'q4router {router_mode}']:
        raise ValueError('Worker router mode mismatch')
    counts, = [l.split()[1:] for l in lines if l.startswith('q4served ')]
    rounds, accepted, offered = map(int,counts)
    if (rounds+accepted != 127 or not 0 <= accepted <= offered <= 2*rounds
            or logits.stat().st_size != 248320*4 or 'q4scalar 8 1318912' not in lines
            or sum(l.startswith('q4warm ') for l in lines) != 64
            or sum(l.startswith('q4bulk n=63 ') for l in lines) != 1):
        raise ValueError('Invalid verifier counters or incomplete first row')
    result.update(router_mode=router_mode, rounds=rounds, accepted=accepted, offered=offered)
    with (out/'result.json').open('x') as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print({k:v for k,v in result.items() if k.startswith('client_') or k in ('router_mode','accepted','offered')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build','weights','prompt','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--gpu', action='store_true', required=True)
    add_router_option(parser)
    args = parser.parse_args()
    run(args.build.resolve(strict=True), args.weights.resolve(strict=True),
        args.prompt.resolve(strict=True), args.out.resolve(), args.router_mode)
