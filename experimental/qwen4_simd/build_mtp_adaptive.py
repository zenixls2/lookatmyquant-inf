"""Build the adaptive or eight-position verifier and SDOT predictor from a prompt-tiles export."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import contiguous_experts as contiguous
import build_mtp as mtp
import build_mtp_compact as compact
import build_mtp_packed as packed
import run_mtp_prompt as prompt
from build_port import HERE, digest, inventory

KIT = HERE.parent/'expert_residency'
CACHE_HEADERS = ('residency.h', 'qwen4_profile.h')
ADAPTIVE = HERE/'mtp_adaptive'
SHADERS = {'hc_pair': 'hc_project', 'draft_screen': 'head', 'head_pair': 'head',
           'packet_four': 'project', 'expert_middle': 'rotate'}
HEADERS = ('draft_i8.hpp', 'expert_i8.hpp', 'pair_dot.hpp')


EIGHT_SHADERS = ("decode_0", "decode_1", "decode_2", "decode_3", "decode_4",
                 "project_1", "project_2", "rotate_0", "shared_runtime_0")


OVERLAP_TARGET = ('repair_split.inc', 'anchor_fence.inc', 'embed_neon.inc', 'anchor_pick.h')
OVERLAP_WORKER = ('repair_worker.inc', 'anchor.inc')


def add_overlap(src, component, headers):
    mtp.apply(src, 'mtp_adaptive/overlap/'+component+'.patch')
    for name in headers:
        shutil.copy2(ADAPTIVE/'overlap'/name, src/name)


PLE_FILES = ('target.patch', 'project.metal.in', 'ple_stage.inc', 'ple_tile.inc')


def ple_kernel(width):
    """Expand fixed Metal buffer indices and independent per-row accumulators."""
    if width not in (2, 3, 4):
        raise ValueError('Unsupported PLE projection width')
    template = (ADAPTIVE/'ple/project.metal.in').read_text()
    chunks = template.replace('@width', str(width)).split('@rows\n')
    result = [chunks[0]]
    for chunk in chunks[1:]:
        rows, suffix = chunk.split('@end\n')
        for i in range(width):
            slot = 2 + 3*i
            result.append(rows.replace('@i', str(i)).replace('@rot', str(slot))
                          .replace('@key', str(slot+1)).replace('@value', str(slot+2)))
        result.append(suffix)
    kernel = ''.join(result)
    if '@' in kernel or len(chunks) != 7:
        raise ValueError('Invalid PLE kernel template')
    return kernel


def add_ple_tiles(src):
    mtp.apply(src, 'mtp_adaptive/ple/target.patch')
    for header in ('ple_stage.inc', 'ple_tile.inc'):
        shutil.copy2(ADAPTIVE/'ple'/header, src/header)
    path = src/'native_qwen4_ple_project.m'
    source = path.read_text()
    if source.count('PLE_TILE_SOURCE') != 1:
        raise ValueError('Missing PLE shader marker')
    kernels = '\n' + ''.join(ple_kernel(n) for n in (2, 3, 4))
    path.write_text(source.replace('PLE_TILE_SOURCE', json.dumps(kernels)))


def add_warm_chain(src):
    mtp.apply(src, 'mtp_adaptive/warm/target.patch')
    path = src/'native_qwen4_shared_dense.m'
    source = path.read_text()
    if source.count('RTR3_SOURCE') != 1:
        raise ValueError('Missing grouped RTR3 shader marker')
    kernel = (ADAPTIVE/'warm/rtr3.metal').read_text()
    path.write_text(source.replace('RTR3_SOURCE', json.dumps(kernel)))


def add_temporal(src, gdn_log=False):
    mtp.apply(src, 'mtp_adaptive/temporal/target.patch')
    folder = ADAPTIVE/'temporal'
    body = (folder/'temporal.inc').read_text()
    if body.count('TEMPORAL_SOURCE') != 1:
        raise ValueError('Expected exactly one temporal shader marker')
    kernel = (folder/'temporal.metal').read_text()
    if gdn_log:
        mtp.apply(src, 'mtp_adaptive/temporal/log.patch')
        shutil.copy2(folder/'log.inc', src/'log.inc')
        kernel = kernel.rstrip().removesuffix('#endif') + (folder/'log.metal').read_text() + '\n#endif\n'
        body = (src/'log_bridge.inc').read_text() + body
        for old, new in [
            ('@"temporal_post"}', '@"temporal_post",@"log_step",@"repair_prefix"}'),
            ('for(unsigned i=0;i<4;i++){\n        NSError', 'for(unsigned i=0;i<6;i++){\n        NSError'),
            ('    [e setComputePipelineState:bridge->pass[2]];\n    for(unsigned i=0;i<4;i++)BUF(i,rec[i]);',
             '''    if(!w->warm_loop && getenv("Q4_GDN_LOG")){
        [e setComputePipelineState:bridge->pass[4]];
        BUF(0,rec[3]);BUF(1,rec[0]);
        if(!q4_log_bind(q4_gdn_of(p->cache),s->layer,first,n,cb,e,bridge->pass[5])){
            [e endEncoding];return 0;
        }
    }else{
        [e setComputePipelineState:bridge->pass[2]];
        for(unsigned i=0;i<4;i++)BUF(i,rec[i]);
    }''')]:
            if body.count(old)!=1:
                raise ValueError('Unexpected temporal bridge')
            body = body.replace(old,new)
    (src/'temporal.inc').write_text(body.replace('TEMPORAL_SOURCE', json.dumps(kernel)))


def causal_kernel(shaders, mask):
    """Reuse the batch decoder from the verified 2048-column projection."""
    if mask not in (1024, 2048):
        raise ValueError('Expected LM6 or LM8')
    text = (shaders/f'attn_2048_8192_{mask}.metal').read_text()
    if not text.startswith(f'// qwen4_attn_v1 2048 8192 {mask}'):
        raise ValueError('Unexpected attention projection descriptor')
    start = text.index('inline uint4 q4_unpack(')
    kernel = text[text.rindex('\n#if ', 0, start):]
    if '8192' in kernel or kernel.count('kernel void q4_dense_') != 2:
        raise ValueError('Causal projection requires row-independent loops')
    return kernel


def add_causal(src, bundle):
    mtp.apply(src, 'mtp_adaptive/causal/target.patch')
    shutil.copy2(ADAPTIVE/'causal/causal.inc', src)
    path = src/'native_qwen4_shared_dense.m'
    source = path.read_text()
    for mask in (1024, 2048):
        marker = f'CAUSAL_{mask}'
        if source.count(marker) != 1:
            raise ValueError('Invalid causal projection marker')
        source = source.replace(marker, json.dumps(causal_kernel(bundle/'shaders', mask)))
    path.write_text(source)


def add_prompt_hc8(src):
    mtp.apply(src, 'mtp_adaptive/hc8/target.patch')
    shutil.copy2(ADAPTIVE/'hc8/hc8.inc', src)
    path = src/'native_qwen4_hc_project.m'
    text = path.read_text()
    if text.count('HC_OCT_SOURCE') != 1:
        raise ValueError('Expected a single HC8 shader marker')
    shader = (ADAPTIVE/'hc8/hc8.metal').read_text()
    path.write_text(text.replace('HC_OCT_SOURCE', json.dumps(shader)))


def inputs(eight=False, overlap=False, concurrent=False, moe=False, boundaries=False, ple_tiles=False, warm_chain=False, temporal=False, causal=False, packed_draft=False, prompt_hc8=False, cross_prompt=False, async_history=False, prepare_stage=False, reuse_prompt_experts=False):
    if reuse_prompt_experts and not prepare_stage:
        raise ValueError('Prompt expert reuse requires stage preparation')
    if prepare_stage and not cross_prompt:
        raise ValueError('Verifier stage preparation requires cross-prompt prefill')
    if async_history and not overlap:
        raise ValueError('Asynchronous prompt history requires MTP overlap')
    if cross_prompt and not prompt_hc8:
        raise ValueError('Cross-layer prompt scheduling requires eight-row prompt mixing')
    if prompt_hc8 and not causal:
        raise ValueError('Eight-row prompt HC requires the causal-row verifier')
    if packed_draft and not causal:
        raise ValueError('Packed draft requires the causal-row verifier')
    if causal and not temporal:
        raise ValueError('Grouped causal attention requires temporal GDN')
    if temporal and not warm_chain:
        raise ValueError('Temporal GDN requires the warm-chain variant')
    if warm_chain and not (ple_tiles and overlap):
        raise ValueError('Warm chaining requires tiled PLE and MTP overlap')
    if ple_tiles and not boundaries:
        raise ValueError('Tiled PLE requires grouped boundary layers')
    if boundaries and not moe:
        raise ValueError('Grouped boundary layers require concurrent MoE')
    if moe and not concurrent:
        raise ValueError('Shared expert scheduling uses concurrent projection scratch')
    if concurrent and eight:
        raise ValueError('Concurrent projections require the adaptive verifier')
    if overlap and eight:
        raise ValueError('MTP overlap requires the adaptive three/four-row head')
    files = ['resident/cache.patch', 'resident/target.patch', 'resident/routes.metal', 'resident/encode.inc', 'target.patch', 'predictor.patch', *HEADERS, *(n+'.metal.in' for n in SHADERS)]
    if concurrent:
        files.extend(('concurrent/target.patch', 'concurrent/project.inc'))
    if moe:
        files.extend(('concurrent/moe.patch', 'concurrent/shared.inc', 'concurrent/router.inc'))
    if boundaries:
        files.extend(('concurrent/boundary.patch', 'concurrent/ple_rows.inc'))
    if ple_tiles:
        files.extend('ple/'+name for name in PLE_FILES)
    if warm_chain:
        files.extend(('warm/target.patch', 'warm/rtr3.metal'))
    if temporal:
        files.extend(('temporal/target.patch', 'temporal/temporal.inc', 'temporal/temporal.metal'))
    if causal:
        files.extend(('causal/target.patch', 'causal/causal.inc'))
    if prompt_hc8:
        files.extend(('hc8/target.patch', 'hc8/hc8.inc', 'hc8/hc8.metal'))
    if cross_prompt:
        files.extend(('warm/cross.patch', 'warm/preload.patch'))
    if prepare_stage:
        files.append('warm/stage.patch')
    if reuse_prompt_experts:
        files.extend(('warm/window.patch', 'warm/window.inc', 'warm/window_stage.inc'))
    if async_history:
        files.append('overlap/history.patch')
    if packed_draft:
        files.append('packed_draft/target.patch')
    if overlap:
        files.extend('overlap/'+n for n in (*OVERLAP_TARGET, *OVERLAP_WORKER, 'worker.patch', 'target.patch'))
    if eight:
        files = [n for n in files if not n.startswith("resident/")]
        files.extend(["eight/target.patch", "eight/predictor.patch",
                      *("eight/"+n+".metal.in" for n in EIGHT_SHADERS)])
    return {**packed.inputs(ple_ring=True, rtr4=True, route_event=True, rotation=True, prompt_tiles=True),
            **{'expert_residency/'+n: digest(KIT/n) for n in CACHE_HEADERS},
            **compact.inputs(), 'build_mtp_adaptive.py': digest(Path(__file__)),
            **{'mtp_adaptive/'+n: digest(ADAPTIVE/n) for n in files}}


def scatter_shader():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'packet_four.metal.in'
        shutil.copy2(ADAPTIVE/path.name, path)
        mtp.apply(path.parent, 'mtp_adaptive/scatter.patch')
        return path.read_text()


def target(src, mask, expected, eight=False, scatter=False):
    # Recreate the prompt export inside the temporary build directory.
    src.mkdir()
    mtp.sources(src, mask)
    mtp.apply(src, packed.warm.PATCH)
    packed.warm.add_joint(src, inventory(src))
    mtp.apply(src, packed.PATCH)
    state = packed.add_ring(src, inventory(src))
    packed.add_rtr4(src, state)
    mtp.apply(src, packed.EVENT)
    state = packed.add_rotation(src, inventory(src))
    actual = packed.add_prompt(src, state)
    # The standalone CLI is never linked into the adaptive target. A pinned
    # prompt export from before --mtp may still carry the old main digest.
    main = 'native_qwen4_main.m'
    if expected.get(main) == '5a3899435b823eae7e6f50a22ff1f637ad0491126da0a7093cf8ef0f0affb5b3':
        expected = {**expected, main: actual[main]}
    if actual != expected:
        raise ValueError('Parent sources do not match the prompt-tiles build')
    mtp.apply(src, 'mtp_adaptive/target.patch')
    for name, unit in SHADERS.items():
        path = src/f'native_qwen4_{unit}.m'
        text = path.read_text()
        marker = name.upper()+'_SOURCE'
        if text.count(marker) != 1:
            raise ValueError('Missing adaptive shader marker '+marker)
        shader = (scatter_shader() if scatter and name == 'packet_four'
                  else (ADAPTIVE/(name+'.metal.in')).read_text())
        path.write_text(text.replace(marker, json.dumps(shader)))
    if eight:
        mtp.apply(src, 'mtp_adaptive/eight/target.patch')
        for name in EIGHT_SHADERS:
            path = src/('native_qwen4_'+name.rsplit('_', 1)[0]+'.m')
            marker = 'EIGHT_'+name.upper()+'_SOURCE'
            text = path.read_text()
            if text.count(marker) != 1:
                raise ValueError('Missing eight-position shader '+marker)
            shader = (ADAPTIVE/'eight'/(name+'.metal.in')).read_text()
            path.write_text(text.replace(marker, json.dumps(shader)))
        return inventory(src)
    mtp.apply(src, 'mtp_adaptive/resident/cache.patch')
    mtp.apply(src, 'mtp_adaptive/resident/target.patch')
    resident = ADAPTIVE/'resident'
    decoder = src/'native_qwen4_decode.m'
    text = decoder.read_text()
    encode = (resident/'encode.inc').read_text()
    if text.count('RESIDENT_ENCODE_SOURCE') != 1 or encode.count('RESIDENT_ROUTES_SOURCE') != 1:
        raise ValueError('Missing resident router marker')
    encode = encode.replace('RESIDENT_ROUTES_SOURCE', json.dumps((resident/'routes.metal').read_text()))
    decoder.write_text(text.replace('RESIDENT_ENCODE_SOURCE', encode))
    changed = {'conv.inc', 'ring.inc', 'undo.h', 'plan.h'}
    changed.update('native_qwen4_'+s for s in ('attn_block.c', 'cold.c', 'cold.h', 'decode.m',
        'hc_mix.m', 'hc_project.m', 'head.m', 'model.m', 'ple_conv.m', 'ple_runtime.m',
        'project.m', 'rotate.m', 'stage.m', 'vocab.m'))
    changed.add('native_qwen4_route_layout.c')
    packed.require_delta(expected, inventory(src), changed)
    for header in CACHE_HEADERS:
        shutil.copy2(KIT/header, src/header)
    return inventory(src)


DF = ADAPTIVE/'dflash'


def draft_inputs(recipe, enabled, scatter=False, ranked=False, output_grid=False):
    if output_grid:
        recipe = {**recipe, 'mtp_adaptive/warm/output.patch': digest(ADAPTIVE/'warm/output.patch')}
    if ranked:
        recipe = {**recipe, 'mtp_adaptive/warm/ranked.patch': digest(ADAPTIVE/'warm/ranked.patch')}
    if scatter:
        recipe = {**recipe, 'mtp_adaptive/scatter.patch': digest(ADAPTIVE/'scatter.patch')}
    if not enabled:
        return recipe
    names = ('worker.patch', 'target.patch', 'taps.inc', 'live.mm', 'block.hpp',
             'kv.hpp', 'selector_lm8.hpp', 'block.metal', 'draft.metal', 'kv.metal', 'pack.metal')
    return {**recipe, **{'mtp_adaptive/dflash/'+name: digest(DF/name) for name in names}}


def draft_object(src, work):
    mtp.apply(src, 'mtp_adaptive/dflash/target.patch')
    shutil.copy2(DF/'taps.inc', src/'taps.inc')
    obj = work/'draft.o'
    subprocess.run(['xcrun', 'clang++', '-std=c++17', '-O3', '-fobjc-arc',
                    '-DACCELERATE_NEW_LAPACK', '-I', src, '-c', DF/'live.mm', '-o', obj], check=True)
    return [obj, '-lc++', '-framework', 'Accelerate']


def worker(work, model, log, eight=False, overlap=False, async_history=False, dflash=False, audit=False):
    src = work/'worker'
    compact.prepare(src)
    mtp.apply(src, 'mtp_adaptive/predictor.patch')
    for name in HEADERS:
        shutil.copy2(ADAPTIVE/name, src/name)
    if eight:
        mtp.apply(src, 'mtp_adaptive/eight/predictor.patch')
    if overlap:
        add_overlap(src, 'worker', OVERLAP_WORKER)
    if async_history:
        mtp.apply(src, 'mtp_adaptive/overlap/history.patch')
    if dflash:
        mtp.apply(src, "mtp_adaptive/dflash/worker.patch")
    if audit:
        mtp.apply(src, 'mtp_logits.patch')
    previous = mtp.MTP
    try:
        mtp.MTP = src
        return mtp.compile_worker(work, model, log)
    finally:
        mtp.MTP = previous


def previous_windows(recipe):
    """Pin both files used by the original 32-slot-only handoff."""
    if 'mtp_adaptive/warm/window.patch' not in recipe:
        return recipe
    return {**recipe,
            'mtp_adaptive/warm/window.patch': 'f2acab87cffad3931662114f184c787aa671f5c4c5d3b1d46521cb43566f22f4',
            'mtp_adaptive/warm/window.inc': 'fb77978e6a28f895a7e10ecb370f2fb8e395f2be549b4e6f9bf6d46316e20a57'}


def compatible_inputs(eight=False, overlap=False, concurrent=False, moe=False, boundaries=False, ple_tiles=False, warm_chain=False, temporal=False, causal=False, packed_draft=False, prompt_hc8=False, cross_prompt=False, async_history=False, prepare_stage=False, reuse_prompt_experts=False):
    current = inputs(eight, overlap, concurrent, moe, boundaries, ple_tiles, warm_chain, temporal, causal, packed_draft, prompt_hc8, cross_prompt, async_history, prepare_stage, reuse_prompt_experts)
    previous_builder = {**current, 'build_mtp_adaptive.py': 'cf5d00d3d99ced2262c44605d406b380314ec2f6052854592643b0be433aca8b'}
    if reuse_prompt_experts:
        return [current, previous_windows(previous_builder)]
    stage_recipe = {**current, 'build_mtp_adaptive.py': '639e7bb6020eff10a8ac27b1f087c2439c87d6aac73dd336d1f498a81af82d43'}
    if prepare_stage:
        return [current, previous_builder, stage_recipe]
    recipes = [current, previous_builder, stage_recipe, {**current, 'build_mtp_adaptive.py': 'f9b88c7afa190ddd3e54c7a1126521e29d7e0ac33f2983aa203c4e154bcb09a2'}]
    # The previous cross-prompt exports loaded layers on first verification.
    previous = current.copy()
    previous.pop('mtp_adaptive/warm/preload.patch', None)
    recipes.append({**previous, 'build_mtp_adaptive.py': 'c5d05d977d108c4fa52cf3eb24c6a822306c789450e5e3a9dc4e06fbf71e8257'})
    if async_history:
        return recipes
    recipes.append({**previous, 'build_mtp_adaptive.py': 'ac53f5eb058583b8a56dab3dd359fe268f1b113d9babbd52abde4695d25bc147'})
    if cross_prompt:
        return recipes
    recipes.append({**current, 'build_mtp_adaptive.py': 'b49cc5a5b666c619f46c5763914ef587a0098dc060575c52f17ba156b6d78191'})
    if prompt_hc8:
        return recipes
    recipes.append({**current, 'build_mtp_adaptive.py': '0671cbd4466a26f7ee65a00a126b152eb3f4adc57e9f804b89327e927d88e4d8'})
    if packed_draft:
        return recipes
    recipes.append({**current, 'build_mtp_adaptive.py': 'f3fdf7aff0e64a565f1ab2a0454dc5e8a933fd9164cee2c62083e9276c0437d5'})
    if causal:
        return recipes
    recipes.append({**current, 'build_mtp_adaptive.py': '0868841f02abf3b19d2dc815a66245001249a4549f601bab4c0ba57964fb460c'})
    if temporal:
        return recipes
    recipes.append({**current, 'build_mtp_adaptive.py': '3c126af18c0da5d247b6c67d9798eadc2f64da49527d52cc7e2c2311ec645e75'})
    if warm_chain:
        return recipes
    recipes.append({**current, 'build_mtp_adaptive.py': '0fb1d967356fa3ee8b05df3345a84f1be5d2af37d69f587f99de6fe8e583d799'})
    if ple_tiles:
        return recipes
    recipes.append({**current, 'build_mtp_adaptive.py': 'cefa8015f7d53230556c11eb39bf6e4a80e4c40742c2d33d4d9431afd9567ca2'})
    if boundaries:
        return recipes
    # The previous builder emitted the same variants without the boundary option.
    recipes.append({**current, 'build_mtp_adaptive.py': '8fffbc5d534793000a365ea2b11ec816481fc981dd177d5c11c908f12cc1aa8b'})
    if moe:
        return recipes
    recipes.append({**current, 'build_mtp_adaptive.py': 'a50df6013cb5484906c324ba0f54c90e7d43eb429e454ad9de05c8ee915a0ce2'})
    if not concurrent:
        # Earlier adaptive exports do not include the projection patch.
        recipes.append({**current, 'build_mtp_adaptive.py': 'e113195234fac5bd39e6a4395c9a5506e81dca44962b702e6ce8f7a2e66b9591'})
        if not overlap:
            recipes.append({**current, 'build_mtp_adaptive.py': '279961e865cab9f2ff46339ca1b65b16dfc38651245be2262f27bf0008b5330a'})
    return recipes


PRESSURE_FILES = ('read_pressure.h', 'read_pressure.patch', 'expand_pressure.patch',
                  'down_pressure.patch', 'prefill_pressure.patch', 'grant_trace.patch')


def pressure_inputs(recipe, fused_mid=False, audit=False, gdn_log=False):
    files = {'mtp_adaptive/warm/'+name: digest(ADAPTIVE/'warm'/name)
             for name in PRESSURE_FILES}
    if fused_mid:
        files['mtp_fused_mid.patch'] = digest(ADAPTIVE.parent/'mtp_fused_mid.patch')
    if audit:
        files['mtp_logits.patch'] = digest(ADAPTIVE.parent/'mtp_logits.patch')
    if gdn_log:
        for name in ('log.inc','log.metal','log.patch'):
            files['mtp_adaptive/temporal/'+name] = digest(ADAPTIVE/'temporal'/name)
    return {**recipe, **files}


def cascade_inputs(recipe):
    return {**recipe, **{'mtp_adaptive/cascade/'+name: digest(ADAPTIVE/'cascade'/name)
                         for name in ('head.patch', 'dispatch.inc', 'screen.metal.in')}}


def validate_cascade(enabled, pressure):
    if type(enabled) is not bool or (enabled and pressure is not True):
        raise ValueError('Draft cascade requires the pressure overlap recipe')


def install_cascade(src):
    folder = ADAPTIVE/'cascade'
    mtp.apply(src, 'mtp_adaptive/cascade/head.patch')
    head = src/'native_qwen4_head.m'
    text = head.read_text()
    if text.count('@Q4_CASCADE_SHADER') != 1:
        raise ValueError('Missing or ambiguous draft shader insertion point')
    shader = (folder/'screen.metal.in').read_text()
    head.write_text(text.replace('@Q4_CASCADE_SHADER', '@'+json.dumps(chr(10)+shader)))
    shutil.copy2(folder/'dispatch.inc', src/'draft_cascade.inc')


def validate_pressure(enabled, ranked, grid, packed_draft, async_history, dflash):
    if type(enabled) is not bool or (enabled and
            (not (ranked and grid and packed_draft and async_history) or dflash)):
        raise ValueError('Read overlap requires ranked output grids, packed MTP and async history')


def check(root):
    model, bundle = packed.check(root, joint=True)
    doc = json.loads((root/'build.json').read_bytes())
    overlap = doc.get('mtp_overlap', False)
    concurrent = doc.get('concurrent_projections', False)
    moe = doc.get('concurrent_moe', False)
    boundaries = doc.get('grouped_boundaries', False)
    ple_tiles = doc.get('ple_tiles', False)
    warm_chain = doc.get('warm_chain', False)
    temporal = doc.get('temporal_gdn', False)
    causal = doc.get('causal_rows', False)
    packed_draft = doc.get('packed_draft', False)
    prompt_hc8 = doc.get('prompt_hc8', False)
    cross_prompt = doc.get('cross_prompt', False)
    reuse_prompt_experts = doc.get('reuse_prompt_experts', False)
    prepare_stage = doc.get('prepare_stage', False)
    async_history = doc.get('async_history', False)
    eight = doc.get('eight', False)
    if any(type(v) is not bool for v in (overlap, concurrent, moe, boundaries, ple_tiles, warm_chain, temporal, causal, packed_draft, prompt_hc8, cross_prompt, async_history, prepare_stage, reuse_prompt_experts, eight)) or (eight and (overlap or concurrent)):
        raise ValueError('Invalid adaptive configuration')
    recipes = compatible_inputs(eight, overlap, concurrent, moe, boundaries, ple_tiles, warm_chain, temporal, causal, packed_draft, prompt_hc8, cross_prompt, async_history, prepare_stage, reuse_prompt_experts)
    dflash = doc.get('dflash2', False)
    if type(dflash) is not bool or (dflash and not (prepare_stage and async_history and overlap)):
        raise ValueError('Invalid concurrent DFlash2 configuration')
    scatter = doc.get('scatter_rows', False)
    if type(scatter) is not bool or (scatter and not prepare_stage):
        raise ValueError('Invalid routed reduce-scatter configuration')
    ranked = doc.get('ranked_experts', False)
    if type(ranked) is not bool or (ranked and (eight or not reuse_prompt_experts)):
        raise ValueError('Invalid ranked expert cache configuration')
    output_grid = doc.get('output_grid', False)
    validate_grid(output_grid, eight, reuse_prompt_experts, scatter)
    if dflash or scatter or ranked or output_grid:
        recipes = [draft_inputs(recipes[0], dflash, scatter, ranked, output_grid)]
    pressure = doc.get('pressure_overlap', False)
    fused_mid = doc.get('mtp_fused_mid', False)
    audit = doc.get('audit_logits', False)
    gdn_log = doc.get('gdn_log', False)
    if type(gdn_log) is not bool or (gdn_log and not (pressure and temporal)):
        raise ValueError('GDN log requires temporal pressure build')
    if type(audit) is not bool or (audit and not fused_mid):
        raise ValueError('Expected fused middle comparison build for logits audit')
    if type(fused_mid) is not bool or (fused_mid and not pressure):
        raise ValueError('Fused middle requires pressure overlap')
    validate_pressure(pressure, ranked, output_grid, packed_draft, async_history, dflash)
    if pressure:
        recipes = [pressure_inputs(recipes[0], fused_mid, audit, gdn_log)]
    else:
        # Exact builder used by the ranked grid before pressure scheduling.
        recipes.append({**recipes[0], 'build_mtp_adaptive.py':
                        '8027f50b15518a742a639f401b40ee21e2bc2b70f71df569ae5361b64dc09027'})
    cascade = doc.get('draft_cascade', False)
    validate_cascade(cascade, pressure)
    if cascade:
        recipes = [cascade_inputs(recipes[0])]
    else:
        recipes.append({**recipes[0], 'build_mtp_adaptive.py':
                        '379f23b8d2b7078c9cacb0c0518214cb6b84ea1f5bf4577fbcc27861d031dc6e'})
    coalesced = doc.get('contiguous_experts', False)
    contiguous.validate(coalesced, pressure)
    if coalesced:
        recipes = [contiguous.inputs(recipes[0])]
        contiguous.check(root, doc.get('expert_pack'), doc['variants'][mtp.ARM]['sources'])
    else:
        if 'expert_pack' in doc:
            raise ValueError('Unexpected expert pack')
        recipes.append({**recipes[0], 'build_mtp_adaptive.py':
                        '9c1fa1152f85b8b54a4bc324c71c6853827e7e3a7ffdb7ba4055a8f32a974fce'})
    recipes.append({**recipes[0], 'build_mtp_adaptive.py':
                    '3d73c77792f4e7c7c3e46cd80fc49b419408ff63a45ee429da19625d0fe59376'})
    prior_log = {**recipes[0], 'build_mtp_adaptive.py':
                 'e4fb0260aef3caa290a3b0eae2c2563e3aece29ed5b219857dee22af0ca795fc'}
    if gdn_log:
        prior_log.update({
            'mtp_adaptive/temporal/log.inc': '159246271090c0a22a363dbde7493d63543db75ccd00b9771ae9365898e90628',
            'mtp_adaptive/temporal/log.metal': '676bd1e6ff9adb742f9f1e25cbaabb79ebff875758225537f63cc7195d40ccde',
            'mtp_adaptive/temporal/log.patch': 'b4d7663d3733c4c2ad79831c045628271bb723c4e5346a9f61c92738f0ec0f94'})
    recipes.append(prior_log)
    if not gdn_log:
        recipes.append({**recipes[0], 'build_mtp_adaptive.py':
                        'ec8d22c75d71434f8f79533fe94d19282f2dbc87c48c0f292529bc6b55839910'})
    if not audit:
        recipes.append({**recipes[0], 'build_mtp_adaptive.py':
                        '4581f761c4c22cad768e466d42d79c76ec81118ddd9f2a5e7d2e13bbf00fd23a'})
    if not fused_mid:
        recipes.append({**recipes[0], 'build_mtp_adaptive.py':
                        '960199373eaeded4c32b7b2b4a67681d293a6b91b81a2ee02b4f528c4ec09f16'})
    if not output_grid:
        recipes.append({**recipes[0], 'build_mtp_adaptive.py': 'f25e0b81d5e5a0587f05773567138edb96f21922478339fa7226f255855bb96b'})
    if not ranked and not output_grid:
        recipes.append({**recipes[0], 'build_mtp_adaptive.py': '67c64f788c5a0d78987996ffee4168f72c5a623673a2b2d3ac6bd67c39366989'})
        prior = previous_windows(recipes[0])
        recipes.append({**prior, 'build_mtp_adaptive.py':
                        '1800de71db4ee34b1ffec16381946966ea1da47aadd8f8ad2ab168d6d8cac740'})
        if not scatter:
            # Last builder before the optional shader.
            recipes.append({**prior, 'build_mtp_adaptive.py':
                            '820dbceb200b829071f2b8c9d858bb7763141912304b5d49af19425fb35eb901'})
    if eight or overlap or concurrent:
        if (doc.get('adaptive') is not True or doc.get('verify_slots_per_layer') != (64 if eight else 32) or
                doc.get('packed_inputs') not in recipes or doc.get('prompt_tiles') is not True):
            raise ValueError('Expected the matching adaptive variant')
        return model, bundle
    current = recipes[0]
    previous = {**current, 'build_mtp_adaptive.py': '39c6cfda9d96c30f8ca9e737864c09edb2c60a1317669d383d385cc4ce7e0d5c'}
    # Earlier non-resident exports remain usable with their exact recipe.
    legacy = {k: v for k, v in current.items() if not k.startswith(('mtp_adaptive/resident/', 'expert_residency/'))}
    legacy['build_mtp_adaptive.py'] = '2c5cad6ab7f55729ec0717a3451e4d893fc6598e31e8b3e799dc4dcd7e724703'
    first_resident = {**legacy,
        'build_mtp_adaptive.py': '61e7e0e4438809f326e0d9c068cd9285c08a6cdf478f7581351a3ad5c808ea68',
        'mtp_adaptive/resident/encode.inc': '86f057d71931af3693c35fdaa1bd80fa9e166ea9891a36acd5493cbd8cd9c395',
        'mtp_adaptive/resident/routes.metal': '2c3f994d13c8dc159785d3f338125abfc1accdfe043daaa4f97e38992be61c7a',
        'mtp_adaptive/resident/target.patch': '564424be3a52dcae817a75e6f5e21c516323d113fe16f0973cac352bdb3ef876'}
    if (doc.get('adaptive') is not True or doc.get('verify_slots_per_layer') != 32 or
            doc.get('packed_inputs') not in (*recipes, legacy, first_resident, previous) or doc.get('prompt_tiles') is not True):
        raise ValueError('Expected the matching adaptive export')
    return model, bundle


def validate_grid(enabled, eight, reuse, scatter):
    if type(enabled) is not bool or (enabled and (eight or not reuse or scatter)):
        raise ValueError('Output grid requires adaptive prompt expert reuse without scatter rows')


def build(base, out, eight=False, overlap=False, concurrent=False, moe=False, boundaries=False, ple_tiles=False, warm_chain=False, temporal=False, causal=False, packed_draft=False, prompt_hc8=False, cross_prompt=False, async_history=False, prepare_stage=False, reuse_prompt_experts=False, *, dflash=False, scatter=False, ranked=False, output_grid=False, pressure=False, cascade=False, coalesced=False, fused_mid=False, audit=False, gdn_log=False):
    if gdn_log and (not temporal or not pressure or eight or dflash):
        raise ValueError('GDN log requires four-slot temporal pressure MTP')
    if audit and not fused_mid:
        raise ValueError('Expected fused middle comparison build for logits audit')
    if fused_mid and not pressure:
        raise ValueError('Fused middle requires pressure overlap')
    contiguous.validate(coalesced, pressure)
    validate_cascade(cascade, pressure)
    validate_pressure(pressure, ranked, output_grid, packed_draft, async_history, dflash)
    validate_grid(output_grid, eight, reuse_prompt_experts, scatter)
    if ranked and (eight or not reuse_prompt_experts):
        raise ValueError('Ranked expert caching requires adaptive prompt expert reuse')
    if scatter and not prepare_stage:
        raise ValueError('Routed reduce-scatter requires prepared staging')
    if dflash and not (prepare_stage and async_history and overlap):
        raise ValueError('DFlash2 requires prepared staging and overlapped MTP history')
    if out.exists() or base in out.parents:
        raise ValueError('Use a fresh directory outside the base export')
    original = digest(base/'build.json')
    prompt.check_build(base)
    model, bundle = packed.check(base, joint=True)
    doc = json.loads((base/'build.json').read_bytes())
    if 'compact_inputs' in doc or doc.get('verify_slots_per_layer') != 28:
        raise ValueError('Use the unmodified --prompt-tiles target before compact conversion')
    recipe = draft_inputs(inputs(eight, overlap, concurrent, moe, boundaries, ple_tiles, warm_chain, temporal, causal, packed_draft, prompt_hc8, cross_prompt, async_history, prepare_stage, reuse_prompt_experts), dflash, scatter, ranked, output_grid)
    if pressure:
        recipe = pressure_inputs(recipe, fused_mid, audit, gdn_log)
    if cascade:
        recipe = cascade_inputs(recipe)
    if coalesced:
        recipe = contiguous.inputs(recipe)
    variant = doc['variants'][mtp.ARM]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        src, result = work/'src', work/'export'
        result.mkdir(mode=0o700)
        dest = result/mtp.ARM
        with (result/'build.log').open('x') as log:
            mask = worker(work, model, log, eight, overlap, async_history, dflash, audit)
        if async_history:
            doc['async_history'] = True
        if scatter:
            doc['scatter_rows'] = True
            sources = target(src, mask, variant['sources'], eight, scatter=True)
        else:
            sources = target(src, mask, variant['sources'], eight)
        if concurrent:
            mtp.apply(src, 'mtp_adaptive/concurrent/target.patch')
            shutil.copy2(ADAPTIVE/'concurrent/project.inc', src/'project.inc')
            doc['concurrent_projections'] = True
        if overlap:
            add_overlap(src, 'target', OVERLAP_TARGET)
            doc['mtp_overlap'] = True
        if moe:
            mtp.apply(src, 'mtp_adaptive/concurrent/moe.patch')
            for header in ('shared.inc', 'router.inc'):
                shutil.copy2(ADAPTIVE/'concurrent'/header, src/header)
            doc['concurrent_moe'] = True
        if boundaries:
            mtp.apply(src, 'mtp_adaptive/concurrent/boundary.patch')
            shutil.copy2(ADAPTIVE/'concurrent/ple_rows.inc', src/'ple_rows.inc')
            doc['grouped_boundaries'] = True
        if ple_tiles:
            add_ple_tiles(src)
            doc['ple_tiles'] = True
        if warm_chain:
            add_warm_chain(src)
            doc['warm_chain'] = True
        if temporal:
            add_temporal(src, gdn_log)
            if gdn_log:
                doc['gdn_log'] = True
                doc['first_at_two'] = True
            doc['temporal_gdn'] = True
        if causal:
            add_causal(src, bundle)
            doc['causal_rows'] = True
        if packed_draft:
            mtp.apply(src, 'mtp_adaptive/packed_draft/target.patch')
            doc['packed_draft'] = True
        if prompt_hc8:
            add_prompt_hc8(src)
            doc['prompt_hc8'] = True
        if cross_prompt:
            mtp.apply(src, 'mtp_adaptive/warm/cross.patch')
            mtp.apply(src, 'mtp_adaptive/warm/preload.patch')
            doc['cross_prompt'] = True
        if prepare_stage:
            mtp.apply(src, 'mtp_adaptive/warm/stage.patch')
            doc['prepare_stage'] = True
        if reuse_prompt_experts:
            mtp.apply(src, 'mtp_adaptive/warm/window.patch')
            for header in ('window.inc', 'window_stage.inc'):
                shutil.copy2(ADAPTIVE/'warm'/header, src/header)
            doc['reuse_prompt_experts'] = True
        if ranked:
            mtp.apply(src, 'mtp_adaptive/warm/ranked.patch')
            doc['ranked_experts'] = True
        if output_grid:
            mtp.apply(src, 'mtp_adaptive/warm/output.patch')
            doc['output_grid'] = True
        if pressure:
            shutil.copy2(ADAPTIVE/'warm/read_pressure.h', src/'read_pressure.h')
            for name in PRESSURE_FILES[1:]:
                mtp.apply(src, 'mtp_adaptive/warm/'+name)
            doc['pressure_overlap'] = True
            if fused_mid:
                mtp.apply(src, 'mtp_fused_mid.patch')
                doc['mtp_fused_mid'] = True
                doc['audit_logits'] = audit
        if cascade:
            install_cascade(src)
            doc['draft_cascade'] = True
        if coalesced:
            doc['expert_pack'] = contiguous.install(src, result, model)
            doc['contiguous_experts'] = True
        extra = []
        if dflash:
            extra = draft_object(src, work)
            doc['dflash2'] = True
        if overlap or concurrent:
            sources = inventory(src)
        shutil.copytree(bundle, dest)
        (work/'stream').rename(result/'stream')
        flags = ['-O3', '-fobjc-arc', '-fblocks', '-DNATIVE_QWEN4_LM5_T1=1',
                 '-DNATIVE_QWEN4_T1_REDUCE_TAIL=1', '-DNATIVE_QWEN4_PROFILE=0',
                 '-DNATIVE_QWEN4_DIAGNOSTIC_DUMP=0', '-DNATIVE_QWEN4_FUSE_EXPERT_MID=0',
                 '-DNATIVE_QWEN4_STANDALONE=1', '-DNATIVE_QWEN4_PIPELINE=1', '-DQ4_BANK_SLOTS=9']
        if gdn_log:
            flags.append(f'-DQ4_LOG_AUDIT={int(audit)}')
        units = sorted(f for f in src.glob('native_qwen4_*.[mc]') if f.name != 'native_qwen4_main.m')
        subprocess.run(['xcrun', 'clang', *flags, '-dynamiclib', '-install_name',
                        '@loader_path/'+packed.LIB, *units, *extra, '-framework', 'Foundation',
                        '-framework', 'Metal', '-o', dest/packed.LIB], check=True)
        files = inventory(dest)
        packed.require_delta(variant['files'], files, {packed.LIB})
        prompt.check_build(base)
        current = draft_inputs(inputs(eight, overlap, concurrent, moe, boundaries, ple_tiles, warm_chain, temporal, causal, packed_draft, prompt_hc8, cross_prompt, async_history, prepare_stage, reuse_prompt_experts), dflash, scatter, ranked, output_grid)
        if pressure:
            current = pressure_inputs(current, fused_mid, audit, gdn_log)
        if cascade:
            current = cascade_inputs(current)
        if coalesced:
            current = contiguous.inputs(current)
        if current!=recipe or digest(base/'build.json')!=original or inventory(src)!=sources:
            raise ValueError('Adaptive source changed during compilation')
        variant.update(files=files, sources=sources)
        doc.update(adaptive=True, adaptive_parent=original, packed_inputs=recipe,
                   stream=digest(result/'stream'), eight=eight, verify_slots_per_layer=64 if eight else 32)
        (result/'build.json').write_text(json.dumps(doc, indent=2, sort_keys=True))
        check(result)
        if coalesced:
            contiguous.check(result, doc['expert_pack'], sources, full=True)
        result.rename(out)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--overlap', action='store_true', help='Overlap draft KV repair and the next MTP step with target vocabulary projection')
    variant.add_argument('--eight', action='store_true', help='Separate 64-slot pipelined verifier')
    parser.add_argument('--concurrent-projections', action='store_true',
                        help='Schedule independent attention input rotations and LoRA products concurrently')
    parser.add_argument('--concurrent-moe', action='store_true',
                        help='Enable concurrent projections, shared expert scheduling and grouped routing')
    parser.add_argument('--group-boundaries', action='store_true',
                        help='Group layers 1 and 39, including concurrent MoE and projections')
    parser.add_argument('--tile-ple', action='store_true',
                        help='Share PLE weight decoding across rows and enable grouped boundary layers')
    parser.add_argument('--warm-chain', action='store_true',
                        help='Queue the next prompt group and enable grouped RTR3, tiled PLE and MTP overlap')
    parser.add_argument('--temporal-gdn', action='store_true',
                        help='Group recurrent attention across rows and enable warm chaining')
    parser.add_argument('--causal-rows', action='store_true',
                        help='Group K/V projections and causal query rows and enable temporal GDN')
    parser.add_argument('--packed-draft', action='store_true',
                        help='Start MTP with 65,536 packed ranked rows and enable the causal-row verifier')
    parser.add_argument('--prompt-hc8', action='store_true',
                        help='Share hyperconnection weights across eight prompt rows and enable causal rows')
    parser.add_argument('--cross-prompt', action='store_true',
                        help='Start the next layer during prompt tail work and enable eight-row mixing')
    parser.add_argument('--async-history', action='store_true',
                        help='Build MTP prompt KV on the CPU during the last target prompt step')
    parser.add_argument('--prepare-stage', action='store_true',
                        help='Initialize the streaming verifier buffer on Metal during cross-prompt prefill')
    parser.add_argument('--reuse-prompt-experts', action='store_true',
                        help='Keep prompt experts in standard or wide streaming banks and enable stage preparation')
    parser.add_argument('--output-grid', action='store_true',
                        help='Batch routed output rotations and reductions and enable prompt expert reuse')
    parser.add_argument('--ranked-experts', action='store_true',
                        help='Use router rank and recent reuse for wide expert banks and enable prompt reuse')
    parser.add_argument('--scatter-rows', action='store_true',
                        help='Distribute expert output reductions across SIMD lanes and enable prepared staging')
    parser.add_argument('--audit-logits', action='store_true', help='Diagnostic only: hash each committed FP32 row')
    parser.add_argument('--mtp-fused-mid', action='store_true',
                        help='Include opt-in fused expert middle in the pressure verifier')
    parser.add_argument('--pressure-overlap', action=argparse.BooleanOptionalAction,
                        help='Wide ranked MTP with overlapped expert reads (default when no variant is selected)')
    parser.add_argument('--draft-cascade', action='store_true',
                        help='Screen packed MTP rows on GPU and enable pressure overlap')
    parser.add_argument('--contiguous-experts', action='store_true',
                        help='Pack seven-span experts into a local file and enable pressure overlap')
    parser.add_argument('--gdn-log', action='store_true', help='Include optional terminal checkpoint replay')
    args = parser.parse_args(argv)
    if args.pressure_overlap is None:
        args.pressure_overlap = not any(v for k, v in vars(args).items() if k not in ('base', 'out'))
    elif not args.pressure_overlap and (args.draft_cascade or args.contiguous_experts or
                                        args.audit_logits or args.mtp_fused_mid or args.gdn_log):
        parser.error('Selected variant requires pressure overlap')
    if args.draft_cascade or args.contiguous_experts or args.gdn_log:
        args.pressure_overlap = True
    if args.audit_logits:
        args.mtp_fused_mid = True
    if args.mtp_fused_mid:
        args.pressure_overlap = True
    if args.pressure_overlap:
        args.ranked_experts = args.output_grid = args.async_history = args.packed_draft = True
    if args.ranked_experts or args.output_grid:
        args.reuse_prompt_experts = True
    if args.reuse_prompt_experts or args.scatter_rows:
        args.prepare_stage = True
    if args.prepare_stage:
        args.cross_prompt = True
    if args.async_history:
        args.overlap = True
    if args.cross_prompt:
        args.prompt_hc8 = True
    if args.packed_draft or args.prompt_hc8:
        args.causal_rows = True
    if args.causal_rows:
        args.temporal_gdn = True
    if args.temporal_gdn:
        args.warm_chain = True
    if args.warm_chain:
        args.tile_ple = args.overlap = True
    if args.tile_ple:
        args.group_boundaries = True
    if args.group_boundaries:
        args.concurrent_moe = True
    if args.concurrent_moe:
        args.concurrent_projections = True
    if args.eight and args.concurrent_projections:
        parser.error('--concurrent-projections requires the adaptive verifier')
    return args


if __name__=='__main__':
    args = parse_args()
    build(args.base.resolve(strict=True), args.out.resolve(), args.eight, args.overlap, args.concurrent_projections, args.concurrent_moe,
          args.group_boundaries, args.tile_ple, args.warm_chain, args.temporal_gdn, args.causal_rows, args.packed_draft, args.prompt_hc8, args.cross_prompt, args.async_history, args.prepare_stage, args.reuse_prompt_experts, scatter=args.scatter_rows, ranked=args.ranked_experts, output_grid=args.output_grid, pressure=args.pressure_overlap, cascade=args.draft_cascade, coalesced=args.contiguous_experts, fused_mid=args.mtp_fused_mid, audit=args.audit_logits, gdn_log=args.gdn_log)
