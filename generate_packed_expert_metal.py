"""Generate standalone Metal source from the pinned upstream half-warp kernel.

No import of MLX, no device access. Output is a C header for the native adapter.
"""
import ast
import json
import math
import re
from pathlib import Path
import subprocess
import sys

PIN = '6170110d7f564f2abc825034d6dbb41894206e17'
PARAMS = [(1,4,512), (2,4,512), (3,2,1024), (1,1,4096),
           (2,1,4096), (3,1,4096), (4,1,4096)]


def region_word_layout(shader, copies=1):
    """Allow the region's multi-token paths to read four-row interleaved weights."""
    old = 'const device uint* p = ecodes + (ulong)row * wpr + w0;'
    assert shader.count(old) == copies
    shader = shader.replace(old,
        'const device uint* p = ecodes + (ulong)(row & ~3u) * wpr + 4u*w0 + (row & 3u);')
    shader, count = re.subn(r'p\[(\d+)\]', lambda m: f'p[{4*int(m[1])}]', shader)
    assert count >= 2 * copies
    return shader


def paired_shader(shader):
    """Two independent dot products per half-warp, sharing code/LUT/scale reads."""
    shader = shader.replace('device const uint2 *slot_map', 'device const uint4 *slot_map')
    shader, count = re.subn(r'(const device float\* xs = x \+ \(ulong\)x_row \* (\d+u);)',
        r'\1\n    const device float* xs2 = x + (ulong)slot_map[slot].z * \2;', shader)
    assert count == 1
    shader = shader.replace('float acc[RPS]', 'float2 acc[RPS]')
    shader = shader.replace('acc[r] = 0.0f', 'acc[r] = float2(0.0f)')
    shader, arrays = re.subn(r'float xr\[(8|16)\]', r'float2 xr[\1]', shader)
    assert arrays == 1
    shader, count = re.subn(r'xr\[(\d+)\] = xs\[(.*?)\];',
        r'xr[\1] = float2(xs[\2], xs2[\2]);', shader)
    assert count == (16 if 'float2 xr[16]' in shader else 8)
    shader = shader.replace('float a_val = 0.0f', 'float2 a_val = float2(0.0f)')
    shader = shader.replace('float s = acc[r]', 'float2 s = acc[r]')
    old = 'y[(ulong)slot_map[slot].y + r0 + r] = s * (float)escales[r0 + r];'
    assert shader.count(old) == 1
    shader = shader.replace(old, '''{
            float scale = (float)escales[r0 + r];
            y[(ulong)slot_map[slot].y + r0 + r] = s.x * scale;
            if (slot_map[slot].w != 0xFFFFFFFFu)
                y[(ulong)slot_map[slot].w + r0 + r] = s.y * scale;
        }''')
    return shader


def shared_rows_shader(shader, width):
    """Share each decoded value across independent scalar dot-product chains."""
    assert width in (4, 8)
    shader = shader.replace('device const uint2 *slot_map', 'device const uint *slot_map')
    shader = shader.replace('slot_map[slot].x', f'slot_map[slot * {2*width}u]')
    shader, count = re.subn(r'const device float\* xs = x \+ \(ulong\)x_row \* (\d+u);',
        lambda m: f'const device float* xs[{width}];\n'
                  f'    #pragma unroll\n    for (uint q = 0; q < {width}u; q++) '
                  f'xs[q] = x + (ulong)slot_map[slot * {2*width}u + 2u*q] * {m[1]};', shader)
    assert count == 1
    shader = shader.replace('    const uint x_row = '+f'slot_map[slot * {2*width}u];\n', '')
    shader = shader.replace('float acc[RPS];', f'float acc[RPS][{width}];')
    shader = shader.replace('acc[r] = 0.0f;', f'for (uint q = 0; q < {width}u; q++) acc[r][q] = 0.0f;')
    shader = re.sub(r'float xr\[(8|16)\];', rf'float xr[\1][{width}];', shader)
    shader, count = re.subn(r'xr\[(\d+)\] = xs\[(.*?)\];',
        lambda m: f'for (uint q = 0; q < {width}u; q++) xr[{m[1]}][q] = xs[q][{m[2]}];', shader)
    assert count in (8, 16)
    shader = shader.replace('float a_val = 0.0f;', f'float a_val[{width}] = {{}};')
    def shared_dot(match):
        expression = match[1]
        lut = ''
        if '(float)tg_lut[idx]' in expression:
            lut = 'const float weight = (float)tg_lut[idx];\n              '
            expression = expression.replace('(float)tg_lut[idx]', 'weight')
        expression = re.sub(r'xr\[(\d+)\]', r'xr[\1][q]', expression)
        return (lut + '#pragma unroll\n              '
                f'for (uint q = 0; q < {width}u; q++) a_val[q] += {expression};')
    shader, count = re.subn(r'a_val \+= (.*?);', shared_dot, shader)
    assert count in (2, 4, 8, 16)
    shader = shader.replace('acc[r] += a_val;', f'for (uint q = 0; q < {width}u; q++) acc[r][q] += a_val[q];')
    shader = shader.replace('float s = acc[r];',
        f'const float scale = (float)escales[min(r0 + r, m_rows - 1u)];\n        '
        f'#pragma unroll\n        for (uint q = 0; q < {width}u; q++) {{\n        float s = acc[r][q];')
    old = ('if (hl == 0u && r0 + r < m_rows && slot_map[slot].y != 0xFFFFFFFFu) '
           'y[(ulong)slot_map[slot].y + r0 + r] = s * (float)escales[r0 + r];')
    assert shader.count(old) == 1
    return shader.replace(old, f'''const uint target = slot_map[slot * {2*width}u + 2u*q + 1u];
        if (hl == 0u && r0 + r < m_rows && target != 0xFFFFFFFFu)
            y[(ulong)target + r0 + r] = s * scale;
        }}''')


def adaptive_four_shader(shader):
    """Select scalar, paired or four-row register dots from one compact list."""
    start = shader.index('    const uint x_row')
    end = shader.rindex('\n}\n}')
    scalar = shader[start:end].replace('slot_map[slot]', 'slot_map[4u*slot]')
    pair = paired_shader(shader)
    pair = pair[pair.index('    const uint x_row'):pair.rindex('\n}\n}')]
    # Keep the original vector dot and its reduction, reading two uint2 maps.
    for component, mapping in zip('xyzw', ('map[0].x', 'map[0].y',
                                           'map[1].x', 'map[1].y')):
        pair = pair.replace(f'slot_map[slot].{component}', mapping)
    # Match the paired kernel's vector expression and shuffle tree rather than
    # four scalar loops, which permit different fast-math reassociation.
    quad = pair.replace('float2', 'float4')
    quad, count = re.subn(
        r'(const device float\* xs2 = x \+ \(ulong\)map\[1\]\.x \* (\d+u);)',
        r'\1\n    const device float* xs3 = x + (ulong)map[2].x * \2;'
        r'\n    const device float* xs4 = x + (ulong)map[3].x * \2;', quad)
    assert count == 1
    quad, count = re.subn(r'float4\(xs\[(.*?)\], xs2\[\1\]\)',
                         r'float4(xs[\1], xs2[\1], xs3[\1], xs4[\1])', quad)
    assert count in (8, 16)
    tail = 'y[(ulong)map[1].y + r0 + r] = s.y * scale;'
    assert quad.count(tail) == 1
    quad = quad.replace(tail, tail + '''
            if (map[2].y != 0xFFFFFFFFu)
                y[(ulong)map[2].y + r0 + r] = s.z * scale;
            if (map[3].y != 0xFFFFFFFFu)
                y[(ulong)map[3].y + r0 + r] = s.w * scale;''')
    return (shader[:start] +
            '    const device uint2 *map = slot_map + 4u*slot;\n'
            '    if (!simd_any(map[1].y != 0xFFFFFFFFu)) {\n' + scalar +
            '\n    } else if (!simd_any(map[2].y != 0xFFFFFFFFu)) {\n' + pair +
            '\n    } else {\n' + quad +
            '\n    }' + shader[end:])


def prefetch_rows(shader):
    """Issue two rows' packed-word loads before consuming either row.

    Inspired by Strata gemvu.metal's load-first scheduling (MIT,
    Niko1221 and contributors). Keep each row's FP32 operations unchanged.
    """
    pattern = (r'        #pragma unroll\n'
               r'        for \(uint r = 0; r < RPS; r\+\+\) \{\n'
               r'(            const uint row = .*?)'
               r'(            float(?:2)? a_val = .*?'
               r'            acc\[r\] \+= a_val;\n)'
               r'        \}')

    def schedule(match):
        loads, dot = match.groups()
        words = re.search(r'uint w\[(\d+)\];', loads).group(1)
        loads = loads.replace(f'uint w[{words}];', 'thread uint *w = pending[q];')
        return (
            '        #pragma unroll\n'
            '        for (uint base = 0; base < RPS; base += 2u) {\n'
            f'            uint pending[2][{words}];\n'
            '            #pragma unroll\n'
            '            for (uint q = 0; q < 2u; ++q) {\n'
            '                const uint r = base + q;\n' + loads +
            '            }\n'
            '            #pragma unroll\n'
            '            for (uint q = 0; q < 2u; ++q) {\n'
            '                const uint r = base + q;\n'
            '                thread const uint *w = pending[q];\n' + dot +
            '            }\n'
            '        }')

    result, count = re.subn(pattern, schedule, shader, flags=re.DOTALL)
    assert count == 1
    return result


def rtr1_lane_words(shader):
    """Load one packed word per lane; exchange the shared word in a pair.

    A 16-column RTR1 chunk begins at bit 0 or 16 of a word. The even
    lane needs the shared low word and its successor, while the odd lane
    needs only the low word. For eight-column DN chunks, the first two
    lanes of each four-lane block need the same high word. Normalize
    the eight overlapping states to one register before extracting.
    Keep the original lane/chunk assignment.
    """
    loads = """            uint w[3];
            w[0] = (w0 + 0u < wpr) ? p[0] : 0u;
            w[1] = (w0 + 1u < wpr) ? p[1] : 0u;
            w[2] = 0u;"""
    if 'float xr[8]' in shader:
        new = """            const uint q = hl & 3u;
            const uint high = q == 0u;
            const uint own = (w0 + high < wpr) ? p[high] : 0u;
            const uint peer = simd_shuffle_xor(own, 1u);
            const uint low_word = high ? peer : own;
            const uint high_word = high ? own : peer;
            uint window = low_word >> o;
            if (q < 2u) window |= high_word << (32u - o);"""
        assert shader.count(loads) == 1
        shader = shader.replace(loads, new)
        shader, count = re.subn(
            r'const uint bit = o \+ (\d+u), wi = bit >> 5, off = bit & 31u;\n'
            r'              const uint s = \(\(w\[wi\] >> off\) \| '
            r'\(off == 0u \? 0u : \(w\[wi \+ 1\] << \(32u - off\)\)\)\) & 4095u;',
            r'const uint s = extract_bits(window, \1, 12u);', shader)
        assert count == 8
        return shader
    old = loads + """
            if (o != 0u) {
                w[0] = (w[0] >> 16u) | (w[1] << 16u);
                w[1] = (w[1] >> 16u) | (w[2] << 16u);
            }"""
    new = """            const uint high = 1u - (hl & 1u);
            const uint own = (w0 + high < wpr) ? p[high] : 0u;
            const uint peer = simd_shuffle_xor(own, 1u);
            uint w[1];
            w[0] = high ? (peer >> 16u) | (own << 16u) : own;"""
    assert shader.count(old) == 1
    return shader.replace(old, new).replace('        const uint o = B & 31u;\n', '')


def rtr1_register_rows(shader):
    """Align the packed window once and interleave two independent row chains."""
    chunk = 8 if 'float xr[8]' in shader else 16
    start = shader.index('        #pragma unroll\n        for (uint r = 0; r < RPS; r++)')
    end = shader.index('    }\n    #pragma unroll', start)
    body = '''        #pragma unroll
        for (uint r = 0; r < RPS; r += 2u) {
            const uint row0 = min(r0 + r, m_rows - 1u);
            const uint row1 = min(r0 + r + 1u, m_rows - 1u);
            const device uint* p0 = ecodes + (ulong)row0 * wpr + w0;
            const device uint* p1 = ecodes + (ulong)row1 * wpr + w0;
            const uint2 low = uint2(p0[0], p1[0]);
            const uint2 high = w0 + 1u < wpr ? uint2(p0[1], p1[1]) : uint2(0u);
            const uint2 window = (low >> o) |
                ((high << ((32u - o) & 31u)) & uint2(0u - uint(o != 0u)));
            float2 a_val = float2(0.0f);
'''
    for j in range(chunk):
        offset = chunk - 1 - j
        body += f'''            {{
                const uint s0 = extract_bits(window.x, {offset}u, 12u);
                const uint s1 = extract_bits(window.y, {offset}u, 12u);
                a_val += float2(tg_lut[s0], tg_lut[s1]) * xr[{j}];
            }}
'''
    body += '''            acc[r] += a_val.x;
            acc[r + 1u] += a_val.y;
        }
'''
    return shader[:start] + body + shader[end:]


def rtr1_register_window(shader):
    """Isolate the lane-local DN window improvement from row scheduling."""
    if 'float xr[8]' not in shader:
        return shader
    start = shader.index('            uint w[3];')
    end = shader.index('            float a_val', start)
    shader = shader[:start] + '''            const uint low = p[0];
            const uint high = w0 + 1u < wpr ? p[1] : 0u;
            const uint window = (low >> o) |
                ((high << ((32u - o) & 31u)) & (0u - uint(o != 0u)));
''' + shader[end:]
    shader, count = re.subn(
        r'const uint bit = o \+ (\d+u), wi = bit >> 5, off = bit & 31u;\n'
        r'              const uint s = \(\(w\[wi\] >> off\) \| '
        r'\(off == 0u \? 0u : \(w\[wi \+ 1\] << \(32u - off\)\)\)\) & 4095u;',
        r'const uint s = extract_bits(window, \1, 12u);', shader)
    assert count == 8
    return shader


# (rows per subgroup, lanes per subgroup, SIMD groups per threadgroup).
# Keep the baseline geometry available as the register-row control.
REGISTER_GEOMETRIES = (
    (2, 16, 8), (8, 16, 8),
    (4, 16, 4), (4, 16, 16),
    (4, 8, 8), (4, 32, 8),
)


def rtr1_register_geometry(shader, rows, lanes, groups):
    """Specialize register rows, subgroup width and cooperative LUT loading."""
    assert rows % 2 == 0 and lanes in (8, 16, 32)
    assert '#define SG 8u' in shader and 'idx += 256u' in shader
    assert 'const uint iters = 9u;' in shader and 'const uint c = hl + 16u * it;' in shader
    shader = rtr1_register_rows(shader)
    shader = shader.replace('#define RPS 4u', f'#define RPS {rows}u')
    shader = shader.replace('#define SG 8u', f'#define SG {groups}u')
    shader = shader.replace('idx += 256u', f'idx += {groups * 32}u')
    shader = shader.replace('lane >> 4, hl = lane & 15u',
                            f'lane >> {lanes.bit_length() - 1}, hl = lane & {lanes - 1}u')
    subgroups = 32 // lanes
    shader = shader.replace('SG * 2u', f'SG * {subgroups}u')
    shader = shader.replace('simd * 2u + hw', f'simd * {subgroups}u + hw')
    chunk = 8 if 'float xr[8]' in shader else 16
    # Both shapes have 144 chunks. Full-width subgroups have a partial
    # last iteration; inactive lanes retain their accumulators and reduce.
    shader = shader.replace('const uint iters = 9u;',
                            f'const uint iters = {(144 + lanes - 1) // lanes}u;')
    shader = shader.replace('const uint c = hl + 16u * it;',
                            f'const uint c = hl + {lanes}u * it;')
    if 144 % lanes:
        shader = shader.replace(f'        float xr[{chunk}];',
                                f'        if (c >= 144u) continue;\n        float xr[{chunk}];')
    if lanes == 8:
        shader = shader.replace('        s += simd_shuffle_xor(s, 8u);\n', '')
    elif lanes == 32:
        shader = shader.replace('        s += simd_shuffle_xor(s, 8u);',
                                '        s += simd_shuffle_xor(s, 16u);\n'
                                '        s += simd_shuffle_xor(s, 8u);')
    return shader


def generate(upstream):
    source = subprocess.check_output(['git', '-C', str(upstream), 'show',
        PIN + ':runtime_mlx/inkling/kernels.py'], text=True)
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
              and n.name == 'make_halfwarp_trellis_kernel')
    fn.decorator_list = []
    class Capture:
        @staticmethod
        def metal_kernel(**kwargs):
            return kwargs
    namespace = dict(math=math, _SG=8, HASH_MULT_HEX='0x9e3779b1u',
                     mx=type('MX', (), {'fast': Capture}))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<pinned kernel>', 'exec'), namespace)
    result = ['static const char *const expert_metal_sources[2][7] = {']
    paired = ['static const char *const expert_metal_paired_sources[2][7] = {']
    wide = ['static const char *const expert_metal_wide_sources[2][7] = {']
    prefetch = ['static const char *const expert_metal_prefetch_sources[2][7] = {']
    prefetch_paired = ['static const char *const expert_metal_prefetch_paired_sources[2][7] = {']
    prefetch_wide = ['static const char *const expert_metal_prefetch_wide_sources[2][7] = {']
    lane_words = ['static const char *const expert_metal_rtr1_lane_words_sources[2][7] = {']
    register_rows = ['static const char *const expert_metal_rtr1_register_rows_sources[2][7] = {']
    register_window = ['static const char *const expert_metal_rtr1_register_window_sources[2][7] = {']
    geometry = [f'static const char *const expert_metal_rtr1_geometry_sources[2][{len(REGISTER_GEOMETRIES)}] = {{']
    shared = {w: [f"static const char *const expert_metal_shared{w}_sources[2][7] = {{"] for w in (4, 8)}
    adaptive = ['static const char *const expert_metal_adaptive4_sources[2][7] = {']
    region = [['static const char *const expert_metal_region_' + kind + '_sources[2][7] = {']
              for kind in ('scalar', 'paired', 'adaptive4')]
    variants = (prefetch, prefetch_paired, prefetch_wide)
    for n in (2304, 1152):
        result.append('{')
        paired.append('{')
        wide.append('{')
        lane_words.append('{')
        register_rows.append('{')
        register_window.append('{')
        geometry.append('{')
        for variant in (*variants, *shared.values(), adaptive, *region):
            variant.append('{')
        for fid, (k, g, K) in enumerate(PARAMS):
            v = namespace[fn.name](k, n, g, K, 0x9e3779b1 if fid < 3 else 0)
            assert v['input_names'] == ['x','codes','scales','lut','expert_ids','meta']
            assert v['output_names'] == ['y']
            # Each dispatch contains only valid locations (including padding).
            # Index the shared tile's rotated inputs and scatter directly into
            # its output. Padding still participates in the half-warp shuffles.
            source = v['source']
            start = source.index('bool any_valid = false;')
            end = source.index('threadgroup half', start)
            source = source[:start] + source[end:]
            start = source.index('    if (eid == 0xFFFFFFFFu)')
            end = source.index('    const uint x_row', start)
            source = source[:start] + source[end:]
            old_input = 'const uint x_row = (x_div == 1u) ? slot : (slot / x_div);'
            old_output = 'if (hl == 0u && r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r]'
            assert source.count(old_input) == source.count(old_output) == 1
            source = source.replace('const uint x_div = meta[2];', '')
            # Batched resident work interleaves slots within each row block.
            # The host sorts slots by slab location, so adjacent half-warps
            # reading the same expert can share/coalesce packed weight reads.
            source = source.replace('const uint slot = gb / blocks_per_slot;',
                'const uint slot = meta[2] ? gb % n_slots : gb / blocks_per_slot;')
            source = source.replace('const uint r0 = (gb - slot * blocks_per_slot) * RPS;',
                'const uint r0 = (meta[2] ? gb / n_slots : gb - slot * blocks_per_slot) * RPS;')
            source = source.replace(old_input, 'const uint x_row = slot_map[slot].x;')
            source = source.replace(old_output,
                'if (hl == 0u && r0 + r < m_rows && slot_map[slot].y != 0xFFFFFFFFu) '
                'y[(ulong)slot_map[slot].y + r0 + r]')
            shader = '#include <metal_stdlib>\nusing namespace metal;\n' + v['header'] + '''
kernel void packed_expert(device const float *x [[buffer(0)]],
 device const uint *codes [[buffer(1)]], device const half *scales [[buffer(2)]],
 device const half *lut [[buffer(3)]], device const uint *expert_ids [[buffer(4)]],
 device const uint *meta [[buffer(5)]], device float *y [[buffer(6)]],
 device const uint2 *slot_map [[buffer(7)]],
 uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
 uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
 uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
''' + source + '\n}\n'
            result += [json.dumps(line + '\n') for line in shader.splitlines()]
            result.append(',')
            if fid == 3:
                lane_words += [json.dumps(line + '\n') for line in
                               rtr1_lane_words(shader).splitlines()]
                lane_words.append(',')
                register_rows += [json.dumps(line + '\n') for line in
                                  rtr1_register_rows(shader).splitlines()]
                register_rows.append(',')
                register_window += [json.dumps(line + '\n') for line in
                                    rtr1_register_window(shader).splitlines()]
                register_window.append(',')
                for rows, lanes, groups in REGISTER_GEOMETRIES:
                    geometry += [json.dumps(line + '\n') for line in
                                 rtr1_register_geometry(shader, rows, lanes, groups).splitlines()]
                    geometry.append(',')
            else:
                lane_words.append('0,')
                register_rows.append('0,')
                register_window.append('0,')
            for width, table in shared.items():
                table.extend(json.dumps(line + "\n") for line in shared_rows_shader(shader, width).splitlines())
                table.append(",")
            adaptive.extend(json.dumps(line + "\n") for line in adaptive_four_shader(shader).splitlines())
            adaptive.append(",")
            paired += [json.dumps(line + '\n') for line in paired_shader(shader).splitlines()]
            paired.append(',')
            for table, variant, copies in zip(region,
                    (shader, paired_shader(shader), adaptive_four_shader(shader)), (1, 1, 3)):
                table.extend(json.dumps(line + '\n') for line in
                             region_word_layout(variant, copies).splitlines())
                table.append(',')
            assert shader.count('#define RPS 4u') == 1
            wide += [json.dumps(line + '\n') for line in
                     shader.replace('#define RPS 4u', '#define RPS 8u').splitlines()]
            wide.append(',')
            for variant, original in zip(variants, (shader, paired_shader(shader),
                    shader.replace('#define RPS 4u', '#define RPS 8u'))):
                variant += [json.dumps(line + '\n') for line in prefetch_rows(original).splitlines()]
                variant.append(',')
        result.append('},')
        paired.append('},')
        wide.append('},')
        lane_words.append('},')
        register_rows.append('},')
        register_window.append('},')
        geometry.append('},')
        for variant in (*variants, *shared.values(), adaptive, *region):
            variant.append('},')
    return '\n'.join(line for table in (result, paired, wide, *variants, register_rows,
                                       register_window, lane_words, geometry, *region, *shared.values(), adaptive)
                     for line in table + ['};', '']) + '\n' + (
        'static const unsigned expert_metal_rtr1_geometry[][3] = {\n' +
        ''.join(f'{{{r}, {l}, {g}}},\n' for r, l, g in REGISTER_GEOMETRIES) + '};\n')


if __name__ == '__main__':
    Path(sys.argv[2]).write_text(generate(Path(sys.argv[1])))
