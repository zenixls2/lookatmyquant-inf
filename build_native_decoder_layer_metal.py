"""Build standalone direct decoder-layer Metal library without MLX or device access."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from native_build_config import compiler_flags

ROOT = Path(__file__).resolve().parent
SOURCES = ('native_decoder_layer_metal.m', 'native_dense_projection_metal.m',
           'native_attention_prep_metal.m', 'native_kv_metal.m', 'native_ssd_attention_metal.m',
           'native_conv_metal.m', 'packed_moe_region.m',
           'native_model_metal.m', 'native_decoder_metal.m',
           'native_metal_schedule.c', 'native_model_schedule.c',
           'native_inference_cache.c', 'kv_slab.c', 'array_layout.c')


def build(output, upstream):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT/'generate_packed_expert_metal.py'),
                        str(upstream), str(Path(tmp)/'packed_expert_metal_sources.h')], check=True)
        includes = subprocess.check_output(['pkg-config', '--cflags', 'json-c'], text=True).split()
        subprocess.run(['clang', *compiler_flags(), '-dynamiclib', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-fobjc-arc', '-fobjc-arc-exceptions', '-I'+tmp, *includes,
                        *[str(ROOT/s) for s in SOURCES], '-framework', 'Foundation',
                        '-framework', 'Metal', '-o', str(output)], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--upstream', type=Path, default=Path.home()/'src/lookatmyquant')
    args = parser.parse_args()
    build(args.output, args.upstream)
