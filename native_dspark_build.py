"""Compile native DSpark without creating a Metal device or submitting work."""
import argparse
import os
from pathlib import Path
import subprocess
from native_build_config import compiler_flags

ROOT = Path(__file__).resolve().parent


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    prefix = Path(os.environ.get('LIBARCHIVE_PREFIX', '/opt/homebrew/opt/libarchive'))
    flags = subprocess.check_output(['pkg-config', '--cflags', '--libs', 'json-c'], text=True).split()
    sources = ['native_dspark_metal.m', 'native_dspark_coreml.m', 'native_dspark_markov.m', 'tensor_store.c', 'checkpoint_json.c', 'extract_npy.c']
    library = output / 'libnative_dspark.dylib'
    subprocess.run(['clang', *compiler_flags(), '-O2', '-std=c11', '-Wall', '-Wextra', '-Werror', '-DTENSOR_LIBRARY',
                    '-fobjc-arc', '-dynamiclib', '-I' + str(prefix / 'include'),
                    *[str(ROOT / source) for source in sources], *flags,
                    '-L' + str(prefix / 'lib'), '-Wl,-rpath,' + str(prefix / 'lib'), '-larchive',
                    '-framework', 'Foundation', '-framework', 'Metal', '-framework', 'CoreML', '-o', str(library)], check=True)
    air = output / 'native_dspark.air'
    metallib = output / 'native_dspark.metallib'
    subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-fno-fast-math', '-c',
                    str(ROOT / 'native_dspark_metal.metal'), '-o', str(air)], check=True)
    subprocess.run(['xcrun', '-sdk', 'macosx', 'metallib', str(air), '-o', str(metallib)], check=True)
    subprocess.run(['clang', *compiler_flags(), '-O2', '-Wall', '-Wextra', '-Werror', '-fobjc-arc',
                    str(ROOT / 'native_dspark_fixture.m'), str(library),
                    '-framework', 'Foundation', '-framework', 'Metal',
                    '-o', str(output / 'native-dspark-fixture')], check=True)
    return library, metallib


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    build(parser.parse_args().output.resolve())
