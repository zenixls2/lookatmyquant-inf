"""Offline conversion of original native DSpark checkpoint to a resident Core ML graph."""
import argparse
import sys
import json
from pathlib import Path
import struct

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ane_dspark_backbone import build_backbone_program


def weights(path):
    with path.open('rb') as file:
        length, = struct.unpack('<Q', file.read(8))
        metadata = json.loads(file.read(length))
    def read(name, shape):
        entry = metadata[name]
        if entry['dtype'] != 'BF16' or entry['shape'] != list(shape):
            raise ValueError(f'invalid checkpoint tensor {name}')
        start, end = entry['data_offsets']
        if end - start != 2 * np.prod(shape):
            raise ValueError(f'invalid checkpoint tensor size {name}')
        bits = np.memmap(path, dtype='<u2', mode='r', offset=8 + length + start, shape=shape)
        return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
    result = []
    for index in range(3):
        def load(name, shape):
            return read(f'layers.{index}.{name}.weight', shape)
        result.append(dict(
            in_ln=load('input_layernorm', (2304,)),
            post_ln=load('post_attention_layernorm', (2304,)),
            q_norm=load('self_attn.q_norm', (128,)),
            k_norm=load('self_attn.k_norm', (128,)),
            qkv_proj=np.concatenate([load(f'self_attn.{name}_proj', (width, 2304))
                                     for name, width in [('q', 3072), ('k', 1024), ('v', 1024)]]),
            o_proj=load('self_attn.o_proj', (2304, 3072)),
            gate_up_proj=np.concatenate([load(f'mlp.{name}_proj', (9216, 2304))
                                         for name in ('gate', 'up')]),
            down_proj=load('mlp.down_proj', (2304, 9216))))
    return result


def main():
    import coremltools as ct
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--capacity', type=int, required=True)
    parser.add_argument('--conv-layout', action='store_true')
    args = parser.parse_args()
    cfg = json.loads((args.checkpoint / 'config.json').read_text())['mtp_config']
    expected = dict(hidden_size=2304, num_hidden_layers=3, block_size=8,
                    head_dim=128, num_attention_heads=24, num_key_value_heads=8,
                    intermediate_size=9216, local_layer_ids=[0, 2],
                    sliding_window_size=1024, rope_theta=1000000.0, rms_norm_eps=1e-6,
                    q_bias=False, o_bias=False)
    if any(cfg.get(key) != value for key, value in expected.items()) or args.capacity < 1:
        parser.error('unsupported native DSpark geometry')
    graph = build_backbone_program(weights(args.checkpoint / 'mtp.safetensors'),
                                   24, 8, 128, args.capacity, 1e-6, 128**-0.5,
                                   resident=True, conv_layout=args.conv_layout)
    model = ct.convert(graph, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS18,
                       compute_precision=ct.precision.FLOAT32, skip_model_load=True)
    model.save(str(args.output))


if __name__ == '__main__':
    main()
