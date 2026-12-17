"""Offline source guards and CPU-only Objective-C encoder tests (no GPU)."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from tests import ROOT

SOURCE = ROOT / "native_dflash2_metal.m"


class DFlashMetalBindingsTest(unittest.TestCase):
    def test_no_hot_heap_binding_or_name_construction(self):
        source = SOURCE.read_text()
        hot = source[source.index("static id<MTLComputeCommandEncoder> encoder"):]
        for forbidden in ("@[", "stringWithFormat", "name(i,", "m.weights[", "m.affine[",
                          "malloc(", "calloc(", "realloc(", "newBufferWithLength"):
            self.assertNotIn(forbidden, hot)
        self.assertIn("const __unsafe_unretained args[]", hot)
        self.assertIn("sizeof(args) / sizeof(args[0])", hot)
        self.assertIn("m->layerWeights[i][s], m->layerAffine[i][s]", hot)
        self.assertIn("m->layerWeights[i][j] = m.weights[key]", source)
        self.assertIn("m->layerAffine[i][j] = m.affine[key]", source)

    def test_layer_slot_order_matches_checkpoint_suffixes(self):
        source = SOURCE.read_text()
        slots = re.search(r"enum \{\s*(W_INPUT_NORM.*?)\};", source, re.S)[1]
        slots = re.findall(r"\bW_[A-Z_]+\b", slots)[:-1]
        suffixes = re.search(r"suffixes\[W_COUNT\] = \{(.*?)\};", source, re.S)[1]
        suffixes = re.findall(r'@"([^"]+)"', suffixes)
        self.assertEqual(dict(zip(slots, suffixes)), {
            "W_INPUT_NORM": "input_layernorm.weight",
            "W_ATT_CONV_PROJ": "attention_conv.kernel_projection.weight",
            "W_ATT_CONV": "attention_conv.base_kernel",
            "W_Q": "self_attn.q_proj.weight", "W_K": "self_attn.k_proj.weight",
            "W_V": "self_attn.v_proj.weight", "W_Q_NORM": "self_attn.q_norm.weight",
            "W_K_NORM": "self_attn.k_norm.weight", "W_O": "self_attn.o_proj.weight",
            "W_POST_NORM": "post_attention_layernorm.weight",
            "W_MLP_CONV_PROJ": "mlp_conv.kernel_projection.weight",
            "W_MLP_CONV": "mlp_conv.base_kernel", "W_GATE": "mlp.gate_proj.weight",
            "W_UP": "mlp.up_proj.weight", "W_DOWN": "mlp.down_proj.weight",
        })
        self.assertEqual(len(slots), len(suffixes))

    @unittest.skipUnless(sys.platform == "darwin", "requires Apple SDK, but not a GPU")
    def test_offline_encoder_unit(self):
        with tempfile.TemporaryDirectory(prefix="dflash-bindings-") as directory:
            exe = Path(directory) / "bindings"
            subprocess.run([
                "xcrun", "clang", "-I", str(ROOT), "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                "-Wno-incompatible-pointer-types",
                str(ROOT / "tests/inkling/test_native_dflash2_metal_bindings.m"),
                str(ROOT / "native_dflash2_quant.c"),
                str(ROOT / "tensor_numeric.c"),
                "-framework", "Foundation", "-framework", "Metal", "-o", str(exe),
            ], check=True)
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
