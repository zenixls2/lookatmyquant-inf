"""Shared operators. The GPU parity fixture is opt-in via --gpu."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests import ROOT


def fixture(folder):
    exe = folder / "router"
    subprocess.run(["xcrun", "clang", "-I", str(ROOT), "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                    "tests/shared/test_lamq_ops.m", "native_qwen4_router.m", "-framework", "Metal",
                    "-framework", "Foundation", "-o", exe], cwd=ROOT, check=True)
    return exe


class SharedOperators(unittest.TestCase):
    def test_metal(self):
        # Exercise the C string and native Metal forms, including a third
        # geometry that has no checkpoint loader or model-specific kernels.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            exe = fixture(folder)
            sources = [subprocess.check_output([exe]), subprocess.check_output([exe, "--region"]),
                       b'''#include <metal_stdlib>
using namespace metal;
#include "lamq_router.metalh"
#include "lamq_moe.metalh"
#include "lamq_greedy.metalh"
kernel void route(device const float *x, device const half *w, device float *y,
                  device uint *ids, device float *weights, uint lane [[thread_index_in_simdgroup]]) {
    lamq_gate_dot<96,2,1,true,half>(x,w,y,lane);
    float scores[2]={x[lane],x[lane+32]};
    uint keys[2]={lamq_rank_key(scores[0]),lamq_rank_key(scores[1])};
    lamq_route_topk<64,4>(keys,scores,ids,weights,lane,true,1e-20f,1.f);
}''']
            # A new operator must ship in the runtime include table too.
            # Compile every header together, both as files and embedded text.
            headers = sorted(ROOT.glob("lamq_*.metalh"))
            bundle = "#include <metal_stdlib>\nusing namespace metal;\n" + "".join(
                f'#include "{h.name}"\n' for h in headers)
            sources.extend([bundle.encode(), subprocess.check_output([exe, "--expand", bundle]),
                            subprocess.check_output([exe, "--expand", sources[-1].decode()])])
            for data in sources:
                source = folder / "ops.metal"
                source.write_bytes(data)
                subprocess.run(["xcrun", "metal", "-std=metal3.1", "-fno-fast-math", "-Werror",
                                "-I", ROOT, "-c", source, "-o", folder / "ops.air"], check=True)

    def test_hadamard(self):
        # Supply each shuffled peer from the closed-form Walsh matrix.
        # Distinct inputs per subgroup expose accidental cross-group reads.
        self.run_probe(r'''
#include <cassert>
using uint = unsigned;
static uint lane;
static int reference(uint i, uint width) {
    int sum=0;
    for (uint j=0;j<width;++j) {
        int x=int((i/width)*width+j+1);
        sum+=__builtin_parity(i&j) ? -x : x;
    }
    return sum;
}
static float simd_shuffle_xor(float value, uint h) {
    assert(value==reference(lane,h));
    return reference(lane^h,h);
}
#define LAMQ_HOST_TEST
#include "lamq_rotation.metalh"
int main() {
    for (uint width=1;width<=32;width*=2)
        for (lane=0;lane<256;++lane)
            assert(lamq_hadamard(float(lane+1),lane,width)==reference(lane,width));
}
''')

    def test_expert_mix(self):
        # Exercise both model strides, plus a small model with four winners.
        probe = r'''
#include <cassert>
#include <cmath>
#include <vector>
using uint = unsigned;
#define LAMQ_HOST_TEST
#define device
#include "lamq_moe.metalh"
template<uint Width> void check(uint k) {
    std::vector<float> rows((k+2)*Width,NAN);
    std::vector<float> weights(k+2,NAN);
    for (uint i=1;i<=k;++i) {
        weights[i]=float(i)/19;
        for (uint c=0;c<Width;++c)
            rows[i*Width+c]=(i%2 ? -1.f : 1.f)*(c+3*i)/7;
    }
    for (uint c=0;c<Width;++c) {
        float expected=0;
        for (uint i=1;i<=k;++i) {
            volatile float rounded=rows[i*Width+c]*weights[i];
            expected+=rounded;
        }
        assert(lamq_mix_experts<Width>(&rows[Width+c],&weights[1],k)==expected);
    }
}
int main() { check<2048>(8); check<2304>(8); check<96>(4); check<96>(1); }
'''
        self.run_probe(probe)

    def test_window_edges(self):
        probe = r'''
#include <cassert>
using uint = unsigned;
#define LAMQ_HOST_TEST
#include "lamq_quant.metalh"
int main() {
    // A nonzero sentinel following each row must never leak into the tail.
    uint row[]={0xfedcba98u,0x01234567u,~0u};
    for (uint n : {1u,2u})
        for (uint width=1;width<=16;++width)
            for (uint bit=0;bit<32*n;++bit) {
                uint ref=0;
                for (uint j=0;j<width && bit+j<32*n;++j)
                    ref|=((row[(bit+j)/32]>>((bit+j)%32))&1u)<<j;
                assert((lamq_window(row,n,bit/32,bit%32,width)&((1u<<width)-1))==ref);
            }
}'''
        self.run_probe(probe)

    def run_probe(self, probe):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "probe"
            subprocess.run(["clang++", "-std=c++17", "-O2", "-include", "initializer_list", "-I", ROOT,
                            "-x", "c++", "-", "-o", exe], input=probe, text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--gpu"]:
        with tempfile.TemporaryDirectory() as tmp:
            exe = fixture(Path(tmp))
            shader = ROOT / "qwen4_router.metal"
            serial = Path(tmp) / "serial.metal"
            serial.write_text("#define LAMQ_ROUTER_SERIAL 1\n" + shader.read_text())
            actual = subprocess.check_output([exe, shader])
            if not actual or actual != subprocess.check_output([exe, serial]):
                raise SystemExit("SIMD and serial router results differ")
            print("GPU routers matched the reference checks and serial selection")
    else:
        unittest.main()
