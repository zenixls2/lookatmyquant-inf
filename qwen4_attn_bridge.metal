#include <metal_stdlib>
using namespace metal;

// T1 GDN consumes widened BF16. QKV has no LoRA; Z is already post-LoRA.
// First 16 groups handle A/B GEMV, next 32 convert the two packed outputs.
kernel void q4_gdn_inputs(device const bfloat *x [[buffer(0)]],
    device const bfloat *wa [[buffer(1)]],device const bfloat *wb [[buffer(2)]],
    device const float *raw [[buffer(3)]],device const bfloat *z [[buffer(4)]],
    device float *a [[buffer(5)]],device float *b [[buffer(6)]],
    device float *qkv [[buffer(7)]],device float *gate [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (group>=16) {
        uint i=(group-16)*128+tid;
        qkv[i]=float(bfloat(raw[i]));
        qkv[i+4096]=float(bfloat(raw[i+4096]));
        gate[i]=float(z[i]);
        return;
    }
    uint r=(group%8)*4+tid/32;
    device const bfloat *w=(group<8?wa:wb)+2048*r;
    float sum=0;
    for (uint k=4*lane;k<2048;k+=128)
        for (uint j=0;j<4;j++) sum+=float(w[k+j])*float(x[k+j]);
    for (ushort d=16;d;d>>=1) sum+=simd_shuffle_down(sum,d);
    if (!lane) (group<8?a:b)[r]=float(bfloat(sum));
}
