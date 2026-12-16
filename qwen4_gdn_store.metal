#include <metal_stdlib>
using namespace metal;

// Staging order: conv[8192,4], A_log[32], dt_bias[32], norm[128].
kernel void qwen4_gdn_store(
    device const ushort *src [[buffer(0)]],
    device float *conv [[buffer(1)]],
    device float *a_exp_neg [[buffer(2)]],
    device float *dt_bias [[buffer(3)]],
    device float *norm [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    for (uint tap=0;tap<4;++tap)
        conv[tap*8192+i]=as_type<float>(uint(src[4*i+tap])<<16);
    if (i<32) {
        a_exp_neg[i]=-exp(as_type<float>(uint(src[32768+i])<<16));
        dt_bias[i]=as_type<float>(uint(src[32800+i])<<16);
    }
    if (i<128) norm[i]=as_type<float>(uint(src[32832+i])<<16);
}
