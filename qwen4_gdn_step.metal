#include <metal_stdlib>
using namespace metal;

// runtime_mlx/qwen4/model.py::_QWEN4_GDN_STEP_SRC at 0abf32d8cfdf.
kernel void qwen4_gdn_step(
    device const float *x         [[buffer(0)]],
    device const float *a_p       [[buffer(1)]],
    device const float *b_p       [[buffer(2)]],
    device const float *A_exp_neg [[buffer(3)]],
    device const float *dt_bias   [[buffer(4)]],
    device const float *state_in  [[buffer(5)]],
    device float *y              [[buffer(6)]],
    device float *state_out      [[buffer(7)]],
    uint3 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HK=16, HV=32, DK=128, DV=128, per_lane=DK/32;
    const uint hv=pos.z, hk=hv/(HV/HK), row=hv*DV+pos.y;
    device const float *q=x+hk*DK;
    device const float *k=q+HK*DK;
    const float sp=a_p[hv]+dt_bias[hv];
    const float softp=sp>20.0f ? sp : precise::log(1.0f+precise::exp(sp));
    const float g=precise::exp(A_exp_neg[hv]*softp);
    const float beta=1.0f/(1.0f+precise::exp(-b_p[hv]));

    float st[per_lane], kv_mem=0.0f;
    for (uint i=0;i<per_lane;++i) {
        const uint j=pos.x*per_lane+i;
        st[i]=state_in[row*DK+j]*g;
        kv_mem+=st[i]*k[j];
    }
    const float delta=(x[2*HK*DK+row]-simd_sum(kv_mem))*beta;
    float o=0.0f;
    for (uint i=0;i<per_lane;++i) {
        const uint j=pos.x*per_lane+i;
        st[i]+=k[j]*delta;
        o+=st[i]*q[j];
        state_out[row*DK+j]=st[i];
    }
    o=simd_sum(o);
    if (lane==0) y[row]=o;
}
