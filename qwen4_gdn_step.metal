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

// Single-token runtime_mlx/qwen4/gdn.py with native widened inputs and
// separate A/B projections. Each of 32 SIMD groups owns four value rows.
kernel void qwen4_gdn_fused(
    device const float *qkv [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *a_p [[buffer(2)]],
    device const float *b_p [[buffer(3)]],
    device const float *w [[buffer(4)]],
    device const float *A_exp_neg [[buffer(5)]],
    device const float *dt_bias [[buffer(6)]],
    device const float *gain [[buffer(7)]],
    device const float *cs [[buffer(8)]],
    device const float *state_in [[buffer(9)]],
    device float *cs_out [[buffer(10)]],
    device float *state_out [[buffer(11)]],
    device bfloat *core [[buffer(12)]],
    uint hv [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D=128, HK=16, HV=32, CD=(2*HK+HV)*D, R=D/32;
    threadgroup float x[3*D], sums[2][4], gates[2], y[D], norm[4];
    if (tid<3*D) {
        const uint f=tid/D, j=tid%D, hk=hv/(HV/HK);
        const uint c=(f==2 ? 2*HK+hv : f*HK+hk)*D+j;
        const float s0=cs[c], s1=cs[CD+c], s2=cs[2*CD+c], s3=qkv[c];
        // Siblings recompute Q/K but only one writes the shifted history.
        if (f==2 || hv%(HV/HK)==0) {
            cs_out[c]=s1;
            cs_out[CD+c]=s2;
            cs_out[2*CD+c]=s3;
        }
        float v=s0*w[c]+s1*w[CD+c]+s2*w[2*CD+c]+s3*w[3*CD+c];
        v=float(bfloat(v/(1.0f+precise::exp(-v))));
        x[tid]=v;
        if (f<2) {
            float ss=simd_sum(v*v);
            if (!lane) sums[f][j/32]=ss;
        }
    }
    if (!tid) {
        const float sp=a_p[hv]+dt_bias[hv];
        const float softp=sp>20.0f ? sp : precise::log(1.0f+precise::exp(sp));
        gates[0]=precise::exp(A_exp_neg[hv]*softp);
        gates[1]=1.0f/(1.0f+precise::exp(-b_p[hv]));
    }
    const uint off=(hv*D+sg*R)*D+lane*4;
    float st[R][4];
    for (uint r=0;r<R;++r)
        for (uint j=0;j<4;++j) st[r][j]=state_in[off+r*D+j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sq=0.0f, sk=0.0f;
    for (uint j=0;j<4;++j) {
        sq+=sums[0][j];
        sk+=sums[1][j];
    }
    sq=precise::rsqrt(sq+1e-6f)*precise::rsqrt(float(D));
    sk=precise::rsqrt(sk+1e-6f);
    float q[4], k[4];
    for (uint j=0;j<4;++j) {
        q[j]=x[4*lane+j]*sq;
        k[j]=x[D+4*lane+j]*sk;
    }
    for (uint r=0;r<R;++r) {
        const uint dv=sg*R+r;
        float kv=0.0f;
        for (uint j=0;j<4;++j) {
            st[r][j]*=gates[0];
            kv+=st[r][j]*k[j];
        }
        const float delta=(x[2*D+dv]-simd_sum(kv))*gates[1];
        float o=0.0f;
        for (uint j=0;j<4;++j) {
            st[r][j]+=k[j]*delta;
            o+=st[r][j]*q[j];
            state_out[off+r*D+j]=st[r][j];
        }
        o=simd_sum(o);
        if (!lane) y[dv]=float(bfloat(o));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<D) {
        const float v=y[tid];
        float ss=simd_sum(v*v);
        if (!lane) norm[sg]=ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<D) {
        const uint i=hv*D+tid;
        float ss=0.0f;
        for (uint j=0;j<4;++j) ss+=norm[j];
        const float g=1.0f/(1.0f+precise::exp(-z[i]));
        const bfloat v=bfloat(y[tid]*precise::rsqrt(ss/float(D)+1e-6f));
        core[i]=bfloat(float(bfloat(float(v)*gain[tid]))*g);
    }
}
