#include <metal_stdlib>
using namespace metal;
struct Row {float x[8192],y[4096],a[32],b[32];};
#ifdef FAST_AB
kernel void temporal_ab(device const bfloat *x0 [[buffer(0)]],
device const bfloat *x1 [[buffer(1)]],
device const bfloat *x2 [[buffer(2)]],
device const bfloat *x3 [[buffer(3)]],
device const bfloat *x4 [[buffer(4)]],
device const bfloat *x5 [[buffer(5)]],
device const bfloat *x6 [[buffer(6)]],
device const bfloat *x7 [[buffer(7)]],

    device const bfloat *wa [[buffer(8)]],device const bfloat *wb [[buffer(9)]],
    device Row *rows [[buffer(10)]],uint2 pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    device const bfloat *xs[]={x0,x1,x2,x3,x4,x5,x6,x7};
    uint group=pos.x,r=(group%8)*4+tid/32;
    device const bfloat *w=(group<8?wa:wb)+2048*r;
    device const bfloat *x=xs[pos.y];
    float sum=0;
    for(uint k=4*lane;k<2048;k+=128)
        for(uint j=0;j<4;j++)sum+=float(w[k+j])*float(x[k+j]);
    for(ushort d=16;d;d>>=1)sum+=simd_shuffle_down(sum,d);
    if(!lane)(group<8?rows[pos.y].a:rows[pos.y].b)[r]=float(bfloat(sum));
}
#else
kernel void temporal_pre(device const float *raw0 [[buffer(0)]],
device const float *raw1 [[buffer(1)]],
device const float *raw2 [[buffer(2)]],
device const float *raw3 [[buffer(3)]],
device const float *raw4 [[buffer(4)]],
device const float *raw5 [[buffer(5)]],
device const float *raw6 [[buffer(6)]],
device const float *raw7 [[buffer(7)]],

    device  float *cs0 [[buffer(8)]],
device  float *cs1 [[buffer(9)]],
device  float *cs2 [[buffer(10)]],
device  float *cs3 [[buffer(11)]],

    device const float *w [[buffer(12)]],device Row *rows [[buffer(13)]],
    constant uint &width [[buffer(14)]],device const float *decay [[buffer(15)]],
    device const float *bias [[buffer(16)]],
    uint c [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]){
    device const float *raw[]={raw0,raw1,raw2,raw3,raw4,raw5,raw6,raw7};
    device float *ring[]={cs0,cs1,cs2,cs3};
    const uint head=c/128;
    float s0=cs3[c],s1=cs3[c+8192],s2=cs3[c+16384];
    threadgroup float red[8][4];
    for(uint t=0;t<width;t++){
        float s3=float(bfloat(raw[t][c]));
        float v=s0*w[c]+s1*w[8192+c]+s2*w[16384+c]+s3*w[24576+c];
        v=float(bfloat(v/(1.0f+precise::exp(-v))));
        if(width<=4 || t+1==width){
            device float *out=ring[t&3];
            out[c]=s1;out[8192+c]=s2;out[16384+c]=s3;
        }
        s0=s1;s1=s2;s2=s3;
        if(head<32){
            float ss=simd_sum(v*v);
            if(lane==0)red[t][group]=ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss=0;
            for(uint i=0;i<4;i++)ss+=red[t][i];
            v*=precise::rsqrt(ss+1e-6f)*(head<16?precise::rsqrt(128.0f):1.0f);
        }
        rows[t].x[c]=v;
        if(c<32){
            float sp=rows[t].a[c]+bias[c];
            float softp=sp>20.0f?sp:precise::log(1.0f+precise::exp(sp));
            rows[t].a[c]=precise::exp(decay[c]*softp);
            rows[t].b[c]=1.0f/(1.0f+precise::exp(-rows[t].b[c]));
        }
    }
}
kernel void temporal_step(device  float *st0 [[buffer(0)]],
device  float *st1 [[buffer(1)]],
device  float *st2 [[buffer(2)]],
device  float *st3 [[buffer(3)]],

    device Row *rows [[buffer(4)]],constant uint &width [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    device float *ring[]={st0,st1,st2,st3};
    const uint hv=row/128,hk=hv/2,off=row*128+4*lane;
    // Each lane exclusively owns these four columns across all steps.
    // Slot 3 is the initial state. Width four replaces it only on the
    // last step. Prompt groups need only their final state.
    float4 acc=*((device float4 *)(st3+off));
    for(uint t=0;t<width;t++){
        device const float *q=rows[t].x+hk*128+lane*4;
        device const float *k=q+2048;
        float mem=0;
        #pragma unroll
        for(uint j=0;j<4;j++){acc[j]*=rows[t].a[hv];mem+=acc[j]*k[j];}
        float delta=(rows[t].x[4096+row]-simd_sum(mem))*rows[t].b[hv];
        float o=0;
        #pragma unroll
        for(uint j=0;j<4;j++){acc[j]+=k[j]*delta;o+=acc[j]*q[j];}
        if(width<=4 || t+1==width)*((device float4 *)(ring[t&3]+off))=acc;
        o=simd_sum(o);
        if(!lane)rows[t].y[row]=o;
    }
}
kernel void temporal_post(device const bfloat *z0 [[buffer(0)]],
device const bfloat *z1 [[buffer(1)]],
device const bfloat *z2 [[buffer(2)]],
device const bfloat *z3 [[buffer(3)]],
device const bfloat *z4 [[buffer(4)]],
device const bfloat *z5 [[buffer(5)]],
device const bfloat *z6 [[buffer(6)]],
device const bfloat *z7 [[buffer(7)]],

    device  bfloat *out0 [[buffer(8)]],
device  bfloat *out1 [[buffer(9)]],
device  bfloat *out2 [[buffer(10)]],
device  bfloat *out3 [[buffer(11)]],
device  bfloat *out4 [[buffer(12)]],
device  bfloat *out5 [[buffer(13)]],
device  bfloat *out6 [[buffer(14)]],
device  bfloat *out7 [[buffer(15)]],

    device const float *w [[buffer(16)]],device const Row *rows [[buffer(17)]],
    uint2 pos [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]){
    device const bfloat *zs[]={z0,z1,z2,z3,z4,z5,z6,z7};
    device bfloat *outputs[]={out0,out1,out2,out3,out4,out5,out6,out7};
    uint i=pos.x,t=pos.y;
    float v=float(bfloat(rows[t].y[i]));
    threadgroup float red[4];
    float ss=simd_sum(v*v);
    if(lane==0)red[group]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss=0;
    for(uint j=0;j<4;j++)ss+=red[j];
    float zz=float(zs[t][i]);
    float g=1.0f/(1.0f+precise::exp(-zz));
    bfloat norm=bfloat(v*precise::rsqrt(ss/128.0f+1e-6f));
    outputs[t][i]=bfloat(float(bfloat(float(norm)*w[i%128]))*g);
}
#endif
