#include <metal_stdlib>
using namespace metal;

// Each group handles one Paley output coordinate and one proposal row.
// Separating coordinates keeps the 10240-wide feature transform under 8 KiB.
kernel void df_rotate(device const float *x [[buffer(0)]],
                      device const char *sign [[buffer(1)]],
                      device const float *paley [[buffer(2)]],
                      device float *y [[buffer(3)]],
                      constant uint2 &shape [[buffer(4)]],
                      uint2 g [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[2048];
    const uint n=shape.x, p=shape.y, count=n/p;
    for(uint i=tid;i<count;i+=256){
        float a=0;
        for(uint j=0;j<p;j++)
            a+=x[g.y*n+i*p+j]*float(sign[i*p+j])*paley[g.x*p+j];
        v[i]=a;
    }
    for(uint h=1;h<count;h*=2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<count/2;i+=256){
            uint a=i+(i&~(h-1));
            float lo=v[a], hi=v[a+h];
            v[a]=lo+hi; v[a+h]=lo-hi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<count;i+=256)
        y[g.y*n+i*p+g.x]=v[i]*rsqrt(float(n));
}

// Width 8 reuses each packed code and LUT access for all draft rows.
// Width 1 uses the identical reduction order as a timing and parity control.
kernel void df_lm8(device const float *x [[buffer(0)]],
                   device const uchar4 *codes [[buffer(1)]],
                   device const float *scale [[buffer(2)]],
                   constant float *lut [[buffer(3)]],
                   device float *y [[buffer(4)]],
                   constant uint3 &dims [[buffer(5)]],
                   uint2 g [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
    uint col=4*g.x+sg, n=dims.x, m=dims.y, width=dims.z;
    float acc[8]={};
    for(uint j=lane;j<n/4;j+=32){
        uchar4 c=codes[col*(n/4)+j];
        float4 w=float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]);
        for(uint i=0;i<width;i++){
            uint k=(g.y*width+i)*n+4*j;
            acc[i]+=dot(w,float4(x[k],x[k+1],x[k+2],x[k+3]));
        }
    }
    for(uint i=0;i<width;i++){
        float sum=simd_sum(acc[i]);
        if(!lane)y[(g.y*width+i)*m+col]=sum*float(scale[col]);
    }
}

// Compile-time row count lets Metal retain all eight partial sums in registers.
// The 256-entry table is indexed independently by every lane.
constant bool cache_lut [[function_constant(0)]];
kernel void df_lm8_tile8(device const float4 *x [[buffer(0)]],
                         device const uchar4 *codes [[buffer(1)]],
                         device const float *scale [[buffer(2)]],
                         device const float *lut [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint3 &dims [[buffer(5)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float local_lut[256];
    if(cache_lut){
        uint tid=sg*32+lane;
        local_lut[tid]=lut[tid];
        local_lut[128+tid]=lut[128+tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint col=4*group+sg, step=dims.x/4;
    float acc[8]={};
    #pragma unroll 2
    for(uint j=lane;j<step;j+=32){
        const uchar4 c=codes[col*step+j];
        const float4 w=cache_lut ?
            float4(local_lut[c.x],local_lut[c.y],local_lut[c.z],local_lut[c.w]) :
            float4(lut[c.x],lut[c.y],lut[c.z],lut[c.w]);
        #pragma unroll
        for(uint i=0;i<8;i++)acc[i]+=dot(w,x[i*step+j]);
    }
    #pragma unroll
    for(uint i=0;i<8;i++){
        float sum=simd_sum(acc[i]);
        if(!lane)y[i*dims.y+col]=sum*scale[col];
    }
}
// Eight output channels by eight draft positions. Each SIMD group owns
// one quarter of K, with no cross-group communication until the epilogue.
kernel void df_matrix(device const float *x [[buffer(0)]],
                      device const uchar2 *codes [[buffer(1)]],
                      device const float *scale [[buffer(2)]],
                      constant float *lut [[buffer(3)]],
                      device float *y [[buffer(4)]],
                      constant uint3 &dims [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row=((lane>>2)&4u)+((lane>>1)&3u);
    const uint col=((lane&8u)>>1)+((lane&1u)<<1);
    const uint n=dims.x, channel=group*8+row;
    simdgroup_float8x8 acc(0.f);
    for(uint k=sg*32;k<n;k+=128){
        #pragma unroll
        for(uint i=0;i<32;i+=8){
            uchar2 c=codes[(channel*n+k+i+col)/2];
            simdgroup_float8x8 a,b;
            a.thread_elements()[0]=lut[c.x];
            a.thread_elements()[1]=lut[c.y];
            b.thread_elements()[0]=x[col*n+k+i+row];
            b.thread_elements()[1]=x[(col+1)*n+k+i+row];
            simdgroup_multiply_accumulate(acc,a,b,acc);
        }
    }
    threadgroup float2 parts[128];
    parts[sg*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float2 v=((parts[lane]+parts[lane+32])+(parts[lane+64]+parts[lane+96]))*scale[channel];
        y[col*dims.y+channel]=v.x;
        y[(col+1)*dims.y+channel]=v.y;
    }
}
