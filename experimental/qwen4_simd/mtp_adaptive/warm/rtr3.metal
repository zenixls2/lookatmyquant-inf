
// Each half SIMD group computes two adjacent output rows. All tokens
// consume the same decoded weight pairs before the next table fetch.
template<uint N,uint T>
inline void rtr_tile(device const uint *codes,device const half *scales,
    threadgroup const half *table,thread device const half **x,
    thread device float **y,uint active,uint tid,uint block){
    const uint l=tid&15, first=block*16+(tid>>4)*2;
    float sum[2][T]={};
    for(uint it=0;it<N/256;++it){
        uint base=16*(l+16*it);
        uint w=(N-16-base)*3/32;
        half4 a[T][4];
        #pragma unroll
        for(uint t=0;t<T;t++){
            device const half4 *src=(device const half4 *)(x[t]+base);
            #pragma unroll
            for(uint i=0;i<4;i++)a[t][i]=src[i];
        }
        #pragma unroll
        for(uint r=0;r<2;r++){
            device const uint *p=codes+(first+r)*(N*3/32)+w;
            uint low=p[0],high=p[1],tail=w+2<N*3/32?p[2]:0;
            if(base%32==0){
                low=(low>>16)|(high<<16);
                high=(high>>16)|(tail<<16);
            }
            half dot16[T]={};
            {
                const uint bits=high>>10;
                half2 pair=half2(table[(bits>>3)&4095],table[bits&4095]);
                #pragma unroll
                for(uint t=0;t<T;t++)dot16[t]+=dot(pair,a[t][0].xy);
            }
            {
                const uint bits=high>>4;
                half2 pair=half2(table[(bits>>3)&4095],table[bits&4095]);
                #pragma unroll
                for(uint t=0;t<T;t++)dot16[t]+=dot(pair,a[t][0].zw);
            }
            {
                const uint bits=(low>>30)|(high<<2);
                half2 pair=half2(table[(bits>>3)&4095],table[bits&4095]);
                #pragma unroll
                for(uint t=0;t<T;t++)dot16[t]+=dot(pair,a[t][1].xy);
            }
            {
                const uint bits=(low>>24)|(high<<8);
                half2 pair=half2(table[(bits>>3)&4095],table[bits&4095]);
                #pragma unroll
                for(uint t=0;t<T;t++)dot16[t]+=dot(pair,a[t][1].zw);
            }
            {
                const uint bits=(low>>18)|(high<<14);
                half2 pair=half2(table[(bits>>3)&4095],table[bits&4095]);
                #pragma unroll
                for(uint t=0;t<T;t++)dot16[t]+=dot(pair,a[t][2].xy);
            }
            {
                const uint bits=low>>12;
                half2 pair=half2(table[(bits>>3)&4095],table[bits&4095]);
                #pragma unroll
                for(uint t=0;t<T;t++)dot16[t]+=dot(pair,a[t][2].zw);
            }
            {
                const uint bits=low>>6;
                half2 pair=half2(table[(bits>>3)&4095],table[bits&4095]);
                #pragma unroll
                for(uint t=0;t<T;t++)dot16[t]+=dot(pair,a[t][3].xy);
            }
            {
                const uint bits=low>>0;
                half2 pair=half2(table[(bits>>3)&4095],table[bits&4095]);
                #pragma unroll
                for(uint t=0;t<T;t++)dot16[t]+=dot(pair,a[t][3].zw);
            }
            #pragma unroll
            for(uint t=0;t<T;t++)sum[r][t]+=float(dot16[t]);
        }
    }
    #pragma unroll
    for(uint r=0;r<2;r++){
        float scale=float(scales[first+r]);
        #pragma unroll
        for(uint t=0;t<T;t++){
            float v=sum[r][t];
            v+=simd_shuffle_xor(v,8u);v+=simd_shuffle_xor(v,4u);
            v+=simd_shuffle_xor(v,2u);v+=simd_shuffle_xor(v,1u);
            if(!l && t<active)y[t][first+r]=v*scale;
        }
    }
}

kernel void q4_dense_loop(device const uint *codes [[buffer(0)]],
    device const half *scales [[buffer(1)]], device const half4 *lut [[buffer(2)]],
    constant uint &width [[buffer(3)]],device const half *x0 [[buffer(4)]],
device const half *x1 [[buffer(5)]],
device const half *x2 [[buffer(6)]],
device const half *x3 [[buffer(7)]],
device const half *x4 [[buffer(8)]],
device const half *x5 [[buffer(9)]],
device const half *x6 [[buffer(10)]],
device const half *x7 [[buffer(11)]],
device float *y0 [[buffer(12)]],
device float *y1 [[buffer(13)]],
device float *y2 [[buffer(14)]],
device float *y3 [[buffer(15)]],
device float *y4 [[buffer(16)]],
device float *y5 [[buffer(17)]],
device float *y6 [[buffer(18)]],
device float *y7 [[buffer(19)]],
    uint2 block [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 table[1024];
    for(uint j=tid;j<1024;j+=128)table[j]=lut[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half *x[]={x0,x1,x2,x3,x4,x5,x6,x7};
    device float *y[]={y0,y1,y2,y3,y4,y5,y6,y7};
    uint offset=block.y*4;
    rtr_tile<RTR_N,3>(codes,scales,(threadgroup const half *)table,
        x+offset,y+offset,width-offset,tid,block.x);
}

kernel void q4_dense_prompt(device const uint *codes [[buffer(0)]],
    device const half *scales [[buffer(1)]], device const half4 *lut [[buffer(2)]],
    constant uint &width [[buffer(3)]],device const half *x0 [[buffer(4)]],
device const half *x1 [[buffer(5)]],
device const half *x2 [[buffer(6)]],
device const half *x3 [[buffer(7)]],
device const half *x4 [[buffer(8)]],
device const half *x5 [[buffer(9)]],
device const half *x6 [[buffer(10)]],
device const half *x7 [[buffer(11)]],
device float *y0 [[buffer(12)]],
device float *y1 [[buffer(13)]],
device float *y2 [[buffer(14)]],
device float *y3 [[buffer(15)]],
device float *y4 [[buffer(16)]],
device float *y5 [[buffer(17)]],
device float *y6 [[buffer(18)]],
device float *y7 [[buffer(19)]],
    uint2 block [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 table[1024];
    for(uint j=tid;j<1024;j+=128)table[j]=lut[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half *x[]={x0,x1,x2,x3,x4,x5,x6,x7};
    device float *y[]={y0,y1,y2,y3,y4,y5,y6,y7};
    uint offset=block.y*4;
    rtr_tile<RTR_N,4>(codes,scales,(threadgroup const half *)table,
        x+offset,y+offset,width-offset,tid,block.x);
}
