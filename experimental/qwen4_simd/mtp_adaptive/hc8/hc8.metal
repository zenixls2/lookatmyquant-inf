// Share the decoded weight across two sets of four prompt rows.
struct HCOct {
    float4 a,b;
    inline void add(float w, float4 x, float4 y) thread {
        a=fma(x,float4(w),a);
        b=fma(y,float4(w),b);
    }
};

template<uint Bits>
inline HCOct hc_oct_lanes(device const uint *p,device const float *lut,float scale,
                          uint n,uint lane,const device float * thread *z) {
    HCOct s={float4(0),float4(0)};
    for(uint base=0;base<n;base+=256,p+=8*Bits){
        uint lo=p[lane],hi=0;
        if(Bits==5)hi=((device const uchar *)(p+32))[lane];
        if(Bits==6)hi=((device const ushort *)(p+32))[lane];
        if(Bits==8)hi=p[32+lane];
        #pragma unroll
        for(uint j=0;j<8;j++){
            float a=lut[hc_lane_index<Bits>(lo,hi,j)];
            float w=Bits>=6?float(half(a)):a*scale;
            uint i=base+lane+32*j;
            s.add(w,float4(z[0][i],z[1][i],z[2][i],z[3][i]),
                    float4(z[4][i],z[5][i],z[6][i],z[7][i]));
        }
    }
    return s;
}

inline float4 hc_oct_sum(float4 v){
    return float4(simd_sum(v.x),simd_sum(v.y),simd_sum(v.z),simd_sum(v.w));
}

kernel void q4_hc_oct(device const uint *codes [[buffer(0)]],
        device const uchar *scales [[buffer(1)]],device const float *lut [[buffer(2)]],
        device const half *post [[buffer(3)]],constant uint2 &cfg [[buffer(4)]],
        device const float *x0 [[buffer(5)]],
        device const float *x1 [[buffer(6)]],
        device const float *x2 [[buffer(7)]],
        device const float *x3 [[buffer(8)]],
        device const float *x4 [[buffer(9)]],
        device const float *x5 [[buffer(10)]],
        device const float *x6 [[buffer(11)]],
        device const float *x7 [[buffer(12)]],
        device bfloat *y0 [[buffer(13)]],
        device bfloat *y1 [[buffer(14)]],
        device bfloat *y2 [[buffer(15)]],
        device bfloat *y3 [[buffer(16)]],
        device bfloat *y4 [[buffer(17)]],
        device bfloat *y5 [[buffer(18)]],
        device bfloat *y6 [[buffer(19)]],
        device bfloat *y7 [[buffer(20)]],
        uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    const device float *z[]={x0,x1,x2,x3,x4,x5,x6,x7};
    uint n=cfg.x,fmt=cfg.y;
    HCOct s={float4(0),float4(0)};
    if(fmt){
        device const uint *p=codes+row*(n/32)*(fmt==12?4:fmt);
        float scale=float(((device const half *)scales)[row]);
        if(fmt==4)s=hc_oct_lanes<4>(p,lut,scale,n,lane,z);
        else if(fmt==5)s=hc_oct_lanes<5>(p,lut,scale,n,lane,z);
        else if(fmt==6)s=hc_oct_lanes<6>(p,lut,scale,n,lane,z);
        else if(fmt==8)s=hc_oct_lanes<8>(p,lut,scale,n,lane,z);
        else for(uint i=lane;i<n;i+=32){
            float w=float(half(lut[hc_index(p,n,fmt,i)]));
            s.add(w,float4(x0[i],x1[i],x2[i],x3[i]),float4(x4[i],x5[i],x6[i],x7[i]));
        }
        s.a=hc_oct_sum(s.a); s.b=hc_oct_sum(s.b);
        if(fmt>=6){s.a*=scale;s.b*=scale;}
    }else{
        device const uchar *p=(device const uchar *)codes;
        for(uint i=lane;i<n;i+=32){
            uint j=row*n+i;
            uint idx=(p[j/2]>>((i%2)*4))&15;
            float w=hc_e2m1[idx]*hc_e4m3(scales[j/16])*lut[0];
            s.add(w,float4(x0[i],x1[i],x2[i],x3[i]),float4(x4[i],x5[i],x6[i],x7[i]));
        }
        s.a=float4(bfloat4(hc_oct_sum(s.a)))*float(post[row]);
        s.b=float4(bfloat4(hc_oct_sum(s.b)))*float(post[row]);
    }
    if(!lane){
        y0[row]=bfloat(s.a[ 0 ]);
        y1[row]=bfloat(s.a[ 1 ]);
        y2[row]=bfloat(s.a[ 2 ]);
        y3[row]=bfloat(s.a[ 3 ]);
        y4[row]=bfloat(s.b[ 0 ]);
        y5[row]=bfloat(s.b[ 1 ]);
        y6[row]=bfloat(s.b[ 2 ]);
        y7[row]=bfloat(s.b[ 3 ]);
    }
}
