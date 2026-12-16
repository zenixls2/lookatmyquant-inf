
// The first 33 rows are produced separately for every activation by prepare.
// Reuse one decoded fragment across three positions. Preserve the baseline's
// half-dot sequence, FP32 K order, and final half-SIMD butterfly for each.
inline float3 q4_fold3(float3 v) {
    v+=simd_shuffle_xor(v,8u);
    v+=simd_shuffle_xor(v,4u);
    v+=simd_shuffle_xor(v,2u);
    v+=simd_shuffle_xor(v,1u);
    return v;
}

template<uint Bits, uint Rows>
inline void q4_joint_rows(device const uint *codes, device const half *scales,
        threadgroup const half *table, device const half4 *a,
        device const half4 *b, device const half4 *c, device float *u,
        device float *v, device float *w, uint base, uint lane) {
    float3 sums[Rows]={};
    uint count=248320u-base;
    for (uint k=lane;k<128;k+=16) {
        const uint pos=(127u-k)*16u*Bits;
        const uint word=pos>>5;
        #pragma unroll
        for (uint r=0;r<Rows;r++) {
            device const uint *p=codes+min(r,count-1u)*(64u*Bits);
            uint lo=p[word];
            uint hi=word+1<64*Bits?p[word+1]:0u;
            uint d=Bits>2 && word+2<64*Bits?p[word+2]:0u;
            if (Bits==3 && (pos&16u)) {
                lo=(lo>>16)|(hi<<16);
                hi=(hi>>16)|(d<<16);
            }
            half3 h=0;
            #pragma unroll
            for (uint j=0;j<4;j++) {
                half2 pair[2];
                #pragma unroll
                for (uint t=0;t<2;t++) {
                    uint shift=(14u-4u*j-2u*t)*Bits;
                    uint x=shift<32u?lo:hi,y=shift<32u?hi:d;
                    uint off=shift&31u;
                    uint code=x>>off;
                    if (off+12u+Bits>32u) code|=y<<(32u-off);
                    pair[t]=half2(table[(code>>Bits)&4095u],table[code&4095u]);
                }
                uint i=k*4+j;
                half4 x=a[i],y=b[i],z=c[i];
                if (Bits==4) {
                    half4 q=half4(pair[0],pair[1]);
                    h+=half3(dot(q,x),dot(q,y),dot(q,z));
                } else {
                    h+=half3(dot(pair[0],x.xy),dot(pair[0],y.xy),dot(pair[0],z.xy));
                    h+=half3(dot(pair[1],x.zw),dot(pair[1],y.zw),dot(pair[1],z.zw));
                }
            }
            sums[r]+=float3(h);
        }
    }
    #pragma unroll
    for (uint r=0;r<Rows;r++) {
        float3 s=q4_fold3(sums[r]);
        if (!lane && r<count) {
            s*=float(scales[r]);
            u[base+r]=s.x; v[base+r]=s.y; w[base+r]=s.z;
        }
    }
}

template<uint Rows>
kernel void q4_joint(device const uchar *packed [[buffer(0)]],
                     device const uchar *tables [[buffer(1)]],
                     device const half4 *x0 [[buffer(2)]],
                     device const half4 *x1 [[buffer(3)]],
                     device const half4 *x2 [[buffer(4)]],
                     device float *y0 [[buffer(5)]],
                     device float *y1 [[buffer(6)]],
                     device float *y2 [[buffer(7)]],
                     uint tid [[thread_position_in_grid]]) {
    uint tile=tid>>4,lane=tid&15u;
    device const uchar *data=packed+3816;
    threadgroup half2 vectors[2048];
    if (tile>=16384u) {
        uint base=16417u+(tile-16384u)*Rows;
        uint g=base<32801u?7u:base<65569u?8u:base<131105u?9u:10u;
        HeadBucket d=buckets[g];
        device const float2 *src=(device const float2 *)(tables+520+d.lut);
        for (uint i=tid&255u;i<2048u;i+=256u) vectors[i]=half2(src[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base>=248320u) return;
        uint row=base-d.first;
        device const uint *codes=(device const uint *)(data+d.codes)+row*d.bits*64u;
        device const half *scales=(device const half *)(data+d.scales)+row;
        threadgroup const half *table=(threadgroup const half *)vectors;
        device const half4 *a=x0+512*g,*b=x1+512*g,*c=x2+512*g;
        if (g==10) q4_joint_rows<2,Rows>(codes,scales,table,a,b,c,y0,y1,y2,base,lane);
        else if (g==9) q4_joint_rows<3,Rows>(codes,scales,table,a,b,c,y0,y1,y2,base,lane);
        else q4_joint_rows<4,Rows>(codes,scales,table,a,b,c,y0,y1,y2,base,lane);
        return;
    }
    uint dst=33+tile,g=0;
    while (g<6 && dst>=buckets[g+1].first) ++g;
    HeadBucket d=buckets[g];
    uint row=dst-d.first;
    device const uchar *p=data+d.codes+row*d.bits*256u;
    device const float *lut=(device const float *)(tables+520+d.lut);
    float3 sum=0;
    for (uint k=lane;k<128;k+=16) {
        half3 h=0;
        #pragma unroll
        for (uint j=0;j<4;j++) {
            half4 q;
            #pragma unroll
            for (uint t=0;t<4;t++) q[t]=half(lut[head_index(p,d.bits,k*16+j*4+t)]);
            uint i=g*512+k*4+j;
            h+=half3(dot(q,x0[i]),dot(q,x1[i]),dot(q,x2[i]));
        }
        sum+=float3(h);
    }
    sum=q4_fold3(sum);
    if (!lane) {
        sum*=float(((device const half *)(data+d.scales))[row]);
        y0[dst]=sum.x; y1[dst]=sum.y; y2[dst]=sum.z;
    }
}

#define JOINT(R) template [[host_name("q4_joint" #R)]] kernel void q4_joint<R>( \
    device const uchar *,device const uchar *,device const half4 *,device const half4 *, \
    device const half4 *,device float *,device float *,device float *,uint)
JOINT(1);
JOINT(2);
JOINT(4);
#undef JOINT
