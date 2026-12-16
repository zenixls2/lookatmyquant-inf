// Source-expanded three-position LM5 verifier. The host selects S=1
// for 2048 -> 4096 and S=2 otherwise. One packed lane holds four pairs.
struct Q4Packed { uint2 w0,w1; };

template<uint S>
inline Q4Packed q4_fetch(device const uint *p,uint stride,uint lane) {
    Q4Packed v;
    v.w0=uint2(p[lane],((device const uchar *)(p+32))[lane]);
    if (S==2) {
        p+=stride;
        v.w1=uint2(p[lane],((device const uchar *)(p+32))[lane]);
    } else v.w1=uint2(0);
    return v;
}

template<uint K>
inline void q4_accum(uint2 w,threadgroup const float *table,simdgroup_float8x8 rhs,
                     thread simdgroup_float8x8 &acc) {
    const uint pair=att_pair(w.x,w.y,K);
    simdgroup_float8x8 lhs;
    lhs.thread_elements()[0]=table[pair&31u];
    lhs.thread_elements()[1]=table[pair>>5];
    simdgroup_multiply_accumulate(acc,lhs,rhs,acc);
}

template<uint S,uint K>
inline void q4_fragment(Q4Packed w,threadgroup const float *table,
                        device const half *a,device const half *b,uint i,
                        thread simdgroup_float8x8 &acc0,thread simdgroup_float8x8 &acc1) {
    simdgroup_float8x8 rhs;
    rhs.thread_elements()[0]=float(a[i+K*8]);
    rhs.thread_elements()[1]=float(b[i+K*8]);
    q4_accum<K>(w.w0,table,rhs,acc0);
    if (S==2) q4_accum<K>(w.w1,table+256,rhs,acc1);
}

template<uint S>
inline void q4_k32(Q4Packed w,threadgroup const float *table,
                   device const half *a,device const half *b,uint i,
                   thread simdgroup_float8x8 &acc0,thread simdgroup_float8x8 &acc1) {
    q4_fragment<S,0>(w,table,a,b,i,acc0,acc1);
    q4_fragment<S,1>(w,table,a,b,i,acc0,acc1);
    q4_fragment<S,2>(w,table,a,b,i,acc0,acc1);
    q4_fragment<S,3>(w,table,a,b,i,acc0,acc1);
}

inline void q4_publish(simdgroup_float8x8 acc,uint col,uint row,uint base,
                       device float *y0,device float *y1,device float *y2,
                       threadgroup float *part,uint splits) {
    if (splits==1) {
        if (col==0) {
            y0[base+row]=acc.thread_elements()[0];
            y1[base+row]=acc.thread_elements()[1];
        } else if (col==2) y2[base+row]=acc.thread_elements()[0];
    } else {
        if (col==0) {
            part[row]=acc.thread_elements()[0];
            part[row+8]=acc.thread_elements()[1];
        } else if (col==2) part[row+16]=acc.thread_elements()[0];
    }
}

template<uint S>
inline float q4_finish(threadgroup const float *p,uint splits) {
    // The three supported shapes use at most three splits. Preserve signed zero.
    float v=p[0]+0.0f;
    v=(p[S*24]+0.0f)+v;
    if (splits==3) v=(p[S*48]+0.0f)+v;
    return v;
}

template<uint S>
inline void verifier3(device const uint *codes,device const float *levels,
    device const half *scales,uint tiles,device const half *x0,
    device const half *x1,device const half *x2,device float *y0,
    device float *y1,device float *y2,uint lane,uint split,uint splits,
    uint group,threadgroup float *lut,threadgroup float *sums) {
    const uint first=group*S,base=first*8,row=att_row(lane),col=att_col(lane);
    const uint begin=split*tiles/splits,end=(split+1)*tiles/splits;
    const float value=levels[lane];
    for (uint r=split;r<S*8;r+=splits)
        lut[32*r+lane]=value*float(scales[base+r]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half *a=col?x2:x0;
    device const uint *p=codes+40*first*tiles;
    threadgroup const float *table=lut+32*row;
    simdgroup_float8x8 acc0=simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1=simdgroup_float8x8(0.0f);
    if (begin<end) {
        Q4Packed current=q4_fetch<S>(p+40*begin,40*tiles,lane);
        for (uint t=begin;t+1<end;t++) {
            Q4Packed next=q4_fetch<S>(p+40*(t+1),40*tiles,lane);
            q4_k32<S>(current,table,a,x1,t*32+row,acc0,acc1);
            current=next;
        }
        q4_k32<S>(current,table,a,x1,(end-1)*32+row,acc0,acc1);
    }
    threadgroup float *part=sums+split*S*24;
    q4_publish(acc0,col,row,base,y0,y1,y2,part,splits);
    if (S==2) q4_publish(acc1,col,row,base+8,y0,y1,y2,part+24,splits);
    if (splits==1) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!split && lane<24) {
        device float *y=lane<8?y0:lane<16?y1:y2;
        y[base+(lane&7u)]=q4_finish<S>(sums+lane,splits);
        if (S==2) y[base+8+(lane&7u)]=q4_finish<S>(sums+24+lane,splits);
    }
}
