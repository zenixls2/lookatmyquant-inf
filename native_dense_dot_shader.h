#ifndef NATIVE_DENSE_DOT_SHADER_H
#define NATIVE_DENSE_DOT_SHADER_H

/* Shared packed lane-column arithmetic and FP32 reduction. */
#define QKV_STRING_(x) #x
#define QKV_STRING(x) QKV_STRING_(x)
#define QKV_TRELLIS_BODY(K,G,INDEX,TYPE,READ) \
    "{ constexpr uint K=" QKV_STRING(K) ", G=" QKV_STRING(G) ";\n" \
    "const uint wpr=n*K/32u;\n" \
    "for(uint col=hl*G;col<n;col+=16u*G){\n" \
    TYPE " xr[G];\n" \
    "#pragma unroll\n" \
    "for(uint j=0;j<G;++j) xr[j]=" READ ";\n" \
    "uint bit=(n-col-G)*K,b=bit/32u,off=bit%32u;\n" \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){if(r0+r>=m) continue;\n" \
    "const device uint* p=(const device uint*)codes+(ulong)(r0+r)*wpr;\n" \
    "uint v=lamq_window(p,wpr,b,off,12u);\n" \
    "uint idx=" INDEX ";\n" \
    "#pragma unroll\n" \
    "for(uint j=0;j<G;++j) acc[r]+=float(staged[idx*G+j])*xr[j];\n" \
    "}}}\n"
#define QKV_TRELLIS(K,G,INDEX) QKV_TRELLIS_BODY(K,G,INDEX,"float","float(xs[col+j])")
/* Scalar RTR rows pack symbols in reverse order. In 2p5 and 3p5
 * the first symbol is the shorter one, so the prefix rounds down. */
#define NDP_RTR_HELPERS \
    "inline uint ndp_prefix(uint count,uint k){return k>4u?count*k/2u:count*k;}\n" \
    "inline uint ndp_state(const device uint *row,uint bits,uint col,uint k){\n" \
    "uint bit=bits-ndp_prefix(col+1u,k);\n" \
    "return lamq_window(row,bits/32u,bit/32u,bit%32u,12u)&4095u;}\n"
#define NDP_RTR_DOT(TYPE,READ) \
    "{uint bits=ndp_prefix(n,k);\n" \
    "for(uint col=hl;col<n;col+=16u){" TYPE " xr=" READ ";\n" \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){if(r0+r>=m)continue;\n" \
    "auto row=(const device uint*)codes+(ulong)(r0+r)*(bits/32u);\n" \
    "acc[r]+=float(staged[ndp_state(row,bits,col,k)])*xr;}}}\n"
#define QKV_LM(K) QKV_LM_VALUE(K, "((const device float*)table)[idx]")
#define QKV_LM_VALUE(K, VALUE) QKV_LM_BODY(K,VALUE,"float","float(xs[col])")
#define QKV_LM_BODY(K,VALUE,TYPE,READ) \
    "{ constexpr uint K=" QKV_STRING(K) ";\n" \
    "const uint bpr=n*K/8u;\n" \
    "for(uint col=hl;col<n;col+=16u){\n" \
    TYPE " xr=" READ ";uint bit=col*K,b=bit/8u;\n" \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){if(r0+r>=m) continue;\n" \
    "const device uchar* p=codes+(ulong)(r0+r)*bpr;\n" \
    "uint v=p[b];if(bit%8u+K>8u&&b+1u<bpr)v|=uint(p[b+1u])<<8u;\n" \
    "uint idx=(v>>(bit%8u))&((1u<<K)-1u); acc[r]+=" VALUE "*xr;\n" \
    "}}}\n"

#define QKV_REDUCE_ROWS \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){float s=acc[r];\n" \
    "s+=simd_shuffle_xor(s,8u);s+=simd_shuffle_xor(s,4u);\n" \
    "s+=simd_shuffle_xor(s,2u);s+=simd_shuffle_xor(s,1u);\n" \
    "if(hl==0u&&r0+r<m)y[(ulong)t*m+r0+r]=s*float(scales[r0+r]);}\n"


#endif
