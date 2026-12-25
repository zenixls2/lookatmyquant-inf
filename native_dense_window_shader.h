#ifndef NATIVE_DENSE_WINDOW_SHADER_H
#define NATIVE_DENSE_WINDOW_SHADER_H

/* QKV contiguous 16-column windows, with one decoded vector reused
 * across two tokens. HT2/RTR4 are word aligned; HT3 has two phases. */
#define NDP_WINDOW_CHUNK \
    "for(uint c=hl*16u;c<n;c+=lanes*16u){\n" \
    "float4 xr[4],zr[4];\n" \
    "#pragma unroll\n" \
    "for(uint q=0;q<4u;++q){xr[q]=((const device float4*)(xs+c))[q];" \
    "if(paired)zr[q]=((const device float4*)(xs+n+c))[q];}\n"

#define NDP_WINDOW_LOAD_2 "uint a=words[0],b=c?words[1]:0u,d=0u;\n"
#define NDP_WINDOW_LOAD_3 \
    "uint a=words[0],b=words[1],d=0u;\n" \
    "if(bit0&16u){d=word+2u<wpr?words[2]:0u;" \
    "a=(a>>16u)|(b<<16u);b=(b>>16u)|(d<<16u);d>>=16u;}\n"
#define NDP_WINDOW_LOAD_4 "uint a=words[0],b=words[1],d=c?words[2]:0u;\n"

#define NDP_WINDOW_ACCUM \
    "acc[r]+=w*xr[i/4u][i%4u+j];" \
    "if(paired)second[r]+=w*zr[i/4u][i%4u+j];\n"

#define NDP_WINDOW_HT_BODY(K,G,INDEX,WEIGHT,ROW_GUARD,LOAD) \
    "{constexpr uint K=" QKV_STRING(K) ",G=" QKV_STRING(G) ";\n" \
    NDP_WINDOW_CHUNK \
    "uint wpr=n*K/32u,bit0=(n-c-16u)*K,word=bit0/32u;\n" \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){" ROW_GUARD \
    "const device uint* words=(const device uint*)codes+(ulong)(r0+r)*wpr+word;\n" \
    LOAD \
    "uint window[3]={a,b,d};\n" \
    "#pragma unroll\n" \
    "for(uint i=0;i<16u;i+=G){uint bit=(16u-i-G)*K,bw=bit/32u,off=bit%32u;\n" \
    "uint v=lamq_window(window,3u,bw,off,12u);\n" \
    "uint idx=" INDEX ";\n" WEIGHT \
    "}}}}\n"

#define NDP_WINDOW_HT(K,G,INDEX,WEIGHT) \
    NDP_WINDOW_HT_BODY(K,G,INDEX,WEIGHT,"if(r0+r>=m)continue;",NDP_WINDOW_LOAD_##K)

/* For the fixed single-token geometries, c advances by an even number
 * of windows. The HT3 bit phase is therefore invariant for each lane.
 * At c=0 the third word is outside the row; clamp its address and mask
 * its value to zero without a conditional memory access. */
#define NDP_WINDOW_LOAD_FIXED_2 \
    "uint a=words[0],b=words[uint(c!=0u)] & (0u-uint(c!=0u)),d=0u;\n"
#define NDP_WINDOW_LOAD_FIXED_4 \
    "uint a=words[0],b=words[1],d=words[2u-uint(c==0u)] & (0u-uint(c!=0u));\n"
#define NDP_WINDOW_HT3_BRANCHLESS \
    "uint a=words[0],b=words[1],d=words[2u-uint(c==0u)] & (0u-uint(c!=0u));" \
    "a=(a>>phase)|((b<<16u)&phase_mask);" \
    "b=(b>>phase)|((d<<16u)&phase_mask);d=(d>>16u)&phase_mask;\n"
#define NDP_WINDOW_HT3_FIXED(WEIGHT) \
    "const uint phase=16u*(1u-(hl&1u)),phase_mask=0u-uint(phase!=0u);\n" \
    NDP_WINDOW_HT_BODY(3,2,"((v&4095u)*2654435761u)>>22u",WEIGHT,"",NDP_WINDOW_HT3_BRANCHLESS)

/* Load one packed word from each of four rows at a common column. The
 * original HT3 phase correction and per-row accumulation order are retained. */
#define NDP_WINDOW_HT3_INTERLEAVED \
    "{constexpr uint K=3u,G=2u;\n" \
    NDP_WINDOW_CHUNK \
    "uint wpr=n*K/32u,bit0=(n-c-16u)*K,word=bit0/32u;\n" \
    "const device uint4* words=(const device uint4*)codes+(ulong)(r0/4u)*wpr+word;\n" \
    "uint4 av=words[0],bv=words[1],dv=uint4(0u);\n" \
    "if(bit0&16u){dv=word+2u<wpr?words[2]:uint4(0u);" \
    "av=(av>>16u)|(bv<<16u);bv=(bv>>16u)|(dv<<16u);dv>>=16u;}\n" \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){uint window[3]={av[r],bv[r],dv[r]};\n" \
    "#pragma unroll\n" \
    "for(uint i=0;i<16u;i+=G){uint bit=(16u-i-G)*K,bw=bit/32u,off=bit%32u;\n" \
    "uint v=lamq_window(window,3u,bw,off,12u);\n" \
    "uint idx=((v&4095u)*2654435761u)>>22u;" \
    "float2 wv=float2(((threadgroup half2*)staged4)[idx]);\n#pragma unroll\n" \
    "for(uint j=0;j<2u;++j){float w=wv[j];" NDP_WINDOW_ACCUM "}\n" \
    "}}}}\n"

#define NDP_WINDOW_RTR4_INTERLEAVED \
    "{constexpr uint K=4u;\n" \
    NDP_WINDOW_CHUNK \
    "uint wpr=n*K/32u,word=(n-c-16u)*K/32u;\n" \
    "const device uint4* words=(const device uint4*)codes+(ulong)(r0/4u)*wpr+word;\n" \
    "uint4 av=words[0],bv=words[1],dv=c?words[2]:uint4(0u);\n" \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){uint window[3]={av[r],bv[r],dv[r]};\n" \
    "#pragma unroll\n" \
    "for(uint i=0;i<16u;++i){constexpr uint j=0;uint bit=(15u-i)*K,bw=bit/32u,off=bit%32u;\n" \
    "uint v=lamq_window(window,3u,bw,off,12u);\n" \
    "float w=float(((threadgroup half*)staged4)[v&4095u]);" NDP_WINDOW_ACCUM \
    "}}}}\n"

#define NDP_WINDOW_RTR \
    "{uint bits=ndp_prefix(n,k);\n" \
    NDP_WINDOW_CHUNK \
    "for(uint r=0;r<4u;++r){if(r0+r>=m)continue;\n" \
    "auto row=(const device uint*)codes+(ulong)(r0+r)*(bits/32u);\n" \
    "for(uint i=0;i<16u;++i){constexpr uint j=0;\n" \
    "float w=float(((threadgroup half*)staged4)[ndp_state(row,bits,c+i,k)]);\n" \
    NDP_WINDOW_ACCUM "}}}}\n"

/* LM5 starts alternating 16-column windows at word phases 0 and 16.
 * Both phases span exactly three words; the last window ends on a boundary. */
#define NDP_WINDOW_LM(K) \
    "{constexpr uint K=" QKV_STRING(K) ";\n" \
    NDP_WINDOW_CHUNK \
    "uint wpr=n*K/32u;\n" \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){if(r0+r>=m)continue;\n" \
    "const device uint* src=(const device uint*)codes+(ulong)(r0+r)*wpr+c*K/32u;\n" \
    "uint words[(K+1)/2];\n" \
    "#pragma unroll\n" \
    "for(uint q=0;q<(K+1u)/2u;++q)words[q]=src[q];\n" \
    "#pragma unroll\n" \
    "for(uint i=0;i<16u;++i){constexpr uint j=0;uint bit=c*K%32u+i*K,bw=bit/32u,off=bit%32u;\n" \
    "uint v=words[bw]>>off;if(off+K>32u)v|=words[bw+1u]<<(32u-off);\n" \
    "float w=((const device float*)table)[v&((1u<<K)-1u)];\n" \
    NDP_WINDOW_ACCUM "}}}}\n"

#define NDP_WINDOW_REDUCE \
    "#pragma unroll\n" \
    "for(uint r=0;r<4u;++r){float s=acc[r],z=second[r];\n" \
    "if(lanes==32u)s+=simd_shuffle_xor(s,16u);" \
    "s+=simd_shuffle_xor(s,8u);s+=simd_shuffle_xor(s,4u);" \
    "s+=simd_shuffle_xor(s,2u);s+=simd_shuffle_xor(s,1u);\n" \
    "if(paired){if(lanes==32u)z+=simd_shuffle_xor(z,16u);" \
    "z+=simd_shuffle_xor(z,8u);z+=simd_shuffle_xor(z,4u);" \
    "z+=simd_shuffle_xor(z,2u);z+=simd_shuffle_xor(z,1u);}\n" \
    "if(hl==0u&&r0+r<m){float scale=float(scales[r0+r]);" \
    "y[(ulong)t*m+r0+r]=s*scale;if(paired)y[(ulong)(t+1u)*m+r0+r]=z*scale;}}\n"

#endif
