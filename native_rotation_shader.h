#ifndef NATIVE_ROTATION_SHADER_H
#define NATIVE_ROTATION_SHADER_H

/* Shared FP32 Sylvester stage for one 256-thread rotation group. Each
 * logical SIMD subgroup owns one column and up to 32 consecutive rows.
 * The low five butterfly stages use lane shuffles (as in fast_kernels.py);
 * only larger transforms need shared-memory butterflies. Padding Paley
 * rows by one float prevents the stride-72 bank conflicts.
 *
 * n, p and tid are supplied by the caller. LOAD is a shader expression
 * indexed by j; a is the shared buffer. The butterfly order is unchanged.
 */
#define NATIVE_ROTATION_STORAGE "threadgroup float a[3328];\n"
#define NATIVE_ROTATION_SYLVESTER(LOAD) NATIVE_ROTATION_SYLVESTER_GROUP(LOAD, "256u")
#define NATIVE_ROTATION_SYLVESTER_GROUP(LOAD, GROUP) \
    NATIVE_ROTATION_SYLVESTER_STRIDE(LOAD, GROUP, "p+(p>1u)")
#define NATIVE_ROTATION_SYLVESTER_STRIDE(LOAD, GROUP, STRIDE) \
    "uint rows=n/p, lanes=min(rows,32u), stride=" STRIDE ";\n" \
    "uint lane=tid%lanes;\n" \
    "for(uint tile=tid/lanes;tile<p*(rows/lanes);tile+=" GROUP "/lanes) {\n" \
    " uint row=(tile/p)*lanes+lane, col=tile%p, j=row*p+col;\n" \
    " float v=" LOAD ";\n" \
    " for(uint h=1u;h<lanes;h*=2u) {\n" \
    "  float o=simd_shuffle_xor(v,h); v=(lane&h)?o-v:v+o;\n" \
    " }\n" \
    " a[row*stride+col]=v;\n" \
    "}\n" \
    "threadgroup_barrier(mem_flags::mem_threadgroup);\n" \
    "for(uint step=lanes;step<rows;step*=2u) {\n" \
    " for(uint j=tid;j<n/2u;j+=" GROUP ") {\n" \
    "  uint k=j/p, col=j%p, row=k/step*2u*step+k%step;\n" \
    "  uint b=row*stride+col; float u=a[b],v=a[b+step*stride];\n" \
    "  a[b]=u+v; a[b+step*stride]=u-v;\n" \
    " }\n" \
    " threadgroup_barrier(mem_flags::mem_threadgroup);\n" \
    "}\n"

/* Preserve the original diagonal-first, ascending-column FP32 sum. */
#define NATIVE_ROTATION_PALEY(COEFF, OP, STORE) \
    "for(uint j=tid;j<n;j+=256u) {\n" \
    " uint r=j%p,b=(j/p)*stride; float sum=a[b+r];\n" \
    " if(p>1u) {\n" \
    "  uint q=p-1u, k=(p-r)%q;\n" \
    "  for(uint c=0;c<p;c++) {\n" \
    "   if(c!=r) { float h=r==0?1:c==0?-1:" COEFF "; sum" OP "=h*a[b+c]; }\n" \
    "   if(c>0u && ++k==q) k=0u;\n" \
    "  }\n" \
    " }\n" \
    STORE "\n" \
    "}\n"

/* Upstream FP32 simdgroup matrix Paley-72 stage. Nine SIMD groups each
 * compute eight output columns, retaining the signed Sylvester stage above.
 * The barrier before storing allows reuse of the padded input buffer. */
#define NATIVE_ROTATION_MATRIX_PALEY(STORE) \
    "uint sg=tid/32u;\n" \
    "simdgroup_float8x8 acc[N/72/8];\n" \
    "#pragma unroll\n" \
    "for(uint rb=0;rb<N/72/8;rb++) acc[rb]=make_filled_simdgroup_matrix<float,8,8>(0.0f);\n" \
    "#pragma unroll\n" \
    "for(uint kb=0;kb<9u;kb++) {\n" \
    " simdgroup_float8x8 bm;\n" \
    " simdgroup_load(bm,paley+sg*8u*72u+kb*8u,72u,ulong2(0,0),true);\n" \
    " #pragma unroll\n" \
    " for(uint rb=0;rb<N/72/8;rb++) {\n" \
    "  simdgroup_float8x8 zm;\n" \
    "  simdgroup_load(zm,a+rb*8u*73u+kb*8u,73u);\n" \
    "  simdgroup_multiply_accumulate(acc[rb],zm,bm,acc[rb]);\n" \
    " }\n" \
    "}\n" \
    "threadgroup_barrier(mem_flags::mem_threadgroup);\n" \
    "#pragma unroll\n" \
    "for(uint rb=0;rb<N/72/8;rb++) simdgroup_store(acc[rb],a+rb*8u*72u+sg*8u,72u);\n" \
    "threadgroup_barrier(mem_flags::mem_threadgroup);\n" \
    "for(uint j=tid;j<n;j+=288u) { " STORE " }\n"

/* Rows of the same Paley matrix used by the scalar diagonal-first stage. */
static inline void native_rotation_paley72(float matrix[72*72]) {
    int chi[71] = {0};
    for (int j=1;j<71;++j) chi[j*j%71]=1;
    for (int r=0;r<72;++r)
        for (int c=0;c<72;++c)
            matrix[r*72+c]=r==c || r==0 ? 1.0f : c==0 ? -1.0f :
                chi[(c-r+71)%71] ? 1.0f : -1.0f;
}

#endif
