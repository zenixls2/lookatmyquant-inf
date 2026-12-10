#ifndef NATIVE_MOE_T1_SHADER_H
#define NATIVE_MOE_T1_SHADER_H

#include "native_moe_packed_math.h"

/* Unlike the multi-token path, no device list construction or indirect
 * launch is needed. The original geometry visits one routed expert row
 * group per pair of threadgroups; the accepted persistent geometry can
 * visit several. Route-local uses one group per routed pair.
 * Only HT needs staged lookup tables. The seven slabs
 * retain their original independent allocations. */
static const char native_moe_t1_defines[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define MOE_VECTOR_HT 1\n"
    "#define MOE_VECTOR_RTR 1\n"
    "#define MOE_MULTI_RTR 1\n"
    "#define MOE_COMPLETE_ROWS 1\n";

#define MOE_T1_SLAB(F,C,S,L) \
    " device const uint *codes" #F " [[buffer(" #C ")]],\n" \
    " device const half *scales" #F " [[buffer(" #S ")]],\n" \
    " device const half *lut" #F " [[buffer(" #L ")]],\n"

#define MOE_T1_CASE(F,K,LUT) \
    "#if !MOE_T1_SINGLE\n" \
    " case " #F "u:\n" \
    "#endif\n" \
    " moe_rows<" #F "u,N,LPR,128,4,0,0>(" \
    " codes" #F "," LUT ",scales" #F ",xs,loc*" \
    " (128u*N*" #K "u/32u)," \
    " loc*128u,r0,lane,acc,scale,valid);\n" \
    "#if !MOE_T1_SINGLE\n" \
    " break;\n" \
    "#endif\n"

static const char native_moe_t1_accepted_defines[] =
    "#define MOE_T1_ACCEPTED_GEOMETRY 1\n"
    "#define MOE_ALIGNED_HT 1\n";

static const char native_moe_t1_route_local_defines[] =
    "#define MOE_T1_ROUTE_LOCAL 1\n"
    "#define MOE_ALIGNED_HT 1\n";

/* Two bins: dominant RTR1 uses the persistent geometry with a single
 * compile-time decoder; all other formats retain route-local staging.
 * The list stores original token/slot/group indices, never output order. */
static const char native_moe_t1_bin_plan[] =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void moe_t1_bin_plan(device const uint *ids [[buffer(0)]],\n"
    " device const uint2 *layout [[buffer(1)]], device uint2 *pairs [[buffer(2)]],\n"
    " device uint *major [[buffer(3)]], device uint *minor [[buffer(4)]],\n"
    " constant uint2 &shape [[buffer(5)]], uint tid [[thread_index_in_threadgroup]]) {\n"
    " threadgroup atomic_uint counts[2];\n"
    " if(tid<2u) atomic_store_explicit(&counts[tid],0u,memory_order_relaxed);\n"
    " threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    " for(uint base=0u;base<shape.x*144u;base+=256u) {\n"
    "  uint pair=base+tid;\n"
    "  uint2 key=uint2(7u,0u);\n"
    "  bool valid=pair<shape.x*144u;\n"
    "  if(valid) key=layout[ids[pair/18u]*18u+pair%18u];\n"
    "  for(uint bin=0u;bin<2u;bin++) {\n"
    "   uint member=valid && ((key.x==3u)==(bin==0u))?1u:0u;\n"
    "   uint size=simd_sum(member), rank=simd_prefix_exclusive_sum(member), start=0u;\n"
    "   if(tid%32u==0u && size) start=atomic_fetch_add_explicit(&counts[bin],size,memory_order_relaxed);\n"
    "   start=simd_broadcast_first(start);\n"
    "   if(member) pairs[bin*1152u+start+rank]=uint2(pair,key.y);\n"
    "  }\n"
    " }\n"
    " threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    " if(tid==0u) {\n"
    "  uint n=atomic_load_explicit(&counts[0],memory_order_relaxed);\n"
    "  major[0]=max(1u,min(n*(shape.y?1u:2u),shape.x*160u));\n"
    "  major[1]=major[2]=1u; major[3]=n;\n"
    "  n=atomic_load_explicit(&counts[1],memory_order_relaxed);\n"
    "  minor[0]=max(1u,n); minor[1]=minor[2]=1u; minor[3]=n;\n"
    " }\n"
    "}\n";

static const char native_moe_t1_body[] =
    "kernel void packed_moe_t1(device const float *x [[buffer(0)]],\n"
    " device const uint *ids [[buffer(1)]], device const uint2 *layout [[buffer(2)]],\n"
    " device float *y [[buffer(3)]],\n"
    MOE_T1_SLAB(0,4,5,6)
    MOE_T1_SLAB(1,7,8,9)
    MOE_T1_SLAB(2,10,11,12)
    MOE_T1_SLAB(3,13,14,15)
    MOE_T1_SLAB(4,16,17,18)
    MOE_T1_SLAB(5,19,20,21)
    MOE_T1_SLAB(6,22,23,24)
    "#if defined(MOE_T1_BIN_MAJOR) || defined(MOE_T1_BIN_MINOR)\n"
    " device const uint2 *pairs [[buffer(25)]], device const uint *args [[buffer(26)]],\n"
    " uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    "#ifdef MOE_T1_BIN_MINOR\n"
    " if(tg>=args[3]) return;\n"
    " uint original=pairs[1152u+tg].x, token=original/144u;\n"
    " x+=token*(N==1152?8u*N:N); ids+=token*8u; y+=token*8u*2304u;\n"
    "#endif\n"
    "#elif defined(MOE_T1_BATCH_DIRECT)\n"
    " uint3 grid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    " uint tg=grid.x, token=grid.y;\n"
    " x+=token*(N==1152?8u*N:N);\n"
    " ids+=token*8u;\n"
    " y+=token*8u*2304u;\n"
    "#else\n"
    " uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
    "#endif\n"
    "#ifndef MOE_T1_FORMAT_MASK\n"
    "#define MOE_T1_FORMAT_MASK 127u\n"
    "#endif\n"
    "#define MOE_T1_SINGLE ((MOE_T1_FORMAT_MASK & (MOE_T1_FORMAT_MASK-1u)) == 0u)\n"
    "#ifdef MOE_T1_BIN_MAJOR\n"
    " constexpr uint LPR=N==1152?8u:16u, BPT=256u/LPR;\n"
    " uint lane=tid%LPR, total=args[3]*32u, ntg=args[0];\n"
    " for(uint block=tg*BPT+tid/LPR;block<total;block+=ntg*BPT) {\n"
    "  uint2 entry=pairs[block/32u];\n"
    "  uint original=entry.x, token=original/144u;\n"
    "  uint pair=original%144u, slot=pair/18u, group=pair%18u;\n"
    "  uint loc=entry.y;\n"
    "  const device float *xs=x+(N==1152?(token*8u+slot)*N:token*N);\n"
    "  device float *ys=y+token*8u*2304u;\n"
    "  uint r0=(block%32u)*4u;\n"
    "#elif defined(MOE_T1_ACCEPTED_GEOMETRY)\n"
    " constexpr uint LPR=N==1152?8u:16u, BPT=256u/LPR;\n"
    " constexpr uint TOTAL=8u*18u*32u, NTG=TOTAL/BPT<160u?TOTAL/BPT:160u;\n"
    /* Match the accepted persistent grid. First SIMD group enumerates the
     * row-group intervals owned by this threadgroup; each needed HT table
     * is copied once, then reused by all stripes with no per-stripe barrier. */
    "#if (MOE_T1_FORMAT_MASK & 7u) && !MOE_T1_SINGLE\n"
    " threadgroup uint selected_formats[1];\n"
    "#if defined(MOE_T1_GU_STRIPE_ROUTE) && N==2304\n"
    /* A GU stripe contains 16 of the 32 blocks in one row group.
     * Publish its key during the existing HT selection pass. */
    " constexpr uint STRIPES=(TOTAL+NTG*BPT-1u)/(NTG*BPT);\n"
    " static_assert(32u%BPT==0u && STRIPES<=32u);\n"
    " threadgroup uint2 stripe_keys[STRIPES];\n"
    "#endif\n"
    " if(tid<32u) {\n"
    "  uint mask=0u;\n"
    "  for(uint start=(tg+tid*NTG)*BPT;start<TOTAL;start+=32u*NTG*BPT) {\n"
    "   uint end=min(start+BPT,TOTAL);\n"
    "   for(uint pair=start/32u;pair<=(end-1u)/32u;pair++) {\n"
    "#if defined(MOE_T1_GU_STRIPE_ROUTE) && N==2304\n"
    "    uint2 key=layout[ids[pair/18u]*18u+pair%18u];\n"
    "    stripe_keys[tid]=key;\n"
    "    uint fid=key.x;\n"
    "#else\n"
    "    uint fid=layout[ids[pair/18u]*18u+pair%18u].x;\n"
    "#endif\n"
    "    if(fid<3u) mask|=1u<<fid;\n"
    "   }\n"
    "  }\n"
    "  for(uint shift=16u;shift>0u;shift/=2u) mask|=simd_shuffle_xor(mask,shift);\n"
    "  if(tid==0u) selected_formats[0]=mask;\n"
    " }\n"
    " threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    " uint mask=selected_formats[0];\n"
    "#elif MOE_T1_FORMAT_MASK & 7u\n"
    " constexpr uint mask=MOE_T1_FORMAT_MASK & 7u;\n"
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 1u\n"
    " threadgroup half4 ht0[512];\n"
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 2u\n"
    " threadgroup half4 ht1[512];\n"
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 3u\n"
    " for(uint j=tid;j<512u;j+=256u) {\n"
    "#if MOE_T1_FORMAT_MASK & 1u\n"
    "  if(mask&1u) ht0[j]=((const device half4*)lut0)[j];\n"
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 2u\n"
    "  if(mask&2u) ht1[j]=((const device half4*)lut1)[j];\n"
    "#endif\n"
    " }\n"
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 4u\n"
    " threadgroup half2 ht2[1024];\n"
    " for(uint j=tid;j<1024u;j+=256u) if(mask&4u) ht2[j]=((const device half2*)lut2)[j];\n"
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 7u\n"
    " if(mask) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    " uint lane=tid%LPR;\n"
    "#if defined(MOE_T1_GU_STRIPE_ROUTE) && N==2304 && (MOE_T1_FORMAT_MASK & 7u) && !MOE_T1_SINGLE\n"
    " uint stripe=0u;\n"
    "#endif\n"
    " for(uint block=tg*BPT+tid/LPR;block<TOTAL;block+=NTG*BPT) {\n"
    "  uint pair=block/32u,slot=pair/18u,group=pair%18u;\n"
    "#if defined(MOE_T1_GU_STRIPE_ROUTE) && N==2304 && (MOE_T1_FORMAT_MASK & 7u) && !MOE_T1_SINGLE\n"
    "  uint2 key=stripe_keys[stripe++];\n"
    "#else\n"
    "  uint2 key=layout[ids[slot]*18u+group];\n"
    "#endif\n"
    "  uint loc=key.y;\n"
    "#if !MOE_T1_SINGLE\n"
    "  uint fid=key.x;\n"
    "#endif\n"
    "  const device float *xs=x+(N==1152?slot*N:0u);\n"
    "  uint r0=(block%32u)*4u;\n"
    "#else\n"
    " constexpr uint LPR=N==1152?8u:16u;\n"
    "#ifdef MOE_T1_ROUTE_LOCAL\n"
    " constexpr uint THREADS=256u, BPT=THREADS/LPR;\n"
    "#ifdef MOE_T1_BIN_MINOR\n"
    " uint pair=original%144u, slot=pair/18u, group=pair%18u;\n"
    "#else\n"
    " uint pair=tg, slot=pair/18u, group=pair%18u;\n"
    "#endif\n"
    "#else\n"
    " constexpr uint THREADS=128u, BPT=THREADS/LPR;\n"
    " uint pair=tg/2u, slot=pair/18u, group=pair%18u;\n"
    "#endif\n"
    " uint2 key=layout[ids[slot]*18u+group];\n"
    " uint loc=key.y,lane=tid%LPR;\n"
    "#if !MOE_T1_SINGLE\n"
    " uint fid=key.x;\n"
    "#endif\n"
    " const device float *xs=x+(N==1152?slot*N:0u);\n"
    "#if MOE_T1_FORMAT_MASK & 7u\n"
    " threadgroup half4 ht[512];\n"
    "#if MOE_T1_SINGLE\n"
    " const device half4 *src=(const device half4 *)(MOE_T1_FORMAT_MASK==1u?lut0:MOE_T1_FORMAT_MASK==2u?lut1:lut2);\n"
    " for(uint j=tid;j<512u;j+=THREADS) ht[j]=src[j];\n"
    " threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#else\n"
    " if(fid<3u) {\n"
    "  const device half4 *src=(const device half4 *)(fid==0u?lut0:fid==1u?lut1:lut2);\n"
    "  for(uint j=tid;j<512u;j+=THREADS) ht[j]=src[j];\n"
    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    " }\n"
    "#endif\n"
    "#endif\n"
    "#ifdef MOE_T1_ROUTE_LOCAL\n"
    " for(uint block=tid/LPR;block<32u;block+=BPT) {\n"
    "#else\n"
    " for(uint block=(tg%2u)*BPT+tid/LPR;block<32u;block+=2u*BPT) {\n"
    "#endif\n"
    "  uint r0=block*4u;\n"
    "#endif\n"
    "  float acc[4]={},scale[4]; bool valid[4];\n"
    "#if !MOE_T1_SINGLE\n"
    "  switch(fid) {\n"
    "#endif\n"
    "#ifdef MOE_T1_ACCEPTED_GEOMETRY\n"
    "#if MOE_T1_FORMAT_MASK & 1u\n"
    MOE_T1_CASE(0,1,"ht0")
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 2u\n"
    MOE_T1_CASE(1,2,"ht1")
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 4u\n"
    MOE_T1_CASE(2,3,"ht2")
    "#endif\n"
    "#else\n"
    "#if MOE_T1_FORMAT_MASK & 1u\n"
    MOE_T1_CASE(0,1,"ht")
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 2u\n"
    MOE_T1_CASE(1,2,"ht")
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 4u\n"
    MOE_T1_CASE(2,3,"(threadgroup half2 *)ht")
    "#endif\n"
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 8u\n"
    MOE_T1_CASE(3,1,"lut3")
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 16u\n"
    MOE_T1_CASE(4,2,"lut4")
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 32u\n"
    MOE_T1_CASE(5,3,"lut5")
    "#endif\n"
    "#if MOE_T1_FORMAT_MASK & 64u\n"
    MOE_T1_CASE(6,4,"lut6")
    "#endif\n"
    "#if !MOE_T1_SINGLE\n"
    "  }\n"
    "#endif\n"
    "  #pragma unroll\n"
    "  for(uint r=0;r<4u;r++) {\n"
    "   float v=acc[r];\n"
    "   for(uint shift=LPR/2u;shift>0u;shift/=2u) v+=simd_shuffle_xor(v,shift);\n"
    "#ifdef MOE_T1_BIN_MAJOR\n"
    "   if(lane==0u) ys[slot*2304u+group*128u+r0+r]=v*scale[r];\n"
    "#else\n"
    "   if(lane==0u) y[slot*2304u+group*128u+r0+r]=v*scale[r];\n"
    "#endif\n"
    "  }\n"
    " }\n"
    "}\n";

#undef MOE_T1_CASE
#undef MOE_T1_SLAB
#endif
