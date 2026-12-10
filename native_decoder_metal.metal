#include <metal_stdlib>
using namespace metal;
struct DecoderConfig { uint rows,width,span_rows,blocks,queries,rank,weighted; float eps; };

inline float decoder_inverse(device const float *row, uint width, float eps) {
    #pragma clang fp contract(off)
    float sum=0;
    for (uint i=0;i<width;++i) sum+=row[i]*row[i];
    return 1.0f/sqrt(sum/float(width)+eps);
}
kernel void native_decoder_copy(device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]], constant DecoderConfig &c [[buffer(8)]],
    uint i [[thread_position_in_grid]]) { if (i<c.rows*c.width) out[i]=x[i]; }
kernel void native_decoder_add(device const float *x [[buffer(0)]],
    device const float *y [[buffer(1)]], device float *out [[buffer(2)]],
    constant DecoderConfig &c [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i<c.rows*c.width) out[i]=x[i]+y[i];
}
kernel void native_decoder_rms(device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant DecoderConfig &c [[buffer(8)]], uint t [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (t>=c.rows) return;
    x+=t*c.width; out+=t*c.width;
    float inv=decoder_inverse(x,c.width,c.eps);
    for (uint i=0;i<c.width;++i) out[i]=x[i]*inv*(c.weighted?weight[i]:1.0f);
}
#ifdef __METAL_VERSION__
// One 128-thread group per row, four 32-lane SIMD groups.
// The FP32 reduction order differs from decoder_inverse's serial sum.
kernel void native_decoder_rms_simd(device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant DecoderConfig &c [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    x+=t*c.width; out+=t*c.width;
    threadgroup float sums[4];
    threadgroup float inverse;
    float sum=0;
    for (ulong i=lane;i<c.width;i+=128) sum+=x[i]*x[i];
    sum=simd_sum(sum);
    if (simd_lane==0) sums[group]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane==0) {
        float total=(sums[0]+sums[1])+(sums[2]+sums[3]);
        inverse=1.0f/sqrt(total/float(c.width)+c.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ulong i=lane;i<c.width;i+=128)
        out[i]=x[i]*inverse*(c.weighted?weight[i]:1.0f);
}

// Same 128-thread reduction and product order as native_decoder_rms_simd.
// Specializing the loop bounds lets each thread retain its 18 values.
kernel void native_decoder_rms_cached_2304(device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant DecoderConfig &c [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    x+=size_t(t)*2304; out+=size_t(t)*2304;
    threadgroup float sums[4];
    threadgroup float inverse;
    float values[18], sum=0;
    #pragma unroll
    for (uint i=0;i<18;++i) {
        values[i]=x[lane+i*128];
        sum+=values[i]*values[i];
    }
    sum=simd_sum(sum);
    if (simd_lane==0) sums[group]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane==0) {
        float total=(sums[0]+sums[1])+(sums[2]+sums[3]);
        inverse=1.0f/sqrt(total/float(c.width)+c.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i=0;i<18;++i) {
        uint h=lane+i*128;
        out[h]=values[i]*inverse*(c.weighted?weight[h]:1.0f);
    }
}

// MLX rms_single_row layout: four contiguous values per thread and 18
// SIMD groups. The reduction and reciprocal square root differ from the
// original native SIMD kernel, so this is a separate experimental mode.
kernel void native_decoder_rms_cached_mlx_2304(device const float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant DecoderConfig &c [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    x+=size_t(t)*2304+lane*4; out+=size_t(t)*2304+lane*4;
    threadgroup float sums[18];
    threadgroup float inverse;
    float values[4], sum=0;
    #pragma unroll
    for (uint i=0;i<4;++i) {
        values[i]=x[i];
        sum+=values[i]*values[i];
    }
    sum=simd_sum(sum);
    if (simd_lane==0) sums[group]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group==0) {
        float total=simd_sum(simd_lane<18?sums[simd_lane]:0.0f);
        if (simd_lane==0) inverse=metal::precise::rsqrt(total/float(c.width)+c.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i=0;i<4;++i)
        out[i]=values[i]*inverse*(c.weighted?weight[lane*4+i]:1.0f);
}
#endif
inline device const float *decoder_state(device const float *blocks,
    device const float *partial, constant DecoderConfig &c, uint s, uint t) {
    return s==c.blocks ? partial+t*c.width : blocks+(s*c.span_rows+t)*c.width;
}
kernel void native_decoder_depth_scores(device const float *blocks [[buffer(0)]],
    device const float *partial [[buffer(1)]], device const float *query [[buffer(2)]],
    device float *scratch [[buffer(3)]], constant DecoderConfig &c [[buffer(8)]],
    uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    uint states=c.blocks+1;
    if (i>=c.queries*c.rows*states) return;
    uint s=i%states, t=i/states%c.rows, q=i/states/c.rows;
    device const float *row=decoder_state(blocks,partial,c,s,t);
    float inv=decoder_inverse(row,c.width,1e-6f), dot=0;
    for (uint h=0;h<c.width;++h) dot+=query[q*c.width+h]*(row[h]*inv);
    scratch[2ul*i]=dot*(1.0f/sqrt(float(c.width)));
    scratch[2ul*i+1]=inv;
}
kernel void native_decoder_depth_blend(device const float *blocks [[buffer(0)]],
    device const float *partial [[buffer(1)]], device const float *scratch [[buffer(3)]],
    device float *out [[buffer(4)]], constant DecoderConfig &c [[buffer(8)]],
    uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (i>=c.queries*c.rows*c.width) return;
    uint h=i%c.width,t=i/c.width%c.rows,q=i/c.width/c.rows,states=c.blocks+1;
    scratch+=2ul*(q*c.rows+t)*states;
    float maximum=-INFINITY, total=0, value=0;
    for (uint s=0;s<states;++s) maximum=fmax(maximum,scratch[2ul*s]);
    for (uint s=0;s<states;++s) total+=exp(scratch[2ul*s]-maximum);
    for (uint s=0;s<states;++s) {
        float weight=exp(scratch[2ul*s]-maximum)/total;
        value+=weight*(decoder_state(blocks,partial,c,s,t)[h]*scratch[2ul*s+1]);
    }
    out[(q*c.span_rows+t)*c.width+h]=value;
}
/* Prepare weights once per query/row, replacing only the score slots.
 * Inverses and the ordered blend products remain unchanged. */
kernel void native_decoder_depth_prepare(device float *scratch [[buffer(3)]],
    constant DecoderConfig &c [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (i>=c.queries*c.rows) return;
    uint states=c.blocks+1;
    scratch+=2ul*i*states;
    float maximum=-INFINITY,total=0;
    for (uint s=0;s<states;++s) maximum=fmax(maximum,scratch[2ul*s]);
    for (uint s=0;s<states;++s) total+=exp(scratch[2ul*s]-maximum);
    for (uint s=0;s<states;++s) scratch[2ul*s]=exp(scratch[2ul*s]-maximum)/total;
}
kernel void native_decoder_depth_blend_prepared(device const float *blocks [[buffer(0)]],
    device const float *partial [[buffer(1)]], device const float *scratch [[buffer(3)]],
    device float *out [[buffer(4)]], constant DecoderConfig &c [[buffer(8)]],
    uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (i>=c.queries*c.rows*c.width) return;
    uint h=i%c.width,t=i/c.width%c.rows,q=i/c.width/c.rows,states=c.blocks+1;
    scratch+=2ul*(q*c.rows+t)*states;
    float value=0;
    for (uint s=0;s<c.blocks;++s)
        value+=scratch[2ul*s]*(blocks[(s*c.span_rows+t)*c.width+h]*scratch[2ul*s+1]);
    value+=scratch[2ul*c.blocks]*(partial[t*c.width+h]*scratch[2ul*c.blocks+1]);
    out[(q*c.span_rows+t)*c.width+h]=value;
}
#ifdef __METAL_VERSION__
/* Bridge make_depth_kernel arithmetic: one 256-thread group per token.
 * Each lane keeps nine channels per query and per current state. Inverse
 * RMS is computed once per state and applied after the dot reduction.
 * Retain the last (partial) row through the blend; reload earlier states to
 * avoid keeping up to 72 additional floats live across the barriers. */
template<uint Q>
inline void decoder_depth_fused(device const float *blocks,
    device const float *partial, device const float *query, device float *out,
    constant DecoderConfig &c, uint t, uint tid, uint lane, uint simd,
    threadgroup float (&ss)[8][8], threadgroup float (&dp)[8][4][8],
    threadgroup float (&weights)[4][8]) {
    #pragma clang fp contract(off)
    float qv[Q][9], sv[9];
    for (uint q=0;q<Q;++q)
        for (uint e=0;e<9;++e) qv[q][e]=query[q*2304+tid+e*256];
    uint states=c.blocks+1;
    for (uint s=0;s<states;++s) {
        device const float *row=decoder_state(blocks,partial,c,s,t);
        float sum=0;
        for (uint e=0;e<9;++e) {
            sv[e]=row[tid+e*256];
            sum+=sv[e]*sv[e];
        }
        sum=simd_sum(sum);
        if (lane==0) ss[s][simd]=sum;
        for (uint q=0;q<Q;++q) {
            float dot=0;
            for (uint e=0;e<9;++e) dot+=sv[e]*qv[q][e];
            dot=simd_sum(dot);
            if (lane==0) dp[s][q][simd]=dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid==0) {
        float inv[8];
        for (uint s=0;s<states;++s) {
            float sum=0;
            for (uint i=0;i<8;++i) sum+=ss[s][i];
            inv[s]=metal::precise::rsqrt(sum/2304.0f+1e-6f);
        }
        for (uint q=0;q<Q;++q) {
            float score[8], maximum=-INFINITY;
            for (uint s=0;s<states;++s) {
                float dot=0;
                for (uint i=0;i<8;++i) dot+=dp[s][q][i];
                score[s]=dot*inv[s]/48.0f;
                maximum=max(maximum,score[s]);
            }
            float total=0;
            for (uint s=0;s<states;++s) {
                score[s]=metal::precise::exp(score[s]-maximum);
                total+=score[s];
            }
            for (uint s=0;s<states;++s) weights[q][s]=score[s]/total*inv[s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[Q][9]={};
    for (uint s=0;s<c.blocks;++s) {
        device const float *row=decoder_state(blocks,partial,c,s,t);
        for (uint e=0;e<9;++e) {
            float v=row[tid+e*256];
            for (uint q=0;q<Q;++q) acc[q][e]+=weights[q][s]*v;
        }
    }
    for (uint q=0;q<Q;++q)
        for (uint e=0;e<9;++e) {
            acc[q][e]+=weights[q][c.blocks]*sv[e];
            out[(q*c.span_rows+t)*2304+tid+e*256]=acc[q][e];
        }
}
kernel void native_decoder_depth_fused(device const float *blocks [[buffer(0)]],
    device const float *partial [[buffer(1)]], device const float *query [[buffer(2)]],
    device float *out [[buffer(4)]], constant DecoderConfig &c [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ss[8][8], dp[8][4][8], weights[4][8];
    // Uniform selection keeps per-lane register arrays specialized for Q.
    switch (c.queries) {
    case 1: decoder_depth_fused<1>(blocks,partial,query,out,c,t,tid,lane,simd,ss,dp,weights); break;
    case 2: decoder_depth_fused<2>(blocks,partial,query,out,c,t,tid,lane,simd,ss,dp,weights); break;
    case 3: decoder_depth_fused<3>(blocks,partial,query,out,c,t,tid,lane,simd,ss,dp,weights); break;
    case 4: decoder_depth_fused<4>(blocks,partial,query,out,c,t,tid,lane,simd,ss,dp,weights); break;
    }
}
/* One complete SIMD group per score; normalize before the dot to preserve
 * the FP32 per-element operations of the ordered implementation. */
kernel void native_decoder_depth_scores_simd(device const float *blocks [[buffer(0)]],
    device const float *partial [[buffer(1)]], device const float *query [[buffer(2)]],
    device float *scratch [[buffer(3)]], constant DecoderConfig &c [[buffer(8)]],
    uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp contract(off)
    uint states=c.blocks+1;
    uint s=i%states, t=i/states%c.rows, q=i/states/c.rows;
    device const float *row=decoder_state(blocks,partial,c,s,t);
    float sum=0;
    for (ulong h=lane;h<c.width;h+=32) sum+=row[h]*row[h];
    float inv=1.0f/sqrt(simd_sum(sum)/float(c.width)+1e-6f), dot=0;
    for (ulong h=lane;h<c.width;h+=32) dot+=query[q*c.width+h]*(row[h]*inv);
    float score=simd_sum(dot)*(1.0f/sqrt(float(c.width)));
    if (lane==0) {
        scratch[2ul*i]=score;
        scratch[2ul*i+1]=inv;
    }
}
/* One SIMD group per contiguous 32-column tile. Each lane contributes a
 * score to softmax and broadcasts its weight to all output columns. */
kernel void native_decoder_depth_blend_simd(device const float *blocks [[buffer(0)]],
    device const float *partial [[buffer(1)]], device const float *scratch [[buffer(3)]],
    device float *out [[buffer(4)]], constant DecoderConfig &c [[buffer(8)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp contract(off)
    uint tiles=(c.width-1)/32+1, states=c.blocks+1;
    ulong h=32ul*(tile%tiles)+lane;
    uint t=tile/tiles%c.rows, q=tile/tiles/c.rows;
    scratch+=2ul*(q*c.rows+t)*states;
    float maximum=-INFINITY;
    for (ulong s=lane;s<states;s+=32) maximum=fmax(maximum,scratch[2ul*s]);
    maximum=simd_max(maximum);
    float total=0;
    for (ulong s=lane;s<states;s+=32) total+=exp(scratch[2ul*s]-maximum);
    total=simd_sum(total);
    float value=0;
    for (ulong base=0;base<states;base+=32) {
        ulong s=base+lane;
        float weight=s<states?exp(scratch[2ul*s]-maximum)/total:0;
        for (uint k=0;k<32 && base+k<states;++k) {
            float w=simd_shuffle(weight,k);
            if (h<c.width)
                value+=w*(decoder_state(blocks,partial,c,uint(base+k),t)[h]*scratch[2ul*(base+k)+1]);
        }
    }
    if (h<c.width) out[(q*c.span_rows+t)*c.width+h]=value;
}
/* Preserve the existing SIMD softmax lane assignment and reduction order,
 * but perform it once rather than independently for every column tile. */
kernel void native_decoder_depth_prepare_simd(device float *scratch [[buffer(3)]],
    constant DecoderConfig &c [[buffer(8)]], uint i [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp contract(off)
    uint states=c.blocks+1;
    scratch+=2ul*i*states;
    float maximum=-INFINITY;
    for (ulong s=lane;s<states;s+=32) maximum=fmax(maximum,scratch[2ul*s]);
    maximum=simd_max(maximum);
    float total=0;
    for (ulong s=lane;s<states;s+=32) total+=exp(scratch[2ul*s]-maximum);
    total=simd_sum(total);
    for (ulong s=lane;s<states;s+=32) scratch[2ul*s]=exp(scratch[2ul*s]-maximum)/total;
}
#endif
inline float decoder_bf16(ushort x) { return as_type<float>(uint(x)<<16); }
inline float decoder_message_square_lane(device const float *x,uint width,uint lane) {
    #pragma clang fp contract(off)
    float sum=0;
    for (uint i=lane;i<width;i+=32) sum+=x[i]*x[i];
    return sum;
}
inline float decoder_message_project_lane(device const float *x,device const ushort *w,
    uint width,uint lane) {
    #pragma clang fp contract(off)
    float sum0=0,sum1=0,sum2=0,sum3=0;
    uint groups=width/128;
    for (uint g=0;g<groups;++g) {
        uint i=g*128+lane;
        sum0+=x[i]*decoder_bf16(w[i]);
        sum1+=x[i+32]*decoder_bf16(w[i+32]);
        sum2+=x[i+64]*decoder_bf16(w[i+64]);
        sum3+=x[i+96]*decoder_bf16(w[i+96]);
    }
    uint tail=width%128;
    for (uint i=lane;i<tail;i+=32)
        sum0+=x[groups*128+i]*decoder_bf16(w[groups*128+i]);
    return (sum0+sum1)+(sum2+sum3);
}
struct DecoderMessagePair { float forget,message; };
inline DecoderMessagePair decoder_message_gate_lane(device const float *x,
    device const ushort *forget,device const ushort *message,uint width,uint lane) {
    #pragma clang fp contract(off)
    DecoderMessagePair sum={0,0};
    for (uint i=lane;i<width;i+=32) {
        float value=x[i];
        sum.forget+=value*decoder_bf16(forget[i]);
        sum.message+=value*decoder_bf16(message[i]);
    }
    return sum;
}
/* The checkpoint rank is commonly 64: each lane visits exactly two values.
 * Keep the zero-started, sequential accumulators, including signed-zero
 * behavior, and retain the generic loop for all other ranks. */
inline DecoderMessagePair decoder_message_gate_lane_rank64(device const float *x,
    device const ushort *forget,device const ushort *message,uint width,uint lane) {
    #pragma clang fp contract(off)
    if (width!=64) return decoder_message_gate_lane(x,forget,message,width,lane);
    DecoderMessagePair sum={0,0};
    float first=x[lane], second=x[lane+32];
    sum.forget+=first*decoder_bf16(forget[lane]);
    sum.message+=first*decoder_bf16(message[lane]);
    sum.forget+=second*decoder_bf16(forget[lane+32]);
    sum.message+=second*decoder_bf16(message[lane+32]);
    return sum;
}
#ifdef __METAL_VERSION__
kernel void native_decoder_message_cat(device const float *x [[buffer(0)]],
    device const float *m [[buffer(1)]],device float *cat [[buffer(5)]],
    constant DecoderConfig &c [[buffer(8)]],uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (t>=c.rows) return;
    x+=t*c.width; m+=t*c.width; cat+=t*2*c.width;
    float xs=simd_sum(decoder_message_square_lane(x,c.width,lane));
    float ms=simd_sum(decoder_message_square_lane(m,c.width,lane));
    float xi=1.0f/sqrt(xs/float(c.width)+1e-6f);
    float mi=1.0f/sqrt(ms/float(c.width)+1e-6f);
    for (uint h=lane;h<c.width;h+=32) {
        cat[h]=x[h]*xi; cat[c.width+h]=m[h]*mi;
    }
}
kernel void native_decoder_message_down(device const ushort *w [[buffer(2)]],
    device const float *cat [[buffer(5)]], device float *down [[buffer(6)]],
    constant DecoderConfig &c [[buffer(8)]],uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
    uint i=group*groups+simd;
    if (i>=c.rows*c.rank) return;
    float sum=simd_sum(decoder_message_project_lane(cat+i/c.rank*2*c.width,
        w+i%c.rank*2*c.width,2*c.width,lane));
    if (lane==0) down[i]=sum;
}
kernel void native_decoder_message_blend(device const float *x [[buffer(0)]],
    device const float *m [[buffer(1)]],device const ushort *forget [[buffer(3)]],
    device const ushort *message [[buffer(4)]],device const float *down [[buffer(6)]],
    device float *out [[buffer(7)]],constant DecoderConfig &c [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],uint groups [[simdgroups_per_threadgroup]]) {
    #pragma clang fp contract(off)
    uint i=group*groups+simd;
    if (i>=c.rows*c.width) return;
    uint h=i%c.width,t=i/c.width;
    DecoderMessagePair pair=decoder_message_gate_lane(down+t*c.rank,forget+h*c.rank,
        message+h*c.rank,c.rank,lane);
    float fg=simd_sum(pair.forget),mg=simd_sum(pair.message);
    if (lane==0) out[i]=(1.0f-tanh(fg))*x[i]+tanh(mg)*m[i];
}
kernel void native_decoder_message_blend_rank64(device const float *x [[buffer(0)]],
    device const float *m [[buffer(1)]],device const ushort *forget [[buffer(3)]],
    device const ushort *message [[buffer(4)]],device const float *down [[buffer(6)]],
    device float *out [[buffer(7)]],constant DecoderConfig &c [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],uint groups [[simdgroups_per_threadgroup]]) {
    #pragma clang fp contract(off)
    uint i=group*groups+simd;
    if (i>=c.rows*c.width) return;
    uint h=i%c.width,t=i/c.width;
    DecoderMessagePair pair=decoder_message_gate_lane_rank64(down+t*c.rank,forget+h*c.rank,
        message+h*c.rank,c.rank,lane);
    float fg=simd_sum(pair.forget),mg=simd_sum(pair.message);
    if (lane==0) out[i]=(1.0f-tanh(fg))*x[i]+tanh(mg)*m[i];
}
#else
/* Offline shader harness: emulate a SIMD reduction over the same lane work. */
inline float decoder_message_sum(float values[32]) {
    for (uint stride=16;stride;stride/=2)
        for (uint lane=0;lane<stride;++lane) values[lane]+=values[lane+stride];
    return values[0];
}
inline float decoder_message_inverse(device const float *x,uint width) {
    float values[32];
    for (uint lane=0;lane<32;++lane)
        values[lane]=decoder_message_square_lane(x,width,lane);
    return 1.0f/sqrt(decoder_message_sum(values)/float(width)+1e-6f);
}
inline float decoder_message_project(device const float *x,device const ushort *w,uint width) {
    float values[32];
    for (uint lane=0;lane<32;++lane)
        values[lane]=decoder_message_project_lane(x,w,width,lane);
    return decoder_message_sum(values);
}
kernel void native_decoder_message_cat(device const float *x [[buffer(0)]],
    device const float *m [[buffer(1)]],device float *cat [[buffer(5)]],
    constant DecoderConfig &c [[buffer(8)]],uint t [[thread_position_in_grid]]) {
    if (t>=c.rows) return;
    x+=t*c.width; m+=t*c.width; cat+=t*2*c.width;
    float xi=decoder_message_inverse(x,c.width),mi=decoder_message_inverse(m,c.width);
    for (uint h=0;h<c.width;++h) { cat[h]=x[h]*xi; cat[c.width+h]=m[h]*mi; }
}
kernel void native_decoder_message_down(device const ushort *w [[buffer(2)]],
    device const float *cat [[buffer(5)]], device float *down [[buffer(6)]],
    constant DecoderConfig &c [[buffer(8)]],uint i [[thread_position_in_grid]]) {
    if (i<c.rows*c.rank) down[i]=decoder_message_project(cat+i/c.rank*2*c.width,
        w+i%c.rank*2*c.width,2*c.width);
}
kernel void native_decoder_message_blend(device const float *x [[buffer(0)]],
    device const float *m [[buffer(1)]],device const ushort *forget [[buffer(3)]],
    device const ushort *message [[buffer(4)]],device const float *down [[buffer(6)]],
    device float *out [[buffer(7)]],constant DecoderConfig &c [[buffer(8)]],
    uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (i>=c.rows*c.width) return;
    uint h=i%c.width,t=i/c.width;
    float forget_lanes[32],message_lanes[32];
    for (uint lane=0;lane<32;++lane) {
        DecoderMessagePair pair=decoder_message_gate_lane(down+t*c.rank,forget+h*c.rank,
            message+h*c.rank,c.rank,lane);
        forget_lanes[lane]=pair.forget; message_lanes[lane]=pair.message;
    }
    float fg=tanh(decoder_message_sum(forget_lanes));
    float mg=tanh(decoder_message_sum(message_lanes));
    out[i]=(1.0f-fg)*x[i]+mg*m[i];
}
#endif

#ifdef __METAL_VERSION__
/* Standalone FP16 message experiment, width 2304 and rank 64. The two
 * normalization kernels reproduce the accepted single-row RMS geometry:
 * four adjacent values per thread, then two SIMD reductions (18 groups). */
inline float decoder_message_half_inverse(float sum, float eps,
    threadgroup float *sums, threadgroup float &inverse, uint lane, uint simd) {
    sum=simd_sum(sum);
    if (simd==0) sums[lane]=0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane==0) sums[simd]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd==0) {
        sum=simd_sum(sums[lane]);
        if (lane==0) inverse=metal::precise::rsqrt(sum/2304.0f+eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return inverse;
}
kernel void native_decoder_message_half_cat(device const float *x [[buffer(0)]],
    device const float *m [[buffer(1)]], device half *cat [[buffer(5)]],
    constant DecoderConfig &c [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint row=group/2, kind=group%2;
    device const float *input=(kind?m:x)+row*c.width+4*tid;
    float values[4], sum=0;
    for (uint i=0;i<4;++i) { values[i]=input[i]; sum+=values[i]*values[i]; }
    threadgroup float sums[32], inverse;
    float inv=decoder_message_half_inverse(sum,1e-6f,sums,inverse,lane,simd);
    for (uint i=0;i<4;++i) cat[group*c.width+4*tid+i]=half(values[i]*inv);
}
/* Adjacent four-element loads; FP32 accumulation and an explicit shuffle
 * tree within each output's lane partition. Half stores round each GEMV
 * result before the next operation. Multiple outputs share each SIMD group. */
/* Match MLX's single-vector geometry for these shapes: down uses eight
 * K partitions, each with a full SIMD group and four output rows; up
 * uses four lanes per output tile of four rows. */
template<uint Width>
inline void decoder_message_half_accumulate(device const half *x, device const half *w,
    uint first, uint base, thread float *accum) {
    float4 v=float4(*(device const half4 *)(x+base));
    for (uint o=0;o<4;++o) {
        float4 a=float4(*(device const half4 *)(w+(first+o)*Width+base));
        for (uint i=0;i<4;++i) accum[o]=fma(a[i],v[i],accum[o]);
    }
}
kernel void native_decoder_message_half_down(device const half *w [[buffer(2)]],
    device const half *cat [[buffer(5)]], device half *down [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row=group/16, first=(group%16)*4;
    float accum[4]={0};
    for (uint base=(simd*32+lane)*4;base<4608;base+=1024)
        decoder_message_half_accumulate<4608>(cat+row*4608,w,first,base,accum);
    threadgroup float partial[8][4];
    for (uint o=0;o<4;++o) {
        for (uint delta=16;delta;delta/=2) accum[o]+=simd_shuffle_down(accum[o],delta);
        if (lane==0) partial[simd][o]=accum[o];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd==0 && lane==0) for (uint o=0;o<4;++o) {
        for (uint i=1;i<8;++i) accum[o]+=partial[i][o];
        down[row*64+first+o]=half(accum[o]);
    }
}
kernel void native_decoder_message_half_up(device const half *w [[buffer(3)]],
    device half *gates [[buffer(5)]], device const half *down [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=group/144, first=(group%144)*32+(lane/4)*4;
    float accum[4]={0};
    for (uint base=(lane%4)*4;base<64;base+=16)
        decoder_message_half_accumulate<64>(down+row*64,w,first,base,accum);
    for (uint o=0;o<4;++o) {
        for (uint delta=2;delta;delta/=2) accum[o]+=simd_shuffle_down(accum[o],delta);
        if (lane%4==0) gates[row*4608+first+o]=half(accum[o]);
    }
}
kernel void native_decoder_message_half_norm(device const float *x [[buffer(0)]],
    device const float *m [[buffer(1)]], device const float *weight [[buffer(4)]],
    device const half *gates [[buffer(5)]], device float *out [[buffer(7)]],
    constant DecoderConfig &c [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    x+=row*c.width; m+=row*c.width; gates+=row*2*c.width; out+=row*c.width;
    float values[4], sum=0;
    for (uint i=0;i<4;++i) {
        uint h=4*tid+i;
        float fg=metal::precise::tanh(float(gates[h]));
        float mg=metal::precise::tanh(float(gates[c.width+h]));
        values[i]=(1.0f-fg)*x[h]+mg*m[h];
        sum+=values[i]*values[i];
    }
    threadgroup float sums[32], inverse;
    float inv=decoder_message_half_inverse(sum,c.eps,sums,inverse,lane,simd);
    for (uint i=0;i<4;++i) out[4*tid+i]=weight[4*tid+i]*(values[i]*inv);
}
#endif
