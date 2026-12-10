#include <metal_stdlib>
using namespace metal;
struct Config {
    uint tokens, heads, kv_heads, dim;
    uint capacity, origin, old, position0;
    uint window, rel_extent, rel_dim;
    float scale;
    uint align_rows;
};

inline uint row_end(constant Config &c, uint row) {
    return c.old+row+1;
}

inline uint row_begin(constant Config &c, uint row) {
    uint end=row_end(c,row);
    return c.window && end>c.window ? end-c.window : 0;
}

// Avoid unsigned overflow when wrapping the physical index.
inline uint physical(uint chronological, constant Config &c) {
    uint remaining = c.capacity-c.origin;
    return chronological < remaining ? c.origin+chronological : chronological-remaining;
}

kernel void native_kv_append(device half *cache_k [[buffer(1)]],
    device half *cache_v [[buffer(2)]], device const half *tail_k [[buffer(3)]],
    device const half *tail_v [[buffer(4)]], constant Config &c [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (group.x >= c.kv_heads || group.y >= c.tokens || c.old > c.capacity ||
        c.tokens > c.capacity-c.old || c.origin >= c.capacity) return;
    uint src=(group.y*c.kv_heads+group.x)*c.dim;
    uint dst=(group.x*c.capacity+physical(c.old+group.y,c))*c.dim;
    for (uint d=lane; d<c.dim; d+=32) {
        cache_k[dst+d]=tail_k[src+d];
        cache_v[dst+d]=tail_v[src+d];
    }
}

kernel void native_kv_attention(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *sinks [[buffer(5)]], device const float *relative [[buffer(6)]],
    device const float *weight [[buffer(7)]], device float *output [[buffer(8)]],
    constant Config &c [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    if (group.x >= c.heads || group.y >= c.tokens || c.old > c.capacity ||
        c.origin >= c.capacity) return;
    uint row=group.y*c.heads+group.x;
    uint kvhead=group.x/(c.heads/c.kv_heads), width=c.dim/32;
    uint base=row*c.dim+lane*width;
    float4 query=0.0f, sum=0.0f;
    for (uint d=0; d<width; ++d) query[d]=q[base+d];
    float maximum=-INFINITY, total=0.0f;
    // Same register recurrence as stream_gqa_simd_source, one ordered
    // chronological stream per query head, natural exponential domain.
    uint end=c.align_rows?row_end(c,group.y):c.old+c.tokens;
    for (uint j=c.align_rows?row_begin(c,group.y):0; j<end; ++j) {
        int distance=int(c.position0+group.y)-int(c.position0-c.old+j);
        // Keep the accepted finite mask sentinel, including its contribution
        // to the recurrence. No current/future tail is ever committed here.
        bool prefix=j<c.old;
        uint address=prefix ? (kvhead*c.capacity+physical(j,c))*c.dim :
            ((j-c.old)*c.kv_heads+kvhead)*c.dim;
        address+=lane*width;
        float4 value=0.0f;
        for (uint d=0; d<width; ++d) value[d]=float(prefix?cache_v[address+d]:tail_v[address+d]);
        float score=-1e9f;
        if (distance>=0 && (!c.window || uint(distance)<c.window)) {
            float4 key=0.0f;
            for (uint d=0; d<width; ++d) key[d]=float(prefix?cache_k[address+d]:tail_k[address+d]);
            float bias=0.0f;
            if (uint(distance)<c.rel_extent) {
                for (uint d=lane; d<c.rel_dim; d+=32)
                    bias+=relative[row*c.rel_dim+d]*weight[uint(distance)*c.rel_dim+d];
            }
            float product=width==2 ? dot(query.xy,key.xy) : dot(query,key);
            score=simd_sum(product*c.scale+bias);
        }
        float next=max(maximum,score);
        float factor=maximum==next?1.0f:precise::exp(maximum-next);
        float p=precise::exp(score-next);
        sum=sum*factor+value*p;
        total=total*factor+p;
        maximum=next;
    }
    // Learned sink has no value; add exactly once after the stream.
    float sink=sinks[row], final_max=max(maximum,sink);
    float factor=precise::exp(maximum-final_max);
    total=precise::exp(sink-final_max)+total*factor;
    sum=sum*factor;
    for (uint d=0; d<width; ++d) output[base+d]=sum[d]/total;
}

// Compact graph attention: separate score, SIMD softmax, and chronological
// value reduction. Each head owns a small threadgroup probability table.
kernel void native_kv_compact(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *sinks [[buffer(5)]], device const float *relative [[buffer(6)]],
    device const float *weight [[buffer(7)]], device float *output [[buffer(8)]],
    constant Config &c [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint lane=tid%32, simd=tid/32, row=group.y*c.heads+group.x;
    uint kvhead=group.x/(c.heads/c.kv_heads);
    uint begin=c.align_rows?row_begin(c,group.y):0;
    uint keys=c.align_rows?row_end(c,group.y)-begin:c.old+c.tokens;
    if (c.align_rows && keys>64) return;
    threadgroup float probabilities[64];
    for (uint i=simd; i<keys; i+=4) {
        uint j=begin+i;
        int distance=int(c.old+group.y)-int(j);
        float score=-1e9f;
        if (distance>=0 && (!c.window || uint(distance)<c.window)) {
            bool prefix=j<c.old;
            uint address=prefix?(kvhead*c.capacity+physical(j,c))*c.dim:
                ((j-c.old)*c.kv_heads+kvhead)*c.dim;
            float product=0.0f;
            for (uint d=lane; d<c.dim; d+=32)
                product+=q[row*c.dim+d]*float(prefix?cache_k[address+d]:tail_k[address+d]);
            product*=c.scale;
            if (uint(distance)<c.rel_extent)
                for (uint d=lane; d<c.rel_dim; d+=32)
                    product+=relative[row*c.rel_dim+d]*weight[uint(distance)*c.rel_dim+d];
            score=simd_sum(product);
        }
        if (lane==0) probabilities[i]=score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd==0) {
        float maximum=sinks[row];
        for (uint j=lane; j<keys; j+=32) maximum=max(maximum,probabilities[j]);
        maximum=simd_max(maximum);
        float total=lane==0?precise::exp(sinks[row]-maximum):0.0f;
        for (uint j=lane; j<keys; j+=32) {
            float p=precise::exp(probabilities[j]-maximum);
            probabilities[j]=p;
            total+=p;
        }
        total=simd_sum(total);
        for (uint j=lane; j<keys; j+=32) probabilities[j]/=total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<c.dim) {
        float sum=0.0f;
        for (uint i=0; i<keys; ++i) {
            uint j=begin+i;
            bool prefix=j<c.old;
            uint address=prefix?(kvhead*c.capacity+physical(j,c))*c.dim:
                ((j-c.old)*c.kv_heads+kvhead)*c.dim;
            sum+=probabilities[i]*float(prefix?cache_v[address+tid]:tail_v[address+tid]);
        }
        output[row*c.dim+tid]=sum;
    }
}

// Experimental global tier: duplicate the cold representation at append time.
// This avoids destructive migration on GPU failure or speculative rollback.
struct Tiers { uint recent, hot_capacity, cold_capacity, cold_len; };

inline uchar encode_tier_fp8(float x) {
    uint u=as_type<uint>(x), sign=(u>>24)&0x80u;
    float ax=fabs(x);
    if (!(ax<448.0f)) return ax>=448.0f?uchar(sign|0x7Eu):uchar(0u);
    if (ax<0.015625f) return uchar(sign|uint(rint(ax*512.0f)));
    uint ua=as_type<uint>(ax), lsb=(ua>>20)&1u;
    uint rounded=ua+0x7FFFFu+lsb;
    uint code=(((rounded>>23)-120u)<<3)|((rounded>>20)&7u);
    return uchar(sign|min(code,0x7Eu));
}
inline float decode_tier_fp8_bits(uchar c) {
    uint mag=uint(c)&127u;
    // Re-bias the E4M3 exponent to FP32 and shift its three fraction bits.
    uint normal=(mag<<20)+0x3c000000u;
    // All eight subnormal magnitudes are exact multiples of 2^-9.
    uint subnormal=as_type<uint>(float(mag&7u)*0.001953125f);
    uint bits=select(normal,subnormal,mag<8u)|(uint(c&128u)<<24);
    // Both reserved NaN codes map to positive zero in the original decoder.
    return as_type<float>(select(bits,0u,mag==127u));
}

template<bool branchless=false>
inline float decode_tier_fp8(uchar c) {
    if (branchless) return decode_tier_fp8_bits(c);
    uint mag=uint(c)&127u,e=mag>>3,m=mag&7u;
    if (mag==127u) return 0.0f;
    float x=e?ldexp(float(8u+m),int(e)-10):float(m)*0.001953125f;
    return c&128u?-x:x;
}

// Decode an aligned lane-wide byte vector via exact binary16 normals.
// Handle E4M3 subnormals in FP32 to avoid half-subnormal conversions.
template<typename Byte, typename Bits, typename Half, typename Float>
inline Float decode_tier_fp8_vector(Byte codes) {
    Bits mag=Bits(codes)&127u;
    Bits normal=(mag<<7)+0x2000u;
    Float value=select(Float(as_type<Half>(normal)),Float(mag&7u)*0.001953125f,mag<8u);
    value=select(value,-value,(codes&128u)!=0);
    return select(value,Float(0.0f),mag==127u);
}

template<uint width>
inline float4 load_tier_fp8_vector(device const uchar *data, uint address) {
    // dim is 64 or 128 and address includes lane*width, so both
    // vector sizes are naturally aligned in the head-major cold slab.
    if (width==2) {
        uchar2 codes=*reinterpret_cast<device const uchar2 *>(data+address);
        return float4(decode_tier_fp8_vector<uchar2,ushort2,half2,float2>(codes),0.0f,0.0f);
    }
    uchar4 codes=*reinterpret_cast<device const uchar4 *>(data+address);
    return decode_tier_fp8_vector<uchar4,ushort4,half4,float4>(codes);
}

// Physical run containing j: historical pre-wrap, historical post-wrap,
// or token-major tail. The next run resumes at the same interleaved j.
struct OrderedRun { uint end, address, stride; };
inline OrderedRun ordered_run(uint j, uint splits, uint kvhead, uint lane_offset,
    constant Config &c) {
    if (j>=c.old)
        return {c.old+c.tokens, ((j-c.old)*c.kv_heads+kvhead)*c.dim+lane_offset,
            splits*c.kv_heads*c.dim};
    uint wrap=c.capacity-c.origin;
    return {j<wrap?min(wrap,c.old):c.old,
        (kvhead*c.capacity+physical(j,c))*c.dim+lane_offset, splits*c.dim};
}

// Both slab layouts have a row stride divisible by width (2 or 4),
// and Metal binds all cache and tail buffers at offset zero. Convert each
// component to FP32 before the existing dot and softmax arithmetic.
template<uint width>
inline float4 load_ordered_half_vector(device const half *data, uint address) {
    if (width==2)
        return float4(float2(*reinterpret_cast<device const half2 *>(data+address)),0.0f,0.0f);
    return float4(*reinterpret_cast<device const half4 *>(data+address));
}

// Each SIMD group retains its own ascending interleaved key sequence,
// exactly like the ordered graph split. The ring and uncommitted tail
// remain separate; only compact FP32 online-softmax state is materialized.
template<uint partition, uint width, bool tiered=false, bool branchless=false, bool vector_history=false, bool segmented=false, bool vector_half=false>
inline void ordered_partial(device const float *q,
    device const half *cache_k, device const half *cache_v,
    device const half *tail_k, device const half *tail_v,
    device const float *relative, device const float *weight,
    constant Config &c, device float *partial, uint splits,
    uint3 group, uint lane, uint simd,
    device const uchar *cold_k=nullptr, device const uchar *cold_v=nullptr,
    Tiers tiers={}) {
    #pragma clang fp contract(off)
    static_assert(!vector_half || (segmented && !tiered), "FP16 vectors require segmented FP16 slabs");
    uint split=group.z*2+simd, row=group.y*c.heads+group.x*partition;
    uint kvhead=group.x*partition/(c.heads/c.kv_heads);
    float4 query[partition], sum[partition];
    float rel_query[partition], maximum[partition], total[partition];
    #pragma unroll
    for (uint h=0; h<partition; ++h) {
        query[h]=sum[h]=0.0f;
        for (uint d=0; d<width; ++d) query[h][d]=q[(row+h)*c.dim+lane*width+d];
        rel_query[h]=lane<c.rel_dim?relative[(row+h)*c.rel_dim+lane]:0.0f;
        maximum[h]=-INFINITY;
        total[h]=0.0f;
    }
    uint valid_end=c.old+group.y+1;
    uint valid_begin=c.window && c.window<valid_end?valid_end-c.window:0;
    if (c.align_rows && valid_end-valid_begin<=64) return;
    uint end=c.align_rows?valid_end:c.old+c.tokens;
    for (uint j=(c.align_rows?valid_begin:0)+split; j<end;) {
        OrderedRun run=segmented?ordered_run(j,splits,kvhead,lane*width,c):
            OrderedRun{end,0,0};
        run.end=min(run.end,end);
        bool run_prefix=j<c.old;
        device const half *run_k=run_prefix?cache_k:tail_k;
        device const half *run_v=run_prefix?cache_v:tail_v;
        for (; j<run.end; j+=splits,run.address+=run.stride) {
            bool prefix=segmented?run_prefix:j<c.old;
            bool cold=tiered && j<tiers.cold_len;
            uint address=segmented?run.address:prefix?(tiered ? (cold ? kvhead*tiers.cold_capacity+j :
                kvhead*tiers.hot_capacity+j%tiers.hot_capacity) :
                kvhead*c.capacity+physical(j,c))*c.dim:
                ((j-c.old)*c.kv_heads+kvhead)*c.dim;
            if (!segmented) address+=lane*width;
            float4 value=0.0f;
            if (vector_history && cold)
                value=load_tier_fp8_vector<width>(cold_v,address);
            else if (vector_half)
                value=load_ordered_half_vector<width>(run_v,address);
            else
                for (uint d=0; d<width; ++d) value[d]=cold?decode_tier_fp8<branchless>(cold_v[address+d]):float(segmented?run_v[address+d]:(prefix?cache_v[address+d]:tail_v[address+d]));
            float scores[3]={-1e9f,-1e9f,-1e9f};
            if (j-valid_begin<valid_end-valid_begin) {
                uint distance=valid_end-1-j;
                float4 key=0.0f;
                if (vector_history && cold)
                    key=load_tier_fp8_vector<width>(cold_k,address);
                else if (vector_half)
                    key=load_ordered_half_vector<width>(run_k,address);
                else
                    for (uint d=0; d<width; ++d) key[d]=cold?decode_tier_fp8<branchless>(cold_k[address+d]):float(segmented?run_k[address+d]:(prefix?cache_k[address+d]:tail_k[address+d]));
                float bias[3]={};
                if (distance<c.rel_extent) {
                    if (lane<c.rel_dim) {
                        float w=weight[distance*c.rel_dim+lane];
                        #pragma unroll
                        for (uint h=0; h<partition; ++h) bias[h]=rel_query[h]*w;
                    }
                    for (uint d=lane+32; d<c.rel_dim; d+=32) {
                        float w=weight[distance*c.rel_dim+d];
                        #pragma unroll
                        for (uint h=0; h<partition; ++h) bias[h]+=relative[(row+h)*c.rel_dim+d]*w;
                    }
                }
                #pragma unroll
                for (uint h=0; h<partition; ++h) {
                    float product=width==2?dot(query[h].xy,key.xy):dot(query[h],key);
                    scores[h]=simd_sum(product*c.scale+bias[h]);
                }
            }
            #pragma unroll
            for (uint h=0; h<partition; ++h) {
                float next=max(maximum[h],scores[h]);
                float factor=maximum[h]==next?1.0f:precise::exp(maximum[h]-next);
                float p=next==-INFINITY?0.0f:precise::exp(scores[h]-next);
                sum[h]=sum[h]*factor+value*p;
                total[h]=total[h]*factor+p;
                maximum[h]=next;
            }
        }
    }
    #pragma unroll
    for (uint h=0; h<partition; ++h) {
        uint state=(split*c.tokens*c.heads+row+h)*(c.dim+2);
        if (lane==0) {
            partial[state]=maximum[h];
            partial[state+1]=total[h];
        }
        for (uint d=0; d<width; ++d) partial[state+2+lane*width+d]=sum[h][d];
    }
}

kernel void native_kv_ordered_partial(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *relative [[buffer(6)]], device const float *weight [[buffer(7)]],
    constant Config &c [[buffer(9)]], device float *partial [[buffer(10)]],
    constant uint &splits [[buffer(11)]], constant uint &partition [[buffer(12)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (partition==3) {
        if (c.dim==128)
            ordered_partial<3,4>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
        else
            ordered_partial<3,2>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
    } else if (c.dim==128)
        ordered_partial<1,4>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
    else
        ordered_partial<1,2>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
}

kernel void native_kv_ordered_partial_segmented(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *relative [[buffer(6)]], device const float *weight [[buffer(7)]],
    constant Config &c [[buffer(9)]], device float *partial [[buffer(10)]],
    constant uint &splits [[buffer(11)]], constant uint &partition [[buffer(12)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (partition==3) {
        if (c.dim==128)
            ordered_partial<3,4,false,false,false,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
        else
            ordered_partial<3,2,false,false,false,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
    } else if (c.dim==128)
        ordered_partial<1,4,false,false,false,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
    else
        ordered_partial<1,2,false,false,false,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
}

kernel void native_kv_ordered_partial_vector_half(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *relative [[buffer(6)]], device const float *weight [[buffer(7)]],
    constant Config &c [[buffer(9)]], device float *partial [[buffer(10)]],
    constant uint &splits [[buffer(11)]], constant uint &partition [[buffer(12)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (partition==3) {
        if (c.dim==128)
            ordered_partial<3,4,false,false,false,true,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
        else
            ordered_partial<3,2,false,false,false,true,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
    } else if (c.dim==128)
        ordered_partial<1,4,false,false,false,true,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
    else
        ordered_partial<1,2,false,false,false,true,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd);
}

// Same interleaved reduction geometry, sourcing each chronological key
// from cold E4M3, hot FP16 ring, or the uncommitted FP16 tail.
template<bool branchless, bool vector_history=false>
inline void tiered_ordered_partial(device const float *q,
    device const half *cache_k, device const half *cache_v,
    device const half *tail_k, device const half *tail_v,
    device const float *relative, device const float *weight,
    constant Config &c, device const uchar *cold_k,
    device const uchar *cold_v, constant Tiers &tiers,
    device float *partial, constant uint &splits,
    constant uint &partition, uint3 group,
    uint lane, uint simd) {
    if (partition==3) {
        if (c.dim==128)
            ordered_partial<3,4,true,branchless,vector_history>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd,cold_k,cold_v,tiers);
        else
            ordered_partial<3,2,true,branchless,vector_history>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd,cold_k,cold_v,tiers);
    } else if (c.dim==128)
        ordered_partial<1,4,true,branchless,vector_history>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd,cold_k,cold_v,tiers);
    else
        ordered_partial<1,2,true,branchless,vector_history>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,partial,splits,group,lane,simd,cold_k,cold_v,tiers);
}
kernel void native_kv_tiered_ordered_partial(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *relative [[buffer(6)]], device const float *weight [[buffer(7)]],
    constant Config &c [[buffer(9)]], device const uchar *cold_k [[buffer(10)]],
    device const uchar *cold_v [[buffer(11)]], constant Tiers &tiers [[buffer(12)]],
    device float *partial [[buffer(13)]], constant uint &splits [[buffer(14)]],
    constant uint &partition [[buffer(15)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    tiered_ordered_partial<false>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,cold_k,cold_v,tiers,partial,splits,partition,group,lane,simd);
}

kernel void native_kv_tiered_ordered_partial_branchless(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *relative [[buffer(6)]], device const float *weight [[buffer(7)]],
    constant Config &c [[buffer(9)]], device const uchar *cold_k [[buffer(10)]],
    device const uchar *cold_v [[buffer(11)]], constant Tiers &tiers [[buffer(12)]],
    device float *partial [[buffer(13)]], constant uint &splits [[buffer(14)]],
    constant uint &partition [[buffer(15)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    tiered_ordered_partial<true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,cold_k,cold_v,tiers,partial,splits,partition,group,lane,simd);
}

kernel void native_kv_tiered_ordered_partial_vector_history(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *relative [[buffer(6)]], device const float *weight [[buffer(7)]],
    constant Config &c [[buffer(9)]], device const uchar *cold_k [[buffer(10)]],
    device const uchar *cold_v [[buffer(11)]], constant Tiers &tiers [[buffer(12)]],
    device float *partial [[buffer(13)]], constant uint &splits [[buffer(14)]],
    constant uint &partition [[buffer(15)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    tiered_ordered_partial<false,true>(q,cache_k,cache_v,tail_k,tail_v,relative,weight,c,cold_k,cold_v,tiers,partial,splits,partition,group,lane,simd);
}

kernel void native_kv_ordered_reduce(device const float *sinks [[buffer(5)]],
    device float *output [[buffer(8)]], constant Config &c [[buffer(9)]],
    device const float *partial [[buffer(10)]], constant uint &splits [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp contract(off)
    uint row=group.y*c.heads+group.x, width=c.dim/32;
    if (c.align_rows && row_end(c,group.y)-row_begin(c,group.y)<=64) return;
    float sink=sinks[row], maximum=sink;
    for (uint s=0; s<splits; ++s) {
        uint state=(s*c.tokens*c.heads+row)*(c.dim+2);
        maximum=max(maximum,partial[state]);
    }
    float total=sink==-INFINITY?0.0f:precise::exp(sink-maximum);
    float4 sum=0.0f;
    for (uint s=0; s<splits; ++s) {
        uint state=(s*c.tokens*c.heads+row)*(c.dim+2);
        float weight=partial[state+1];
        float factor=weight==0.0f?0.0f:precise::exp(partial[state]-maximum);
        float4 numerator=0.0f;
        for (uint d=0; d<width; ++d) numerator[d]=partial[state+2+lane*width+d];
        total+=weight*factor;
        sum+=numerator*factor;
    }
    for (uint d=0; d<width; ++d) output[row*c.dim+lane*width+d]=sum[d]/total;
}

kernel void native_kv_tiered_append(device half *cache_k [[buffer(1)]],
    device half *cache_v [[buffer(2)]], device const half *tail_k [[buffer(3)]],
    device const half *tail_v [[buffer(4)]], constant Config &c [[buffer(9)]],
    device uchar *cold_k [[buffer(10)]], device uchar *cold_v [[buffer(11)]],
    constant Tiers &tiers [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint j=c.old+group.y;
    uint src=(group.y*c.kv_heads+group.x)*c.dim;
    uint dst=(group.x*tiers.hot_capacity+j%tiers.hot_capacity)*c.dim;
    uint history=(group.x*tiers.cold_capacity+j)*c.dim;
    for (uint d=lane; d<c.dim; d+=32) {
        half k=tail_k[src+d], v=tail_v[src+d];
        cache_k[dst+d]=k;
        cache_v[dst+d]=v;
        if (j<tiers.cold_capacity) {
            cold_k[history+d]=encode_tier_fp8(float(k));
            cold_v[history+d]=encode_tier_fp8(float(v));
        }
    }
}

template<bool branchless>
inline void tiered_attention(device const float *q,
    device const half *cache_k, device const half *cache_v,
    device const half *tail_k, device const half *tail_v,
    device const float *sinks, device const float *relative,
    device const float *weight, device float *output,
    constant Config &c, uint2 group,
    uint lane,
    device const uchar *cold_k, device const uchar *cold_v,
    constant Tiers &tiers) {
    #pragma clang fp contract(off)
    if (group.x >= c.heads || group.y >= c.tokens || c.old > c.capacity ||
        c.origin >= c.capacity) return;
    if (c.align_rows==1 && row_end(c,group.y)>64) return;
    uint row=group.y*c.heads+group.x;
    uint kvhead=group.x/(c.heads/c.kv_heads), width=c.dim/32;
    uint base=row*c.dim+lane*width;
    float4 query=0.0f, sum=0.0f;
    for (uint d=0; d<width; ++d) query[d]=q[base+d];
    float maximum=-INFINITY, total=0.0f;
    // Same register recurrence as stream_gqa_simd_source, one ordered
    // chronological stream per query head, natural exponential domain.
    uint end=c.align_rows?row_end(c,group.y):c.old+c.tokens;
    for (uint j=0; j<end; ++j) {
        int distance=int(c.position0+group.y)-int(c.position0-c.old+j);
        // Keep the accepted finite mask sentinel, including its contribution
        // to the recurrence. No current/future tail is ever committed here.
        bool prefix=j<c.old;
        bool cold=j<tiers.cold_len;
        uint address=prefix ? (cold ? kvhead*tiers.cold_capacity+j :
            kvhead*tiers.hot_capacity+j%tiers.hot_capacity)*c.dim :
            ((j-c.old)*c.kv_heads+kvhead)*c.dim;
        address+=lane*width;
        float4 value=0.0f;
        for (uint d=0; d<width; ++d) value[d]=(cold?decode_tier_fp8<branchless>(cold_v[address+d]):float(prefix?cache_v[address+d]:tail_v[address+d]));
        float score=-1e9f;
        if (distance>=0 && (!c.window || uint(distance)<c.window)) {
            float4 key=0.0f;
            for (uint d=0; d<width; ++d) key[d]=(cold?decode_tier_fp8<branchless>(cold_k[address+d]):float(prefix?cache_k[address+d]:tail_k[address+d]));
            float bias=0.0f;
            if (uint(distance)<c.rel_extent) {
                for (uint d=lane; d<c.rel_dim; d+=32)
                    bias+=relative[row*c.rel_dim+d]*weight[uint(distance)*c.rel_dim+d];
            }
            float product=width==2 ? dot(query.xy,key.xy) : dot(query,key);
            score=simd_sum(product*c.scale+bias);
        }
        float next=max(maximum,score);
        float factor=maximum==next?1.0f:precise::exp(maximum-next);
        float p=precise::exp(score-next);
        sum=sum*factor+value*p;
        total=total*factor+p;
        maximum=next;
    }
    // Learned sink has no value; add exactly once after the stream.
    float sink=sinks[row], final_max=max(maximum,sink);
    float factor=precise::exp(maximum-final_max);
    total=precise::exp(sink-final_max)+total*factor;
    sum=sum*factor;
    for (uint d=0; d<width; ++d) output[base+d]=sum[d]/total;
}

kernel void native_kv_tiered_attention(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *sinks [[buffer(5)]], device const float *relative [[buffer(6)]],
    device const float *weight [[buffer(7)]], device float *output [[buffer(8)]],
    constant Config &c [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    device const uchar *cold_k [[buffer(10)]], device const uchar *cold_v [[buffer(11)]],
    constant Tiers &tiers [[buffer(12)]]) {
    tiered_attention<false>(q,cache_k,cache_v,tail_k,tail_v,sinks,relative,weight,output,c,group,lane,cold_k,cold_v,tiers);
}

kernel void native_kv_tiered_attention_branchless(device const float *q [[buffer(0)]],
    device const half *cache_k [[buffer(1)]], device const half *cache_v [[buffer(2)]],
    device const half *tail_k [[buffer(3)]], device const half *tail_v [[buffer(4)]],
    device const float *sinks [[buffer(5)]], device const float *relative [[buffer(6)]],
    device const float *weight [[buffer(7)]], device float *output [[buffer(8)]],
    constant Config &c [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    device const uchar *cold_k [[buffer(10)]], device const uchar *cold_v [[buffer(11)]],
    constant Tiers &tiers [[buffer(12)]]) {
    tiered_attention<true>(q,cache_k,cache_v,tail_k,tail_v,sinks,relative,weight,output,c,group,lane,cold_k,cold_v,tiers);
}
