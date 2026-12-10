#include <metal_stdlib>
using namespace metal;

struct Config {
    uint tokens, heads, kv_heads, dim;
    uint pages, selection_width, position0, window;
    uint rel_extent, rel_dim;
    float scale;
};
struct Page { uint position, count, kv_head; };

// The native_kv_attention register recurrence, with compact page addressing
// instead of a chronological ring and tail. One SIMD group per query row.
kernel void native_ssd_attention(device const float *q [[buffer(0)]],
    device const half *pages [[buffer(1)]], device const Page *descriptors [[buffer(2)]],
    device const uint *selection [[buffer(3)]], device const float *sinks [[buffer(4)]],
    device const float *relative [[buffer(5)]], device const float *weight [[buffer(6)]],
    device float *output [[buffer(7)]], constant Config &c [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint row=group.y*c.heads+group.x;
    uint kvhead=group.x/(c.heads/c.kv_heads), width=c.dim/32;
    uint base=row*c.dim+lane*width;
    float4 query=0.0f, sum=0.0f;
    for (uint d=0; d<width; ++d) query[d]=q[base+d];
    float maximum=-INFINITY, total=0.0f;
    uint end=0;
    for (uint j=0; j<c.selection_width; ++j) {
        uint index=selection[row*c.selection_width+j];
        if (index==0xffffffffu) break;
        // Defensive bounds checks also permit private GPU-produced metadata.
        if (index>=c.pages) continue;
        Page p=descriptors[index];
        if (!p.count || p.count>8 || p.kv_head!=kvhead || p.position<end ||
            p.position>0x7fffffffu || p.count-1>0x7fffffffu-p.position) continue;
        end=p.position+p.count;
        for (uint i=0; i<p.count; ++i) {
            int distance=int(c.position0+group.y)-int(p.position+i);
            uint address=(index*16+i)*c.dim+lane*width;
            float4 value=0.0f;
            for (uint d=0; d<width; ++d) value[d]=float(pages[address+8*c.dim+d]);
            // Match native_kv_attention's finite mask, only for selected live rows.
            float score=-1e9f;
            if (distance>=0 && (!c.window || uint(distance)<c.window)) {
                float4 key=0.0f;
                for (uint d=0; d<width; ++d) key[d]=float(pages[address+d]);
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
            float prob=precise::exp(score-next);
            sum=sum*factor+value*prob;
            total=total*factor+prob;
            maximum=next;
        }
    }
    float sink=sinks[row], final_max=max(maximum,sink);
    float factor=precise::exp(maximum-final_max);
    total=precise::exp(sink-final_max)+total*factor;
    sum=sum*factor;
    for (uint d=0; d<width; ++d) output[base+d]=sum[d]/total;
}

struct TailConfig { Config history; uint align_rows; };

template<bool ordered=false>
inline void accumulate_tail_key(device const half *key_data,
    device const half *value_data, uint address, int distance,
    device const float *relative, device const float *weight,
    constant Config &c, uint row, uint lane, float4 query,
    thread float4 &sum, thread float &maximum, thread float &total) {
    #pragma clang fp contract(off)
    uint width=c.dim/32;
    float4 value=0.0f;
    for (uint d=0; d<width; ++d) value[d]=float(value_data[address+d]);
    float score=-1e9f;
    if (distance>=0 && (!c.window || uint(distance)<c.window)) {
        float4 key=0.0f;
        for (uint d=0; d<width; ++d) key[d]=float(key_data[address+d]);
        float bias=0.0f;
        if (uint(distance)<c.rel_extent) {
            if (ordered && lane<c.rel_dim)
                bias=relative[row*c.rel_dim+lane]*weight[uint(distance)*c.rel_dim+lane];
            for (uint d=ordered?lane+32:lane; d<c.rel_dim; d+=32)
                bias+=relative[row*c.rel_dim+d]*weight[uint(distance)*c.rel_dim+d];
        }
        float product=width==2 ? dot(query.xy,key.xy) : dot(query,key);
        score=simd_sum(product*c.scale+bias);
    }
    float next=max(maximum,score);
    float factor=maximum==next?1.0f:precise::exp(maximum-next);
    float prob=next==-INFINITY?0.0f:precise::exp(score-next);
    sum=sum*factor+value*prob;
    total=total*factor+prob;
    maximum=next;
}

// One chronological stream per row: selected historical pages followed by
// the GPU-produced current tail. Neither payload is copied or committed.
inline void attention_tail(device const float *q,
    device const half *pages, device const Page *descriptors,
    device const uint *selection, device const float *sinks,
    device const float *relative, device const float *weight,
    device float *output, constant TailConfig &config,
    device const half *tail_k, device const half *tail_v,
    device const half *ring_k, device const half *ring_v,
    uint ring_capacity, uint ring_count, uint ring_start, uint2 group, uint lane) {
    #pragma clang fp contract(off)
    constant Config &c=config.history;
    uint row=group.y*c.heads+group.x;
    uint kvhead=group.x/(c.heads/c.kv_heads), width=c.dim/32;
    uint base=row*c.dim+lane*width, position=c.position0+group.y;
    float4 query=0.0f, sum=0.0f;
    for (uint d=0; d<width; ++d) query[d]=q[base+d];
    float maximum=-INFINITY, total=0.0f;
    uint end=0;
    for (uint j=0; j<c.selection_width; ++j) {
        uint index=selection[row*c.selection_width+j];
        if (index==0xffffffffu) break;
        if (index>=c.pages) continue;
        Page p=descriptors[index];
        if (!p.count || p.count>8 || p.kv_head!=kvhead || p.position<end ||
            p.position>c.position0-ring_count || p.count>c.position0-ring_count-p.position) continue;
        end=p.position+p.count;
        for (uint i=0; i<p.count; ++i) {
            int distance=int(position)-int(p.position+i);
            if (config.align_rows && c.window && uint(distance)>=c.window) continue;
            uint address=(index*16+i)*c.dim+lane*width;
            accumulate_tail_key(pages,pages+8*c.dim,address,distance,relative,
                weight,c,row,lane,query,sum,maximum,total);
        }
    }
    for (uint i=0;i<ring_count;++i) {
        int distance=int(group.y+ring_count-i);
        if (config.align_rows && c.window && uint(distance)>=c.window) continue;
        uint remaining=ring_capacity-ring_start;
        uint physical=i<remaining?ring_start+i:i-remaining;
        uint address=(kvhead*ring_capacity+physical)*c.dim+lane*width;
        accumulate_tail_key(ring_k,ring_v,address,distance,relative,
            weight,c,row,lane,query,sum,maximum,total);
    }
    uint tail_end=config.align_rows?group.y+1:c.tokens;
    uint tail_begin=config.align_rows && c.window && tail_end>c.window?tail_end-c.window:0;
    for (uint i=tail_begin; i<tail_end; ++i) {
        uint address=(i*c.kv_heads+kvhead)*c.dim+lane*width;
        accumulate_tail_key(tail_k,tail_v,address,int(group.y)-int(i),relative,
            weight,c,row,lane,query,sum,maximum,total);
    }
    float sink=sinks[row], final_max=max(maximum,sink);
    float factor=total==0.0f?0.0f:precise::exp(maximum-final_max);
    total=(sink==-INFINITY?0.0f:precise::exp(sink-final_max))+total*factor;
    sum=sum*factor;
    for (uint d=0; d<width; ++d) output[base+d]=sum[d]/total;
}

kernel void native_ssd_attention_tail(device const float *q [[buffer(0)]],
    device const half *pages [[buffer(1)]], device const Page *descriptors [[buffer(2)]],
    device const uint *selection [[buffer(3)]], device const float *sinks [[buffer(4)]],
    device const float *relative [[buffer(5)]], device const float *weight [[buffer(6)]],
    device float *output [[buffer(7)]], constant TailConfig &config [[buffer(8)]],
    device const half *tail_k [[buffer(9)]], device const half *tail_v [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    attention_tail(q,pages,descriptors,selection,sinks,relative,weight,output,config,
        tail_k,tail_v,tail_k,tail_v,0,0,0,group,lane);
}

struct RingConfig { TailConfig tail; uint ring_capacity, ring_count, ring_start; };
kernel void native_ssd_attention_ring(device const float *q [[buffer(0)]],
    device const half *pages [[buffer(1)]], device const Page *descriptors [[buffer(2)]],
    device const uint *selection [[buffer(3)]], device const float *sinks [[buffer(4)]],
    device const float *relative [[buffer(5)]], device const float *weight [[buffer(6)]],
    device float *output [[buffer(7)]], constant RingConfig &config [[buffer(8)]],
    device const half *tail_k [[buffer(9)]], device const half *tail_v [[buffer(10)]],
    device const half *ring_k [[buffer(11)]], device const half *ring_v [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    attention_tail(q,pages,descriptors,selection,sinks,relative,weight,output,config.tail,
        tail_k,tail_v,ring_k,ring_v,config.ring_capacity,config.ring_count,config.ring_start,group,lane);
}

// Global SSD history has the same chronological origin (zero) as dense KV.
// A hole removes a key from its original split without renumbering later keys.
kernel void native_ssd_attention_ordered_partial(device const float *q [[buffer(0)]],
    device const half *pages [[buffer(1)]], device const Page *descriptors [[buffer(2)]],
    device const uint *selection [[buffer(3)]], device const float *relative [[buffer(5)]],
    device const float *weight [[buffer(6)]], constant RingConfig &config [[buffer(8)]],
    device const half *tail_k [[buffer(9)]], device const half *tail_v [[buffer(10)]],
    device const half *ring_k [[buffer(11)]], device const half *ring_v [[buffer(12)]],
    device float *partial [[buffer(13)]], constant uint &splits [[buffer(14)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    constant Config &c=config.tail.history;
    uint row=group.y*c.heads+group.x, width=c.dim/32;
    uint kvhead=group.x/(c.heads/c.kv_heads), split=group.z*2+simd;
    uint position=c.position0+group.y;
    uint end=config.tail.align_rows?position+1:c.position0+c.tokens;
    if (config.tail.align_rows && end<=64) return;
    float4 query=0.0f, sum=0.0f;
    for (uint d=0; d<width; ++d) query[d]=q[row*c.dim+lane*width+d];
    float maximum=-INFINITY, total=0.0f;
    uint ring_begin=c.position0-config.ring_count, page_end=0;
    for (uint j=0; j<c.selection_width; ++j) {
        uint index=selection[row*c.selection_width+j];
        if (index==0xffffffffu) break;
        if (index>=c.pages) continue;
        Page p=descriptors[index];
        if (!p.count || p.count>8 || p.kv_head!=kvhead || p.position<page_end ||
            p.position>ring_begin || p.count>ring_begin-p.position) continue;
        page_end=p.position+p.count;
        uint first=(split+splits-p.position%splits)%splits;
        for (uint i=first; i<p.count; i+=splits) {
            uint address=(index*16+i)*c.dim+lane*width;
            accumulate_tail_key<true>(pages,pages+8*c.dim,address,int(position)-int(p.position+i),
                relative,weight,c,row,lane,query,sum,maximum,total);
        }
    }
    for (uint i=(split+splits-ring_begin%splits)%splits; i<config.ring_count; i+=splits) {
        uint remaining=config.ring_capacity-config.ring_start;
        uint physical=i<remaining?config.ring_start+i:i-remaining;
        uint address=(kvhead*config.ring_capacity+physical)*c.dim+lane*width;
        accumulate_tail_key<true>(ring_k,ring_v,address,int(position)-int(ring_begin+i),
            relative,weight,c,row,lane,query,sum,maximum,total);
    }
    for (uint i=(split+splits-c.position0%splits)%splits; i<end-c.position0; i+=splits) {
        uint address=(i*c.kv_heads+kvhead)*c.dim+lane*width;
        accumulate_tail_key<true>(tail_k,tail_v,address,int(group.y)-int(i),
            relative,weight,c,row,lane,query,sum,maximum,total);
    }
    uint state=(split*c.tokens*c.heads+row)*(c.dim+2);
    if (lane==0) {
        partial[state]=maximum;
        partial[state+1]=total;
    }
    for (uint d=0; d<width; ++d) partial[state+2+lane*width+d]=sum[d];
}

// Two query heads in one SIMD group share KV registers, but maintain independent
// score, relative bias and softmax state. Differing sparse selections are legal.
inline void ordered_pair_key(device const half *key_data, device const half *value_data,
    uint address, int distance, device const float *relative, device const float *weight,
    constant Config &c, uint row, uint lane, uint mask, thread float4 *query,
    thread float4 *sum, thread float *maximum, thread float *total) {
    #pragma clang fp contract(off)
    uint width=c.dim/32;
    float4 key=0.0f, value=0.0f;
    bool visible=distance>=0 && (!c.window || uint(distance)<c.window);
    for (uint d=0; d<width; ++d) {
        value[d]=float(value_data[address+d]);
        if (visible) key[d]=float(key_data[address+d]);
    }
    #pragma unroll
    for (uint h=0; h<2; ++h) {
        if (!(mask & (1u<<h))) continue;
        float score=-1e9f;
        if (visible) {
            float bias=0.0f;
            if (uint(distance)<c.rel_extent) {
                if (lane<c.rel_dim)
                    bias=relative[(row+h)*c.rel_dim+lane]*weight[uint(distance)*c.rel_dim+lane];
                for (uint d=lane+32; d<c.rel_dim; d+=32)
                    bias+=relative[(row+h)*c.rel_dim+d]*weight[uint(distance)*c.rel_dim+d];
            }
            float product=width==2?dot(query[h].xy,key.xy):dot(query[h],key);
            score=simd_sum(product*c.scale+bias);
        }
        float next=max(maximum[h],score);
        float factor=maximum[h]==next?1.0f:precise::exp(maximum[h]-next);
        float prob=next==-INFINITY?0.0f:precise::exp(score-next);
        sum[h]=sum[h]*factor+value*prob;
        total[h]=total[h]*factor+prob;
        maximum[h]=next;
    }
}

kernel void native_ssd_attention_ordered_partial_pair(device const float *q [[buffer(0)]],
    device const half *pages [[buffer(1)]], device const Page *descriptors [[buffer(2)]],
    device const uint *selection [[buffer(3)]], device const float *relative [[buffer(5)]],
    device const float *weight [[buffer(6)]], constant RingConfig &config [[buffer(8)]],
    device const half *tail_k [[buffer(9)]], device const half *tail_v [[buffer(10)]],
    device const half *ring_k [[buffer(11)]], device const half *ring_v [[buffer(12)]],
    device float *partial [[buffer(13)]], constant uint &splits [[buffer(14)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    constant Config &c=config.tail.history;
    uint repeats=c.heads/c.kv_heads, pairs=(repeats+1)/2;
    uint kvhead=group.x/pairs, first_head=(group.x%pairs)*2;
    uint row=group.y*c.heads+kvhead*repeats+first_head;
    uint mask=first_head+1<repeats?3u:1u, width=c.dim/32;
    uint split=group.z*2+simd, position=c.position0+group.y;
    uint end=config.tail.align_rows?position+1:c.position0+c.tokens;
    if (config.tail.align_rows && end<=64) return;
    float4 query[2], sum[2];
    float maximum[2], total[2];
    uint page_end[2]={0,0}, live=mask;
    #pragma unroll
    for (uint h=0; h<2; ++h) {
        query[h]=0.0f; sum[h]=0.0f; maximum[h]=-INFINITY; total[h]=0.0f;
        if (mask & (1u<<h))
            for (uint d=0; d<width; ++d) query[h][d]=q[(row+h)*c.dim+lane*width+d];
    }
    uint ring_begin=c.position0-config.ring_count;
    for (uint j=0; j<c.selection_width && live; ++j) {
        uint indices[2]={0xffffffffu,0xffffffffu};
        Page selected[2];
        uint valid=0;
        #pragma unroll
        for (uint h=0; h<2; ++h) {
            uint bit=1u<<h;
            if (!(live & bit)) continue;
            uint index=selection[(row+h)*c.selection_width+j];
            if (index==0xffffffffu) { live&=~bit; continue; }
            if (index>=c.pages) continue;
            Page p=descriptors[index];
            if (!p.count || p.count>8 || p.kv_head!=kvhead || p.position<page_end[h] ||
                p.position>ring_begin || p.count>ring_begin-p.position) continue;
            page_end[h]=p.position+p.count;
            indices[h]=index; selected[h]=p; valid|=bit;
        }
        bool shared=valid==3 && indices[0]==indices[1];
        #pragma unroll
        for (uint h=0; h<2; ++h) {
            uint bit=1u<<h;
            if (!(valid & bit) || (shared && h==1)) continue;
            Page p=selected[h];
            uint first=(split+splits-p.position%splits)%splits;
            for (uint i=first; i<p.count; i+=splits) {
                uint address=(indices[h]*16+i)*c.dim+lane*width;
                ordered_pair_key(pages,pages+8*c.dim,address,int(position)-int(p.position+i),
                    relative,weight,c,row,lane,shared?3u:bit,query,sum,maximum,total);
            }
        }
    }
    for (uint i=(split+splits-ring_begin%splits)%splits; i<config.ring_count; i+=splits) {
        uint remaining=config.ring_capacity-config.ring_start;
        uint physical=i<remaining?config.ring_start+i:i-remaining;
        uint address=(kvhead*config.ring_capacity+physical)*c.dim+lane*width;
        ordered_pair_key(ring_k,ring_v,address,int(position)-int(ring_begin+i),
            relative,weight,c,row,lane,mask,query,sum,maximum,total);
    }
    for (uint i=(split+splits-c.position0%splits)%splits; i<end-c.position0; i+=splits) {
        uint address=(i*c.kv_heads+kvhead)*c.dim+lane*width;
        ordered_pair_key(tail_k,tail_v,address,int(group.y)-int(i),
            relative,weight,c,row,lane,mask,query,sum,maximum,total);
    }
    #pragma unroll
    for (uint h=0; h<2; ++h) {
        if (!(mask & (1u<<h))) continue;
        uint state=(split*c.tokens*c.heads+row+h)*(c.dim+2);
        if (lane==0) {
            partial[state]=maximum[h];
            partial[state+1]=total[h];
        }
        for (uint d=0; d<width; ++d) partial[state+2+lane*width+d]=sum[h][d];
    }
}

// Match native_kv_compact for short rows, including the SIMD softmax order.
// Build a chronological address table once per threadgroup; holes get zero mass.
kernel void native_ssd_attention_ordered_compact(device const float *q [[buffer(0)]],
    device const half *pages [[buffer(1)]], device const Page *descriptors [[buffer(2)]],
    device const uint *selection [[buffer(3)]], device const float *sinks [[buffer(4)]],
    device const float *relative [[buffer(5)]], device const float *weight [[buffer(6)]],
    device float *output [[buffer(7)]], constant RingConfig &config [[buffer(8)]],
    device const half *tail_k [[buffer(9)]], device const half *tail_v [[buffer(10)]],
    device const half *ring_k [[buffer(11)]], device const half *ring_v [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    constant Config &c=config.tail.history;
    uint lane=tid%32, simd=tid/32, row=group.y*c.heads+group.x;
    uint kvhead=group.x/(c.heads/c.kv_heads), position=c.position0+group.y;
    uint keys=config.tail.align_rows?position+1:c.position0+c.tokens;
    if (keys>64) return;
    uint ring_begin=c.position0-config.ring_count;
    threadgroup uint addresses[64];
    threadgroup float probabilities[64];
    if (tid<keys) addresses[tid]=0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid==0) {
        uint page_end=0;
        for (uint j=0; j<c.selection_width; ++j) {
            uint index=selection[row*c.selection_width+j];
            if (index==0xffffffffu) break;
            if (index>=c.pages) continue;
            Page p=descriptors[index];
            if (!p.count || p.count>8 || p.kv_head!=kvhead || p.position<page_end ||
                p.position>ring_begin || p.count>ring_begin-p.position) continue;
            page_end=p.position+p.count;
            for (uint i=0; i<p.count; ++i) addresses[p.position+i]=(index*16+i)*c.dim;
        }
    }
    if (tid>=ring_begin && tid<keys) {
        if (tid<c.position0) {
            uint i=tid-ring_begin, remaining=config.ring_capacity-config.ring_start;
            uint physical=i<remaining?config.ring_start+i:i-remaining;
            addresses[tid]=(kvhead*config.ring_capacity+physical)*c.dim;
        } else addresses[tid]=((tid-c.position0)*c.kv_heads+kvhead)*c.dim;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=simd; j<keys; j+=4) {
        uint address=addresses[j];
        float score=-INFINITY;
        if (address!=0xffffffffu) {
            score=-1e9f;
            if (j<=position) {
                device const half *key=j<ring_begin?pages:j<c.position0?ring_k:tail_k;
                float product=0.0f;
                for (uint d=lane; d<c.dim; d+=32) product+=q[row*c.dim+d]*float(key[address+d]);
                product*=c.scale;
                uint distance=position-j;
                if (distance<c.rel_extent)
                    for (uint d=lane; d<c.rel_dim; d+=32)
                        product+=relative[row*c.rel_dim+d]*weight[distance*c.rel_dim+d];
                score=simd_sum(product);
            }
        }
        if (lane==0) probabilities[j]=score;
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
        for (uint j=0; j<keys; ++j) {
            uint address=addresses[j];
            if (address==0xffffffffu) continue;
            device const half *value=j<ring_begin?pages+8*c.dim:j<c.position0?ring_v:tail_v;
            sum+=probabilities[j]*float(value[address+tid]);
        }
        output[row*c.dim+tid]=sum;
    }
}
