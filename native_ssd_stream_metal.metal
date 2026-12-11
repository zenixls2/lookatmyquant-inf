// Reuse native score/relative-bias arithmetic, not a new approximation.
#include "native_ssd_attention_metal.metal"

kernel void native_ssd_stream_attention(device const float *q [[buffer(0)]],
    device const half *pages [[buffer(1)]],device const Page *descriptors [[buffer(2)]],
    device const uint *selection [[buffer(3)]],device const float *sinks [[buffer(4)]],
    device const float *relative [[buffer(5)]],device const float *weight [[buffer(6)]],
    device float *output [[buffer(7)]],constant RingConfig &config [[buffer(8)]],
    device const half *tail_k [[buffer(9)]],device const half *tail_v [[buffer(10)]],
    device const half *ring_k [[buffer(11)]],device const half *ring_v [[buffer(12)]],
    device float *weighted [[buffer(13)]],device float2 *normalizer [[buffer(14)]],
    constant uint &phase [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    constant Config &c=config.tail.history;
    uint row=group.y*c.heads+group.x,width=c.dim/32,base=row*c.dim+lane*width;
    if (phase==0) {
        for (uint d=0;d<width;++d) weighted[base+d]=0.0f;
        if (!lane) normalizer[row]=float2(-INFINITY,0.0f);
        return;
    }
    float4 query=0.0f,sum=0.0f;
    for (uint d=0;d<width;++d) { query[d]=q[base+d]; sum[d]=weighted[base+d]; }
    float maximum=normalizer[row].x,total=normalizer[row].y;
    uint kvhead=group.x/(c.heads/c.kv_heads),position=c.position0+group.y;
    if (phase==1) {
        // Chunks may arrive in ranking order. The caller guarantees each key
        // appears once across chunks; chronology is not inferred from slab order.
        for (uint j=0;j<c.selection_width;++j) {
            uint index=selection[row*c.selection_width+j];
            if (index==0xffffffffu) break;
            if (index>=c.pages) continue;
            Page p=descriptors[index];
            uint history_end=c.position0-config.ring_count;
            if (!p.count || p.count>8 || p.kv_head!=kvhead || p.position>history_end ||
                p.count>history_end-p.position) continue;
            for (uint i=0;i<p.count;++i) {
                int distance=int(position)-int(p.position+i);
                if (config.tail.align_rows && c.window && uint(distance)>=c.window) continue;
                uint address=(index*16+i)*c.dim+lane*width;
                accumulate_tail_key(pages,pages+8*c.dim,address,distance,relative,
                    weight,c,row,lane,query,sum,maximum,total);
            }
        }
    } else if (phase==2) {
        for (uint i=0;i<config.ring_count;++i) {
            int distance=int(group.y+config.ring_count-i);
            if (config.tail.align_rows && c.window && uint(distance)>=c.window) continue;
            uint remaining=config.ring_capacity-config.ring_start;
            uint physical=i<remaining?config.ring_start+i:i-remaining;
            uint address=(kvhead*config.ring_capacity+physical)*c.dim+lane*width;
            accumulate_tail_key(ring_k,ring_v,address,distance,relative,weight,
                c,row,lane,query,sum,maximum,total);
        }
        uint end=config.tail.align_rows?group.y+1:c.tokens;
        uint begin=config.tail.align_rows && c.window && end>c.window?end-c.window:0;
        for (uint i=begin;i<end;++i) {
            uint address=(i*c.kv_heads+kvhead)*c.dim+lane*width;
            accumulate_tail_key(tail_k,tail_v,address,int(group.y)-int(i),
                relative,weight,c,row,lane,query,sum,maximum,total);
        }
        float sink=sinks[row],next=max(maximum,sink);
        float factor=total==0.0f?0.0f:precise::exp(maximum-next);
        total=(sink==-INFINITY?0.0f:precise::exp(sink-next))+total*factor;
        sum*=factor; maximum=next;
        for (uint d=0;d<width;++d) output[base+d]=sum[d]/total;
    }
    for (uint d=0;d<width;++d) weighted[base+d]=sum[d];
    if (!lane) normalizer[row]=float2(maximum,total);
}
