#include <metal_stdlib>
using namespace metal;

// One SIMD group handles 2–4 verification positions. The model adapter
// validates the complete local expert table before the first submission.
struct Binding { uint format, code, scale; };
struct Entry { Binding gu, dn; ulong gu_out, dn_in, dn_out; };
struct Packet { Binding binding; uint jobs[4]; };
struct Routes {
    uint gate_dispatch[3], down_dispatch[3], invalid, count;
    uint pad[56];
    Packet gate[32], down[32];
    ulong mid[4][16], signs[4][8];
};

kernel void plan_resident(device const Entry *table [[buffer(0)]],
                          device const uint *a [[buffer(1)]],
                          device const uint *b [[buffer(2)]],
                          device const uint *c [[buffer(3)]],
                          device const uint *d [[buffer(4)]],
                          device Routes &out [[buffer(5)]],
                          constant uint &width [[buffer(6)]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    device const uint *ids[]={a,b,c,d};
    uint row=lane/8, col=lane%8;
    bool live=row<width;
    uint id=live?ids[row][col]:0xffffffffu;
    uint mask=0;
    #pragma unroll
    for(ushort j=0;j<32;j++){
        uint peer=simd_shuffle(id,j);
        if(peer==id)mask|=1u<<j;
    }
    bool bad=width<2 || width>4 || (live && (id>=256 || popcount(mask&(255u<<(8*row)))!=1));
    bool reject=simd_any(bad);
    bool first=live && !reject && ctz(mask)==lane;
    uint slot=simd_prefix_exclusive_sum(uint(first));
    uint count=simd_sum(uint(first));
    if(lane==0){
        out.gate_dispatch[0]=16*count;
        out.down_dispatch[0]=32*count;
        out.gate_dispatch[1]=out.gate_dispatch[2]=1;
        out.down_dispatch[1]=out.down_dispatch[2]=1;
        out.invalid=uint(reject);
        out.count=count;
    }
    if(live){
        Entry e=table[min(id,255u)];
        out.mid[row][col]=e.gu_out;
        out.mid[row][8+col]=e.dn_in;
        out.signs[row][col]=e.dn_out;
        if(first){
            Packet p;
            #pragma unroll
            for(uint k=0;k<4;k++){
                p.jobs[k]=mask?ctz(mask):0xffffffffu;
                mask&=mask-1;
            }
            p.binding=e.gu;
            out.gate[slot]=p;
            p.binding=e.dn;
            out.down[slot]=p;
        }
    }
}
