// One three-step log per layer, retained until the target decides keep.
struct Change { float key[2048], decay[32], delta[4096]; };
static_assert(sizeof(Change)==24704, "GDN log ABI");
kernel void log_step(device const float4 *base [[buffer(0)]],
    device float4 *terminal [[buffer(1)]], device Change *changes [[buffer(2)]],
    constant uint &first_at_two [[buffer(3)]],
    device Row *rows [[buffer(4)]],constant uint &width [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    const uint hv=row/128,hk=hv/2,off=row*32+lane;
    float4 acc=base[off];
    for(uint t=0;t<width;t++){
        device const float *q=rows[t].x+hk*128+lane*4;
        device const float *k=q+2048;
        float mem=0;
        #pragma unroll
        for(uint j=0;j<4;j++){acc[j]*=rows[t].a[hv];mem+=acc[j]*k[j];}
        float delta=(rows[t].x[4096+row]-simd_sum(mem))*rows[t].b[hv];
        float o=0;
        #pragma unroll
        for(uint j=0;j<4;j++){acc[j]+=k[j]*delta;o+=acc[j]*q[j];}
        bool first=first_at_two && width==2;
        if(first ? t==0 : t+1==width)terminal[off]=acc;
        else{
            uint slot=first ? 0 : t;
            if(!lane){
                changes[slot].delta[row]=delta;
                if(row%128==0)changes[slot].decay[hv]=rows[t].a[hv];
            }
            if(row%256==0){
                for(uint j=0;j<4;j++)changes[slot].key[hk*128+4*lane+j]=k[j];
            }
        }
        o=simd_sum(o);
        if(!lane)rows[t].y[row]=o;
    }
}
kernel void repair_prefix(device const float4 *base [[buffer(0)]],
    device float4 *terminal [[buffer(1)]], device const Change *changes [[buffer(2)]],
    constant uint &keep [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint hv=row/128,hk=hv/2,off=row*32+lane;
    float4 acc=keep ? base[off] : terminal[off];
    for(uint t=0;t<(keep ? keep : 1u);t++){
        device const Change &c=changes[t];
        float delta=c.delta[row];
        for(uint j=0;j<4;j++)acc[j]*=c.decay[hv];
        for(uint j=0;j<4;j++)acc[j]+=c.key[hk*128+4*lane+j]*delta;
    }
    terminal[off]=acc;
}
