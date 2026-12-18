#include <metal_stdlib>
using namespace metal;
kernel void df_pack(device const float *src [[buffer(0)]],
                    device ushort *dst [[buffer(1)]],
                    uint i [[thread_position_in_grid]]){
    uint x=as_type<uint>(src[i]);
    dst[i]=ushort((x+0x7fffu+((x>>16)&1u))>>16);
}
