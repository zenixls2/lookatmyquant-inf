#include <metal_stdlib>
using namespace metal;

// Pinned text-only partial RoPE. One-time setup, no per-layer trig.
kernel void qwen4_rope(device bfloat *cosine, device bfloat *sine,
                       uint i [[thread_position_in_grid]]) {
    float inv=1.0f/pow(10000000.0f,float(i%32)/32.0f);
    float angle=float(i/32)*inv;
    uint j=(i/32)*64+i%32;
    cosine[j]=cosine[j+32]=bfloat(cos(angle));
    sine[j]=sine[j+32]=bfloat(sin(angle));
}
