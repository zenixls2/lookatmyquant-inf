#include <metal_stdlib>
using namespace metal;
#include "native_acceptance.h"

kernel void native_acceptance(device const int *window [[buffer(0)]],
    device const int *picks [[buffer(1)]], device const int *eos [[buffer(2)]],
    device native_acceptance_plan *output [[buffer(3)]],
    constant native_acceptance_config &config [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid == 0) *output = native_acceptance_schedule(config, window, picks, eos);
}
