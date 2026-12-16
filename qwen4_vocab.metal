#include <metal_stdlib>
using namespace metal;

struct Winner { float score; uint token; };

// Both passes use 8 SIMD groups. Resolve ties in vocabulary order at
// every level, including across lanes with non-contiguous candidates.
inline Winner reduce_winner(Winner w,threadgroup Winner *partial,uint tid) {
    float best=simd_max(w.score);
    uint token=simd_min(w.score==best ? w.token : UINT_MAX);
    if (tid%32==0) partial[tid/32]={best,token};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    w=partial[tid%8];
    best=simd_max(w.score);
    token=simd_min(w.score==best ? w.token : UINT_MAX);
    return {best,token};
}

kernel void qwen4_vocab_permute(device const float *packed [[buffer(0)]],
    device const uint *inverse [[buffer(1)]],device float *logits [[buffer(2)]],
    device Winner *groups [[buffer(3)]],uint token [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    threadgroup Winner partial[8];
    float score=packed[inverse[token]];
    logits[token]=score;
    // Reject the entire step before committing KV/PLE if any score is
    // nonfinite. The sentinel wins both passes without a host logits scan.
    Winner candidate=isfinite(score) ? Winner{score,token} : Winner{INFINITY,UINT_MAX};
    Winner w=reduce_winner(candidate,partial,tid);
    if (tid==0) groups[group]=w;
}

kernel void qwen4_vocab_greedy(device const Winner *groups [[buffer(0)]],
    device int *token [[buffer(1)]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Winner partial[8];
    Winner w=groups[tid];
    for (uint i=tid+256;i<970;i+=256) {
        Winner x=groups[i];
        if (x.score>w.score || (x.score==w.score && x.token<w.token)) w=x;
    }
    w=reduce_winner(w,partial,tid);
    if (tid==0) token[0]=int(w.token);
}
