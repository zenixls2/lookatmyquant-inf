#include <metal_stdlib>
using namespace metal;

#include "lamq_greedy.metalh"
using Winner = LamqWinner;

inline Winner reduce_winner(Winner w,threadgroup Winner *partial,uint tid) {
    return lamq_reduce_winner<256>(w,partial,tid);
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
    Winner candidate=lamq_candidate(score,token);
    Winner w=reduce_winner(candidate,partial,tid);
    if (tid==0) groups[group]=w;
}

kernel void qwen4_vocab_greedy(device const Winner *groups [[buffer(0)]],
    device int *token [[buffer(1)]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Winner partial[8];
    Winner w=groups[tid];
    for (uint i=tid+256;i<970;i+=256) {
        Winner x=groups[i];
        w=lamq_best(w,x);
    }
    w=reduce_winner(w,partial,tid);
    if (tid==0) token[0]=int(w.token);
}
