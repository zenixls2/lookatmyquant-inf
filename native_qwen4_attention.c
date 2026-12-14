#include "native_qwen4_attention.h"

int native_qwen4_attention_encode(native_qwen4_token_cache *cache,
    const native_qwen4_gdn_chain *chain,native_qwen4_full_attention *attention,
    void *command,unsigned position,unsigned layer,
    const native_qwen4_gdn_inputs *linear,const native_qwen4_full_io *full,void *core) {
    if (!cache || !command || !core || position>=2048 || layer>=40) return 0;
    int global=layer%4==3;
    if (global) {
        if (!attention || linear || !full || full->keys || full->values || full->output) return 0;
    } else if (!chain || chain->cache || !linear || full) return 0;
    native_qwen4_token_buffers state;
    if (!native_qwen4_token_cache_next(cache,position,layer,&state)) return 0;
    if (!global)
        return native_qwen4_gdn_chain_reserved_encode(chain,command,&state.gdn,linear,core);
    native_qwen4_full_io io=*full;
    io.keys=state.keys;
    io.values=state.values;
    io.output=core;
    return native_qwen4_full_attention_encode(attention,command,position,&io);
}
