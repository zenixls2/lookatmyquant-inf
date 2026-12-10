#import "native_stage_counters.h"
#import "native_kv_metal.h"

int native_kv_encode(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> attention, id<MTLComputePipelineState> append,
    native_kv_config config, int commit, id<MTLBuffer> const buffers[9]) {
    size_t bytes[9];
    if (!encoder || !attention || !buffers ||
        !native_kv_sizes(&config, commit, bytes) ||
        attention.threadExecutionWidth != 32 || attention.maxTotalThreadsPerThreadgroup < 32 ||
        (commit && (!append || append.maxTotalThreadsPerThreadgroup < 32))) return 0;
    for (unsigned i=0; i<9; i++) {
        if (!buffers[i] || buffers[i].length < bytes[i]) return 0;
        for (unsigned j=0; j<i; j++) if (buffers[i] == buffers[j]) return 0;
    }
    [encoder setComputePipelineState:attention];
    for (unsigned i=0; i<9; i++) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:&config length:sizeof(config) atIndex:9];
    [encoder dispatchThreadgroups:MTLSizeMake(config.heads, config.tokens, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (commit) {
        native_buffer_barrier(encoder,buffers,9);
        [encoder setComputePipelineState:append];
        [encoder dispatchThreadgroups:MTLSizeMake(config.kv_heads, config.tokens, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    native_buffer_barrier(encoder,buffers,9);
    return 1;
}

int native_kv_encode_ordered(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> compact, id<MTLComputePipelineState> partial, id<MTLComputePipelineState> reduce,
    id<MTLComputePipelineState> append, native_kv_config config, int commit,
    id<MTLBuffer> const buffers[9], id<MTLBuffer> scratch) {
    size_t bytes[9], scratch_bytes=native_kv_ordered_bytes(config);
    uint32_t splits=native_kv_ordered_splits(config);
    int compact_rows=!splits || (config.align_rows && native_kv_ordered_has_compact_rows(config));
    if (!encoder || !buffers ||
        !native_kv_sizes(&config,commit,bytes) ||
        (splits && (!partial || !reduce || !scratch || !scratch_bytes || scratch.length<scratch_bytes ||
            partial.threadExecutionWidth!=32 || partial.maxTotalThreadsPerThreadgroup<64 ||
            reduce.threadExecutionWidth!=32 || reduce.maxTotalThreadsPerThreadgroup<32)) ||
        (compact_rows && (!compact || compact.threadExecutionWidth!=32 || compact.maxTotalThreadsPerThreadgroup<128)) ||
        (commit && (!append || append.maxTotalThreadsPerThreadgroup<32))) return 0;
    for (unsigned i=0;i<9;++i) {
        if (!buffers[i] || buffers[i].length<bytes[i] || buffers[i]==scratch) return 0;
        for (unsigned j=0;j<i;++j) if (buffers[i]==buffers[j]) return 0;
    }
    id<MTLBuffer> dependencies[10];
    for (unsigned i=0;i<9;++i) dependencies[i]=buffers[i];
    dependencies[9]=splits?scratch:nil;
    native_kv_config view=native_kv_compact_view(config);
    for (unsigned i=0;i<9;++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:&view length:sizeof(view) atIndex:9];
    if (compact_rows) {
        [encoder setComputePipelineState:compact];
        [encoder dispatchThreadgroups:MTLSizeMake(config.heads,config.tokens,1)
               threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        if (splits) native_buffer_barrier(encoder,dependencies,10);
    }
    if (splits) {
        uint32_t partition=native_kv_ordered_partition(config);
        [encoder setBuffer:scratch offset:0 atIndex:10];
        [encoder setBytes:&splits length:sizeof(splits) atIndex:11];
        [encoder setBytes:&partition length:sizeof(partition) atIndex:12];
        [encoder setComputePipelineState:partial];
        [encoder dispatchThreadgroups:MTLSizeMake(config.heads/partition,config.tokens,splits/2)
               threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        native_buffer_barrier(encoder,dependencies,10);
        [encoder setComputePipelineState:reduce];
        [encoder dispatchThreadgroups:MTLSizeMake(config.heads,config.tokens,1)
               threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    if (commit) {
        native_buffer_barrier(encoder,dependencies,10);
        [encoder setComputePipelineState:append];
        [encoder setBytes:&config length:sizeof(config) atIndex:9];
        [encoder dispatchThreadgroups:MTLSizeMake(config.kv_heads,config.tokens,1)
               threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    native_buffer_barrier(encoder,dependencies,10);
    return 1;
}

int native_kv_encode_tiered_ordered(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> attention, id<MTLComputePipelineState> append,
    id<MTLComputePipelineState> partial, id<MTLComputePipelineState> reduce,
    native_kv_config config, native_kv_tiers tiers, int commit,
    id<MTLBuffer> const buffers[9], id<MTLBuffer> const cold[2], id<MTLBuffer> scratch) {
    size_t bytes[9];
    if (!partial && config.align_rows) config.align_rows=2;
    uint32_t splits=partial?native_kv_ordered_splits(config):0;
    int compact_rows=!splits || (config.align_rows && native_kv_ordered_has_compact_rows(config));
    size_t scratch_bytes=splits?native_kv_ordered_bytes(config):0;
    if (!encoder || !attention || !buffers || !cold ||
        !native_kv_sizes(&config,commit,bytes) || config.window || config.origin ||
        config.old!=config.position0 || !tiers.recent || tiers.recent%256 || !tiers.hot_capacity ||
        tiers.hot_capacity>config.capacity || !tiers.cold_capacity || tiers.cold_capacity>config.capacity ||
        tiers.cold_len>tiers.cold_capacity || tiers.cold_len>config.old ||
        (uint64_t)config.old-tiers.cold_len+config.tokens>tiers.hot_capacity ||
        attention.threadExecutionWidth!=32 || attention.maxTotalThreadsPerThreadgroup<32 ||
        (splits && (!reduce || !scratch || !scratch_bytes || scratch.length<scratch_bytes ||
            partial.threadExecutionWidth!=32 || partial.maxTotalThreadsPerThreadgroup<64 ||
            reduce.threadExecutionWidth!=32 || reduce.maxTotalThreadsPerThreadgroup<32)) ||
        (commit && (!append || append.maxTotalThreadsPerThreadgroup<32))) return 0;
    bytes[1]=bytes[2]=(size_t)tiers.hot_capacity*config.kv_heads*config.dim*2;
    size_t cold_bytes=(size_t)tiers.cold_capacity*config.kv_heads*config.dim;
    id<MTLBuffer> dependencies[12];
    for (unsigned i=0;i<11;++i) {
        id<MTLBuffer> b=i<9?buffers[i]:cold[i-9];
        if (!b || b.length<(i<9?bytes[i]:cold_bytes) || (splits && b==scratch)) return 0;
        for (unsigned j=0;j<i;++j) if (dependencies[j]==b) return 0;
        dependencies[i]=b;
    }
    dependencies[11]=splits?scratch:nil;
    for (unsigned i=0;i<9;++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    [encoder setBytes:&config length:sizeof(config) atIndex:9];
    [encoder setBuffer:cold[0] offset:0 atIndex:10];
    [encoder setBuffer:cold[1] offset:0 atIndex:11];
    [encoder setBytes:&tiers length:sizeof(tiers) atIndex:12];
    if (compact_rows) {
        [encoder setComputePipelineState:attention];
        [encoder dispatchThreadgroups:MTLSizeMake(config.heads,config.tokens,1)
            threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        if (splits) native_buffer_barrier(encoder,dependencies,12);
    }
    if (splits) {
        uint32_t partition=native_kv_ordered_partition(config);
        [encoder setBuffer:scratch offset:0 atIndex:13];
        [encoder setBytes:&splits length:sizeof(splits) atIndex:14];
        [encoder setBytes:&partition length:sizeof(partition) atIndex:15];
        [encoder setComputePipelineState:partial];
        [encoder dispatchThreadgroups:MTLSizeMake(config.heads/partition,config.tokens,splits/2)
            threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        native_buffer_barrier(encoder,dependencies,12);
        [encoder setComputePipelineState:reduce];
        [encoder setBuffer:scratch offset:0 atIndex:10];
        [encoder setBytes:&splits length:sizeof(splits) atIndex:11];
        [encoder dispatchThreadgroups:MTLSizeMake(config.heads,config.tokens,1)
            threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    if (commit) {
        native_buffer_barrier(encoder,dependencies,12);
        [encoder setComputePipelineState:append];
        if (splits) {
            [encoder setBuffer:cold[0] offset:0 atIndex:10];
            [encoder setBuffer:cold[1] offset:0 atIndex:11];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(config.kv_heads,config.tokens,1)
            threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    native_buffer_barrier(encoder,dependencies,12);
    return 1;
}

int native_kv_encode_tiered(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> attention, id<MTLComputePipelineState> append,
    native_kv_config config, native_kv_tiers tiers, int commit,
    id<MTLBuffer> const buffers[9], id<MTLBuffer> const cold[2]) {
    return native_kv_encode_tiered_ordered(encoder,attention,append,nil,nil,config,tiers,commit,buffers,cold,nil);
}
