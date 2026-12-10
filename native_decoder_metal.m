#import "native_stage_counters.h"
#import "native_decoder_metal.h"

int native_decoder_encode(id<MTLComputeCommandEncoder> encoder,
    native_decoder_op op, native_decoder_config c,
    id<MTLComputePipelineState> const pipelines[],
    const native_decoder_view views[ND_BUFFER_COUNT]) {
    size_t bytes[ND_BUFFER_COUNT];
    if (!encoder || !pipelines || !views || !native_decoder_sizes(op,c,bytes)) return 0;
    int depth_fused=op==ND_DEPTH && [pipelines[0].label isEqualToString:@"native_decoder_depth_fused"];
    if (depth_fused && (!native_decoder_depth_fused_shape(c) ||
        pipelines[0].threadExecutionWidth!=32 || pipelines[0].maxTotalThreadsPerThreadgroup<256)) return 0;
    if (depth_fused) bytes[3]=0;
    int depth_simd=op==ND_DEPTH && [pipelines[0].label isEqualToString:@"native_decoder_depth_scores_simd"];
    int depth_prepare_serial=op==ND_DEPTH && !depth_fused && [pipelines[1].label isEqualToString:@"native_decoder_depth_prepare"];
    int depth_prepare_simd=op==ND_DEPTH && !depth_fused && [pipelines[1].label isEqualToString:@"native_decoder_depth_prepare_simd"];
    int depth_prepared=depth_prepare_serial || depth_prepare_simd;
    if (op==ND_DEPTH && !depth_fused) {
        if (depth_prepared) {
            if (depth_simd!=depth_prepare_simd ||
                ![pipelines[2].label isEqualToString:@"native_decoder_depth_blend_prepared"]) return 0;
        } else if (depth_simd!=[pipelines[1].label isEqualToString:@"native_decoder_depth_blend_simd"] ||
            [pipelines[1].label isEqualToString:@"native_decoder_depth_blend_prepared"]) return 0;
    }
    int message_half=op==ND_MESSAGE && c.weighted;
    if (op==ND_MESSAGE && message_half!=[pipelines[0].label isEqualToString:@"native_decoder_message_half_cat"]) return 0;
    if (message_half && (![pipelines[1].label isEqualToString:@"native_decoder_message_half_down"] ||
        ![pipelines[2].label isEqualToString:@"native_decoder_message_half_up"] ||
        ![pipelines[3].label isEqualToString:@"native_decoder_message_half_norm"])) return 0;
    unsigned stages=op==ND_MESSAGE?(message_half?4:3):op==ND_DEPTH && !depth_fused?(depth_prepared?3:2):1;
    for (unsigned i=0;i<stages;++i)
        if (!pipelines[i] || pipelines[i].maxTotalThreadsPerThreadgroup<32) return 0;
    if (message_half && (pipelines[0].maxTotalThreadsPerThreadgroup<576 ||
        pipelines[1].maxTotalThreadsPerThreadgroup<256 || pipelines[2].maxTotalThreadsPerThreadgroup<32 ||
        pipelines[3].maxTotalThreadsPerThreadgroup<576)) return 0;
    unsigned rms_slot=0, rms_threads=128;
    if (op==ND_RMS && pipelines[1]) {
        BOOL cached=[pipelines[1].label isEqualToString:@"native_decoder_rms_cached_2304"];
        BOOL mlx=[pipelines[1].label isEqualToString:@"native_decoder_rms_cached_mlx_2304"];
        rms_threads=mlx?576:128;
        if (((!cached && !mlx) || c.width==2304) && pipelines[1].threadExecutionWidth==32 &&
            pipelines[1].maxTotalThreadsPerThreadgroup>=rms_threads) rms_slot=1;
        else if ((cached || mlx) && pipelines[2] && pipelines[2].threadExecutionWidth==32 &&
            pipelines[2].maxTotalThreadsPerThreadgroup>=128) {
            rms_slot=2; rms_threads=128;
        }
    }
    if (op==ND_MESSAGE)
        for (unsigned i=0;i<stages;++i)
            if (pipelines[i].threadExecutionWidth!=32) return 0;
    if (depth_simd && (pipelines[0].threadExecutionWidth!=32 || pipelines[1].threadExecutionWidth!=32)) return 0;
    for (unsigned i=0;i<ND_BUFFER_COUNT;++i) {
        if (!bytes[i]) continue;
        id<MTLBuffer> b=views[i].buffer;
        size_t off=views[i].offset;
        if (!b || off%(message_half && (i==2 || i==3 || i==5 || i==6)?8:4) || off>b.length || bytes[i]>b.length-off) return 0;
        for (unsigned j=0;j<i;++j) {
            if (bytes[j] && b==views[j].buffer && off<views[j].offset+bytes[j] &&
                views[j].offset<off+bytes[i]) return 0;
        }
    }
    size_t count=(size_t)c.rows*c.width;
    size_t tasks[3]={count,0,0};
    if (op==ND_RMS) tasks[0]=c.rows;
    if (op==ND_DEPTH) {
        tasks[0]=(size_t)c.queries*c.rows*(c.blocks+1);
        tasks[1]=depth_simd?(size_t)c.rows*c.queries*((c.width-1)/32+1):count*c.queries;
        if (depth_prepared) {
            tasks[1]=(size_t)c.rows*c.queries;
            tasks[2]=count*c.queries;
        }
    }
    if (op==ND_MESSAGE) {
        tasks[0]=c.rows; tasks[1]=(size_t)c.rows*c.rank; tasks[2]=count;
    }
    id<MTLBuffer> dependencies[ND_BUFFER_COUNT];
    for (unsigned i=0;i<ND_BUFFER_COUNT;++i) dependencies[i]=bytes[i]?views[i].buffer:nil;
    for (unsigned stage=0;stage<stages;++stage) {
        [encoder setComputePipelineState:pipelines[rms_slot?rms_slot:stage]];
        for (unsigned i=0;i<ND_BUFFER_COUNT;++i)
            if (bytes[i]) [encoder setBuffer:views[i].buffer offset:views[i].offset atIndex:i];
        /* Bind a harmless dummy for shader arguments that are never accessed. */
        if (op==ND_DEPTH && !c.blocks)
            [encoder setBuffer:views[1].buffer offset:views[1].offset atIndex:0];
        if (op==ND_RMS && !c.weighted)
            [encoder setBuffer:views[0].buffer offset:views[0].offset atIndex:1];
        [encoder setBytes:&c length:sizeof(c) atIndex:8];
        if (rms_slot)
            [encoder dispatchThreadgroups:MTLSizeMake(c.rows,1,1)
                threadsPerThreadgroup:MTLSizeMake(rms_threads,1,1)];
        else if (depth_fused)
            [encoder dispatchThreadgroups:MTLSizeMake(c.rows,1,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        else if (message_half) {
            NSUInteger threads=(stage==0 || stage==3)?576:stage==1?256:32;
            NSUInteger groups=stage==0?c.rows*2:stage==1?c.rows*16:stage==2?c.rows*144:c.rows;
            [encoder dispatchThreadgroups:MTLSizeMake(groups,1,1)
                threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        } else if (op==ND_MESSAGE) {
            /* A full SIMD group per row or projection; pack independent
             * projections into one threadgroup for better occupancy. */
            NSUInteger maxThreads=pipelines[stage].maxTotalThreadsPerThreadgroup;
            NSUInteger simdGroups=!stage ? 1 : maxThreads>=128 ? 4 : maxThreads>=64 ? 2 : 1;
            NSUInteger groupCount=(tasks[stage]+simdGroups-1)/simdGroups;
            [encoder dispatchThreadgroups:MTLSizeMake(groupCount,1,1)
                threadsPerThreadgroup:MTLSizeMake(simdGroups*32,1,1)];
        } else if (depth_simd && (!depth_prepared || stage<2)) {
            [encoder dispatchThreadgroups:MTLSizeMake(tasks[stage],1,1)
                threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        } else {
            [encoder dispatchThreads:MTLSizeMake(tasks[stage],1,1)
                threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        native_buffer_barrier(encoder,dependencies,ND_BUFFER_COUNT);
    }
    return 1;
}
