#import "native_target_checkpoint.h"
#import "native_stage_counters.h"
#include "native_dflash2.h"
#include "native_dspark_metal.h"
#include "native_dspark_markov.h"
#include "native_draft_worker.h"
#include "native_runtime_config.h"
#include "native_build_features.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}

/* Shared storage is resolved only after the existing completion wait. */
static id<MTLCounterSampleBuffer> stage_buffer(id<MTLDevice> device, NSUInteger count) {
    if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        fprintf(stderr,"Metal stage-boundary counter sampling is unavailable\n");
        return nil;
    }
    for (id<MTLCounterSet> set in device.counterSets) {
        if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
        MTLCounterSampleBufferDescriptor *desc=[MTLCounterSampleBufferDescriptor new];
        desc.counterSet=set;
        desc.storageMode=MTLStorageModeShared;
        desc.sampleCount=count;
        desc.label=@"Standalone stage timestamps";
        NSError *error=nil;
        id<MTLCounterSampleBuffer> buffer=[device newCounterSampleBufferWithDescriptor:desc error:&error];
        if (!buffer) NSLog(@"%@",error);
        return buffer;
    }
    fprintf(stderr,"Metal timestamp counter set is unavailable\n");
    return nil;
}

/* Correlate the device's GPU timestamp units with monotonic host seconds,
 * using a midpoint to minimize the cost of the timestamp sampling call. */
static double correlate(id<MTLDevice> device, MTLTimestamp *gpu) {
    MTLTimestamp cpu=0;
    double before=now();
    [device sampleTimestamps:&cpu gpuTimestamp:gpu];
    return (before+now())*0.5;
}

static BOOL collect_stages(id<MTLCounterSampleBuffer> buffer, NSArray *stages,
    NSMutableDictionary *totals, double seconds_per_tick) {
    NSData *data=[buffer resolveCounterRange:NSMakeRange(0,2*stages.count)];
    if (!data || data.length!=2*stages.count*sizeof(MTLCounterResultTimestamp) ||
        !isfinite(seconds_per_tick) || seconds_per_tick<=0) return NO;
    const MTLCounterResultTimestamp *samples=data.bytes;
    for (NSUInteger i=0;i<stages.count;++i) {
        uint64_t first=samples[2*i].timestamp, last=samples[2*i+1].timestamp;
        NSMutableDictionary *stage=totals[stages[i]];
        if (!stage) {
            stage=[@{@"gpu_seconds":@0.0,@"encoder_count":@0,@"invalid_encoder_count":@0} mutableCopy];
            totals[stages[i]]=stage;
        }
        stage[@"encoder_count"]=@([stage[@"encoder_count"] unsignedLongLongValue]+1);
        if (first==MTLCounterErrorValue || last==MTLCounterErrorValue || !first || last<first) {
            stage[@"invalid_encoder_count"]=@([stage[@"invalid_encoder_count"] unsignedLongLongValue]+1);
        } else {
            stage[@"gpu_seconds"]=@([stage[@"gpu_seconds"] doubleValue]+(last-first)*seconds_per_tick);
        }
    }
    return YES;
}

static NSDictionary *phase_profile(NSDictionary *stages, double command_seconds) {
    double sum=0;
    NSUInteger encoders=0, invalid=0;
    for (NSDictionary *stage in stages.allValues) {
        sum+=[stage[@"gpu_seconds"] doubleValue];
        encoders+=[stage[@"encoder_count"] unsignedIntegerValue];
        invalid+=[stage[@"invalid_encoder_count"] unsignedIntegerValue];
    }
    return @{@"stages":stages,@"sum_stage_gpu_seconds":@(sum),
        @"command_gpu_seconds":@(command_seconds),@"encoder_count":@(encoders),
        @"invalid_encoder_count":@(invalid)};
}

static id<MTLLibrary> library(id<MTLDevice> device, NSString *directory, NSString *name) {
    NSError *error=nil;
    NSURL *url=[NSURL fileURLWithPath:[directory stringByAppendingPathComponent:name]];
    id<MTLLibrary> result=[device newLibraryWithURL:url error:&error];
    if (!result) NSLog(@"%@",error);
    return result;
}

/* Internal integration-test fixture switch only. This hook observes completed
 * actual Q without changing history/attention selection. Never a ranked-SSD
 * benchmark or evidence of asynchronous overlap. */
static BOOL split_contract_test;
static BOOL ranked_attention;
static uint64_t split_contract_visits, split_contract_commands;
static int check_split_readiness(void *user,const native_model_event *event,
    size_t first,uint32_t rows,const native_layer_metal_bindings *visit) {
    (void)user; (void)first;
    if (event->kind!=NATIVE_MODEL_LAYER || !visit->prepared_q_capture ||
        visit->prepared_q_capture.storageMode!=MTLStorageModeShared) return 0;
    const float *q=visit->prepared_q_capture.contents;
    for (size_t i=0;i<(size_t)rows*visit->prep.heads*visit->prep.dim;++i)
        if (!isfinite(q[i])) return 0;
    ++split_contract_visits;
    return 1;
}
static int run(native_target_checkpoint *target, native_model_checkpoint *decoder,
    id<MTLCommandQueue> queue, NSArray<NSNumber *> *inputs, uint32_t keep,
    NSMutableArray *picks, NSMutableArray *all_picks, BOOL greedy, double *gpu_seconds,
    id<MTLCounterSampleBuffer> counters, NSMutableDictionary *stage_totals,
    id<MTLBuffer> full_logits, FILE *logit_file, id<MTLBuffer> visit_trace, FILE *trace_file,
    native_dflash2 *draft, native_dspark *dspark, id<MTLBuffer> taps,
    id<MTLBuffer> packed_taps, double *dspark_push_gpu, BOOL region_profile,
    id<MTLCommandQueue> draft_queue) {
    @autoreleasepool {
        uint32_t rows=(uint32_t)inputs.count;
        int32_t *ids=native_target_checkpoint_ids(target).contents;
        const int32_t *out=native_target_checkpoint_picks(target).contents;
        const native_target_checkpoint_plan *plan=native_target_checkpoint_get_plan(target);
        for (uint32_t i=0;i<rows;++i) {
            long long id_value=inputs[i].longLongValue;
            if (id_value<0 || id_value>=plan->embedding.vocabulary) return 0;
            ids[i]=(int32_t)id_value;
        }
        id<MTLCommandBuffer> cb=[queue commandBuffer];
        NSMutableArray *stages=nil;
        if (counters) {
            stages=[NSMutableArray array];
            objc_setAssociatedObject(cb,native_stage_key(),@{@"buffer":counters,@"stages":stages,
                @"regions":@(region_profile)},
                OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        if (split_contract_test || ranked_attention) {
            if (counters) return 0;
            id<MTLCommandBuffer> final=nil;
            if (!native_target_checkpoint_encode_split(target,decoder,cb,queue,rows,
                NULL,full_logits,0,
                ranked_attention?native_model_checkpoint_ssd_ranked_ready:check_split_readiness,
                ranked_attention?decoder:NULL,&final)) return 0;
            if (final!=cb) ++split_contract_commands;
            cb=final;
        } else if (!native_target_checkpoint_encode_logits(target,decoder,cb,rows,NULL,full_logits)) return 0;
        MTLTimestamp gpu_start=0, gpu_end=0;
        double host_start=counters?correlate(cb.device,&gpu_start):0;
        [cb commit]; [cb waitUntilCompleted];
        if (cb.status!=MTLCommandBufferStatusCompleted) {
            NSLog(@"%@",cb.error);
            native_target_checkpoint_finish(target,0);
            return 0;
        }
        *gpu_seconds+=cb.GPUEndTime-cb.GPUStartTime;
        if (counters) {
            double host_end=correlate(cb.device,&gpu_end);
            if (gpu_end<=gpu_start || !collect_stages(counters,stages,stage_totals,
                (host_end-host_start)/(gpu_end-gpu_start))) {
                fprintf(stderr,"Unable to resolve/calibrate stage timestamps\n");
                native_target_checkpoint_finish(target,0);
                return 0;
            }
        }
        for (uint32_t i=0;i<rows;++i) {
            if (out[i]<0 || (uint32_t)out[i]>=plan->head.vocabulary) {
                native_target_checkpoint_finish(target,0);
                return 0;
            }
        }
        if (greedy) {
            keep=1;
            while (keep<rows && out[keep-1]==ids[keep]) ++keep;
        }
        uint32_t position=native_model_checkpoint_position(decoder);
        if (!native_target_checkpoint_finish(target,keep)) return 0;
        if (draft || dspark) {
            const float *src=taps.contents;
            float packed[DFLASH2_BLOCK*DFLASH2_TAPS*DFLASH2_HIDDEN];
            for (uint32_t r=0;r<keep;++r)
                for (uint32_t t=0;t<DFLASH2_TAPS;++t)
                    memcpy(packed+(r*DFLASH2_TAPS+t)*DFLASH2_HIDDEN,
                        src+(t*rows+r)*DFLASH2_HIDDEN,DFLASH2_HIDDEN*sizeof(float));
            if (draft && !native_dflash2_push(draft,packed,keep,position)) return 0;
            if (dspark) {
                memcpy(packed_taps.contents,packed,(size_t)keep*DFLASH2_TAPS*DFLASH2_HIDDEN*sizeof(float));
                id<MTLCommandBuffer> push=[draft_queue commandBuffer];
                if (!native_dspark_encode_push(dspark,push,packed_taps,keep,position)) return 0;
                [push commit]; [push waitUntilCompleted];
                BOOL success=push.status==MTLCommandBufferStatusCompleted;
                if (!native_dspark_finish_push(dspark,success) || !success) return 0;
                *dspark_push_gpu+=push.GPUEndTime-push.GPUStartTime;
            }
        }
        if (logit_file && fwrite(full_logits.contents,sizeof(float),
            (size_t)keep*plan->head.vocabulary,logit_file)!=(size_t)keep*plan->head.vocabulary) return 0;
        if (trace_file) {
            size_t roots=3*native_model_checkpoint_geometry(decoder)->cache.slot_count;
            const float *values=visit_trace.contents;
            for (uint32_t row=0;row<keep;++row)
                for (size_t root=0;root<roots;++root)
                    if (fwrite(values+(root*rows+row)*2304,sizeof(float),2304,trace_file)!=2304) return 0;
        }
        for (uint32_t i=0;i<keep;++i) [picks addObject:@(out[i])];
        if (all_picks) for (uint32_t i=0;i<rows;++i) [all_picks addObject:@(out[i])];
        return 1;
    }
}

static int propose_dspark(native_target_checkpoint *target, native_dspark *draft,
    native_dspark_coreml *coreml, native_dspark_markov *markov,
    id<MTLCommandQueue> queue, id<MTLBuffer> embedding, id<MTLBuffer> hidden,
    NSArray<id<MTLBuffer>> *tokens, NSMutableArray *inputs, NSUInteger rows,
    double *gpu_seconds, id<MTLCounterSampleBuffer> counters, NSMutableDictionary *totals,
    native_model_checkpoint *decoder, BOOL feature_prefetch) {
    if (rows<=1) return 1;
    uint32_t anchor=[inputs[0] unsignedIntValue];
    *(uint32_t *)native_target_checkpoint_ids(target).contents=anchor;
    *(uint32_t *)tokens[0].contents=anchor;
    id<MTLCommandBuffer> cb=[queue commandBuffer];
    if (coreml) {
        if (!native_target_checkpoint_draft_embedding(target,cb,1,embedding)) return 0;
        [cb commit]; [cb waitUntilCompleted];
        if (cb.status!=MTLCommandBufferStatusCompleted) return 0;
        *gpu_seconds+=cb.GPUEndTime-cb.GPUStartTime;
        if (!native_dspark_coreml_backbone(draft,coreml,embedding)) return 0;
        cb=[queue commandBuffer];
    }
    NSMutableArray *stages=counters?[NSMutableArray array]:nil;
    if (counters)
        objc_setAssociatedObject(cb,native_stage_key(),@{@"buffer":counters,@"stages":stages},OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    if (!coreml && (!native_target_checkpoint_draft_embedding(target,cb,1,embedding) ||
        !native_dspark_encode_backbone(draft,cb,embedding))) return 0;
    // Optional diagnostic boundary: expose completed backbone features while
    // the sequential Markov/head work runs. These are NOT corrected hidden.
    if (feature_prefetch && !coreml) {
        [cb commit]; [cb waitUntilCompleted];
        if (cb.status!=MTLCommandBufferStatusCompleted) return 0;
        *gpu_seconds+=cb.GPUEndTime-cb.GPUStartTime;
        cb=[queue commandBuffer];
        stages=counters?[NSMutableArray array]:nil;
        if (counters)
            objc_setAssociatedObject(cb,native_stage_key(),@{@"buffer":counters,@"stages":stages},OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    if (!markov) for (uint32_t s=1;s<rows;++s)
        if (!native_dspark_encode_step(draft,cb,s,tokens[s-1],hidden) ||
            !native_target_checkpoint_draft_pick(target,cb,hidden,tokens[s])) return 0;
    MTLTimestamp gpu_start=0, gpu_end=0;
    double host_start=counters?correlate(cb.device,&gpu_start):0;
    if (!(coreml && markov)) {
        [cb commit];
        int feature_ok=!feature_prefetch || native_model_checkpoint_ssd_feature_prefetch(decoder,
            (const float *)native_dspark_backbone_hidden(draft).contents+DFLASH2_HIDDEN,
            (uint32_t)rows-1,DFLASH2_HIDDEN);
        [cb waitUntilCompleted];
        if (!feature_ok || cb.status!=MTLCommandBufferStatusCompleted) return 0;
    }
    if (counters && !(coreml && markov)) {
        double host_end=correlate(cb.device,&gpu_end);
        if (gpu_end<=gpu_start || !collect_stages(counters,stages,totals,
            (host_end-host_start)/(gpu_end-gpu_start))) return 0;
    }
    if (!(coreml && markov)) *gpu_seconds+=cb.GPUEndTime-cb.GPUStartTime;
    if (markov) {
        if (feature_prefetch && coreml && !native_model_checkpoint_ssd_feature_prefetch(decoder,
            (const float *)native_dspark_backbone_hidden(draft).contents+DFLASH2_HIDDEN,
            (uint32_t)rows-1,DFLASH2_HIDDEN)) return 0;
        int32_t ids[8];
        char error[512]={0};
        if (!native_dspark_markov_propose(markov,(int32_t)anchor,
            native_dspark_backbone_hidden(draft).contents,
            native_dspark_markov_context(draft).contents,ids,error,sizeof(error))) {
            fprintf(stderr,"DSpark Core ML Markov: %s\n",error);
            return 0;
        }
        for (NSUInteger s=1;s<rows;++s) *(uint32_t *)tokens[s].contents=(uint32_t)ids[s];
    }
    for (NSUInteger s=1;s<rows;++s) {
        uint32_t token=*(uint32_t *)tokens[s].contents;
        if (token>=DFLASH2_VALID_VOCAB) return 0;
        [inputs addObject:@(token)];
    }
    return 1;
}

static NSDictionary *feature_profile(native_model_checkpoint *decoder) {
    native_model_ssd_feature_stats s;
    if (!native_model_checkpoint_ssd_feature_stats(decoder,&s)) return nil;
    NSMutableDictionary *profile=[NSMutableDictionary dictionary];
#define FEATURE_STAT(k) profile[@#k]=@(s.k)
    FEATURE_STAT(submitted); FEATURE_STAT(completed); FEATURE_STAT(fallback); FEATURE_STAT(failures);
    FEATURE_STAT(requested_rows); FEATURE_STAT(predicted_rows); FEATURE_STAT(evaluated_rows);
    FEATURE_STAT(actual_pages); FEATURE_STAT(predicted_pages); FEATURE_STAT(matched_pages);
    FEATURE_STAT(index_pages); FEATURE_STAT(index_matched_pages);
    FEATURE_STAT(extra_read_bytes); FEATURE_STAT(diagnostic_read_bytes);
    FEATURE_STAT(allocated_bytes); FEATURE_STAT(capture_bytes); FEATURE_STAT(hot_cache_bytes);
    FEATURE_STAT(hot_cache_hits); FEATURE_STAT(slot_read_bytes);
    FEATURE_STAT(exemplar_count); FEATURE_STAT(exemplar_capacity); FEATURE_STAT(top_pages);
    FEATURE_STAT(visits); FEATURE_STAT(enabled); FEATURE_STAT(covered_rows);
    FEATURE_STAT(covered_actual_pages); FEATURE_STAT(observed_rows);
    FEATURE_STAT(prediction_seconds); FEATURE_STAT(worker_seconds); FEATURE_STAT(wait_seconds);
    FEATURE_STAT(diagnostic_seconds); FEATURE_STAT(similarity_sum);
#undef FEATURE_STAT
    if (s.actual_pages) {
        profile[@"ranked_page_recall"]=@((double)s.matched_pages/s.actual_pages);
        profile[@"newest_index_recall"]=@((double)s.index_matched_pages/s.actual_pages);
    }
    if (s.covered_actual_pages)
        profile[@"covered_ranked_page_recall"]=@((double)s.matched_pages/s.covered_actual_pages);
    if (s.evaluated_rows) profile[@"row_coverage"]=@((double)s.covered_rows/s.evaluated_rows);
    if (s.predicted_rows) profile[@"mean_similarity"]=@(s.similarity_sum/s.predicted_rows);
    return profile;
}

static NSDictionary *feature_replay_profile(native_model_checkpoint *decoder) {
    native_ssd_feature_replay_stats s;
    if (!native_model_checkpoint_ssd_feature_replay_stats(decoder,&s)) return nil;
    NSMutableDictionary *profile=[NSMutableDictionary dictionary];
#define REPLAY_STAT(k) profile[@#k]=@(s.k)
    REPLAY_STAT(visits); REPLAY_STAT(failures); REPLAY_STAT(parity_failures);
    REPLAY_STAT(baseline_read_bytes); REPLAY_STAT(preload_read_bytes); REPLAY_STAT(demand_read_bytes);
    REPLAY_STAT(baseline_cache_hits); REPLAY_STAT(preload_cache_hits); REPLAY_STAT(demand_cache_hits);
    REPLAY_STAT(baseline_cache_misses); REPLAY_STAT(preload_cache_misses); REPLAY_STAT(demand_cache_misses);
    REPLAY_STAT(baseline_seconds); REPLAY_STAT(preload_seconds); REPLAY_STAT(demand_seconds);
#undef REPLAY_STAT
    return profile;
}

static int propose(native_target_checkpoint *target, native_dflash2 *draft,
    id<MTLCommandQueue> queue, id<MTLBuffer> embedding, id<MTLBuffer> hidden,
    id<MTLBuffer> logits, NSMutableArray *inputs, NSUInteger rows,
    native_model_checkpoint *decoder, BOOL feature_prefetch) {
    if (rows<=1) return 1;
    int32_t *ids=native_target_checkpoint_ids(target).contents;
    ids[0]=[inputs[0] intValue];
    for (unsigned i=1;i<DFLASH2_BLOCK;++i) ids[i]=DFLASH2_MASK;
    id<MTLCommandBuffer> cb=[queue commandBuffer];
    if (!native_target_checkpoint_draft_embedding(target,cb,DFLASH2_BLOCK,embedding)) return 0;
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) return 0;
    if (!native_dflash2_hidden(draft,embedding.contents,hidden.contents)) return 0;
    cb=[queue commandBuffer];
    if (!native_target_checkpoint_draft_head(target,cb,DFLASH2_BLOCK,hidden,logits)) return 0;
    [cb commit];
    // Hidden row one selects the first proposal, corresponding to verifier
    // input row zero. The final verifier row has no draft-feature counterpart.
    int feature_ok=!feature_prefetch || native_model_checkpoint_ssd_feature_prefetch(decoder,
        (const float *)hidden.contents+DFLASH2_HIDDEN,(uint32_t)rows-1,DFLASH2_HIDDEN);
    [cb waitUntilCompleted];
    if (!feature_ok || cb.status!=MTLCommandBufferStatusCompleted) return 0;
    /* Packed target omits padded vocabulary rows. The drafter's selector
     * uses the checkpoint's padded row stride but examines only valid IDs. */
    float *raw=logits.contents;
    for (unsigned r=DFLASH2_BLOCK-1;r>0;--r)
        memmove(raw+r*DFLASH2_VOCAB,raw+r*DFLASH2_VALID_VOCAB,
            DFLASH2_VALID_VOCAB*sizeof(float));
    uint32_t proposals[DFLASH2_BLOCK-1];
    if (!native_dflash2_select(draft,(float *)hidden.contents+DFLASH2_HIDDEN,
        (float *)logits.contents+DFLASH2_VOCAB,rows-1,ids[0],proposals)) return 0;
    for (NSUInteger i=0;i<rows-1;++i) [inputs addObject:@(proposals[i])];
    return 1;
}

/* Fixed caller-owned job storage. References remain owned by main until wait.
 * The target's shared draft scratch is exclusively leased to this task; no
 * verifier command may access it before the result has been consumed. */
typedef struct {
    native_target_checkpoint *target;
    native_dflash2 *draft;
    native_dspark *dspark;
    native_dspark_coreml *coreml;
    native_dspark_markov *markov;
    native_model_checkpoint *decoder;
    id<MTLCommandQueue> __unsafe_unretained queue;
    id<MTLBuffer> __unsafe_unretained embedding, hidden, logits;
    NSArray<id<MTLBuffer>> *__unsafe_unretained tokens;
    NSMutableArray *__unsafe_unretained inputs;
    id<MTLCounterSampleBuffer> __unsafe_unretained counters;
    NSMutableDictionary *__unsafe_unretained stages;
    NSUInteger rows;
    BOOL feature_prefetch;
    double *gpu_seconds;
    double seconds;
    int error;
} draft_job;

static int execute_draft_job(void *opaque) {
    draft_job *job=opaque;
    @autoreleasepool {
        double start=now();
        errno=0;
        int success=job->draft?
            propose(job->target,job->draft,job->queue,job->embedding,job->hidden,
                job->logits,job->inputs,job->rows,job->decoder,job->feature_prefetch):
            propose_dspark(job->target,job->dspark,job->coreml,job->markov,job->queue,
                job->embedding,job->hidden,job->tokens,job->inputs,job->rows,
                job->gpu_seconds,job->counters,job->stages,job->decoder,job->feature_prefetch);
        job->error=success?0:(errno?errno:EIO);
        job->seconds=now()-start;
        return success;
    }
}

int main(int argc,char **argv) {
    if (argc!=4) return 2;
    @autoreleasepool {
        NSData *data=[NSData dataWithContentsOfFile:@(argv[3])];
        CHECK(data);
        NSDictionary *spec=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        CHECK([spec isKindOfClass:NSDictionary.class]);
        if (spec[@"runtime_config"]) {
            CHECK([spec[@"runtime_config"] isKindOfClass:NSString.class]);
            spec=native_runtime_configure(@(argv[2]),spec[@"runtime_config"],spec,NO);
            CHECK(spec);
        }
#if NATIVE_DISABLE_DEBUG
        if ([spec[@"profile_stages"] boolValue] || [spec[@"profile_decode_only"] boolValue] ||
            [spec[@"profile_verification_regions"] boolValue] || spec[@"visit_trace_raw"]) {
            fprintf(stderr,"Debug instrumentation disabled at build time; rebuild with disable_debug=false\n");
            return 2;
        }
#endif
        NSArray *prompt=spec[@"prompt_ids"], *reference=spec[@"output_ids"], *teacher=spec[@"decode_ids"];
        uint32_t count=[spec[@"tokens"] unsignedIntValue], capacity=[spec[@"context"] unsignedIntValue];
        uint32_t width=[spec[@"width"] unsignedIntValue], prefill=[spec[@"prefill_width"] unsignedIntValue];
        BOOL greedy=[spec[@"mode"] isEqual:@"greedy"];
        NSString *draft_path=spec[@"dflash2_checkpoint"];
        NSString *dspark_path=spec[@"dspark_checkpoint"];
        /* Qualification only: propose from the teacher anchor, preload from
         * native draft features, then discard proposal IDs. Both arms still
         * consume exactly the same teacher inputs and accepted prefixes. */
        BOOL teacher_draft=[spec[@"teacher_draft_features"] boolValue];
        CHECK(!teacher_draft || (!greedy && [spec[@"ssd_actual_q_ranked"] boolValue] &&
            (draft_path || dspark_path)));
        CHECK(!draft_path || ((greedy || teacher_draft) && width==DFLASH2_BLOCK));
        CHECK(!dspark_path || (!draft_path && (greedy || teacher_draft) && width==DFLASH2_BLOCK));
        CHECK(prompt.count && count && capacity>=prompt.count && count-1<=capacity-prompt.count);
        CHECK((width==1 || width==8) && prefill>=1 && prefill<=8);
        CHECK(greedy || teacher.count>=count-1);
        double start=now();
        initialized_model model={0};
        CHECK(initialized_model_load(&model,argv[1],1));
        uint32_t passes=[spec[@"loop_passes"] unsignedIntValue];
        if (passes) json_object_object_add(model.weights.config,"loop_passes",json_object_new_int64(passes));
        BOOL shared=[spec[@"shared_loop_kv"] boolValue];
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        CHECK(device);
        NSString *directory=@(argv[2]);
        uint32_t max_rows=MAX(width,prefill);
        native_target_checkpoint *target=native_target_checkpoint_create(device,
            library(device,directory,@"native_acceptance.metallib"),&model,max_rows,NULL,0);
        CHECK(target);
        NSString *logit_path=spec[@"full_logits_raw"];
        CHECK(!logit_path || !greedy);
        uint32_t vocabulary=native_target_checkpoint_get_plan(target)->head.vocabulary;
        id<MTLBuffer> full_logits=nil;
        FILE *logit_file=NULL;
        if (logit_path) {
            full_logits=[device newBufferWithLength:(size_t)max_rows*vocabulary*sizeof(float)
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            CHECK(full_logits);
            logit_file=fopen(logit_path.fileSystemRepresentation,"wb");
            CHECK(logit_file);
        }
        ranked_attention=[spec[@"ssd_actual_q_ranked"] boolValue];
        BOOL streaming=[spec[@"ssd_adaptive_stream"] boolValue];
        CHECK(!streaming || ranked_attention);
        if (ranked_attention) {
            CHECK(![spec[@"ssd_feature_replay"] boolValue] &&
                ![spec[@"ssd_speculative_prefetch"] boolValue] &&
                ![spec[@"ssd_prefetch_validation"] boolValue] &&
                ![spec[@"ssd_split_contract_test"] boolValue]);
        }
        CHECK(setenv("NATIVE_SSD_ACTUAL_Q_RANKED",ranked_attention?"1":"0",1)==0);
        native_model_checkpoint *decoder=native_model_checkpoint_create(device,
            library(device,directory,@"native_decoder_metal.metallib"),
            library(device,directory,@"native_attention_prep_metal.metallib"),
            library(device,directory,@"native_kv_metal.metallib"),
            library(device,directory,@"native_conv_metal.metallib"),&model,max_rows,capacity,shared,1);
        CHECK(decoder);
        native_model_kv_memory initial_memory;
        CHECK(native_model_checkpoint_kv_memory(decoder,&initial_memory));
        BOOL feature_prefetch=[spec[@"ssd_feature_prefetch"] boolValue] && initial_memory.ssd_slots;
        split_contract_test=[spec[@"ssd_split_contract_test"] boolValue];
        BOOL feature_observe=(ranked_attention || split_contract_test || [spec[@"ssd_feature_prefetch"] boolValue] ||
            [spec[@"ssd_feature_observe"] boolValue]) && initial_memory.ssd_slots;
        CHECK(!feature_observe || !greedy || draft_path || dspark_path);
        if (feature_observe)
            CHECK(native_model_checkpoint_ssd_feature_enable(decoder,16,0.0f,
                ranked_attention?initial_memory.ssd_recent_pages:4));
        BOOL feature_replay=[spec[@"ssd_feature_replay"] boolValue];
        CHECK(!feature_replay || [spec[@"ssd_feature_prefetch"] boolValue]);
        if (feature_replay)
            CHECK(native_model_checkpoint_ssd_feature_replay_enable(decoder));
        NSString *trace_path=spec[@"visit_trace_raw"];
        CHECK(!trace_path || !greedy);
        id<MTLBuffer> visit_trace=trace_path?native_model_checkpoint_enable_visit_trace(decoder):nil;
        FILE *trace_file=trace_path?fopen(trace_path.fileSystemRepresentation,"wb"):NULL;
        CHECK(!trace_path || (visit_trace && trace_file));
        native_dflash2 *draft=NULL;
        native_dspark *dspark=NULL;
        native_dspark_coreml *coreml=NULL;
        native_dspark_markov *markov=NULL;
        id<MTLBuffer> packed_taps=nil;
        NSMutableArray<id<MTLBuffer>> *draft_tokens=[NSMutableArray array];
        id<MTLBuffer> taps=nil, draft_embedding=nil, draft_hidden=nil, draft_logits=nil;
        if (draft_path) {
            const native_target_checkpoint_plan *plan=native_target_checkpoint_get_plan(target);
            CHECK(plan->head.vocabulary==DFLASH2_VALID_VOCAB &&
                plan->embedding.vocabulary==DFLASH2_VOCAB);
            json_object *mtp=json_object_object_get(model.weights.checkpoint.config,"mtp_config");
            json_object *visits=json_object_object_get(mtp,"target_layer_ids");
            const int expected[]={5,23,41,48};
            CHECK(visits && json_object_array_length(visits)==DFLASH2_TAPS);
            for (unsigned i=0;i<DFLASH2_TAPS;++i)
                CHECK(json_object_get_int(json_object_array_get_idx(visits,i))==expected[i]);
            NSString *backend=spec[@"dflash2_backend"] ?: @"cpu";
            NSString *config=[draft_path stringByAppendingPathComponent:@"config.json"];
            NSString *weights=[draft_path stringByAppendingPathComponent:@"model.safetensors"];
            if ([backend isEqualToString:@"cpu"]) draft=native_dflash2_open(config.fileSystemRepresentation,weights.fileSystemRepresentation);
            else {
                CHECK([backend isEqualToString:@"metal-bf16"] || [backend isEqualToString:@"metal-q4"]);
                draft=native_dflash2_open_metal(config.fileSystemRepresentation,weights.fileSystemRepresentation,
                    [directory stringByAppendingPathComponent:@"native_dflash2_metal.metallib"].fileSystemRepresentation,
                    [backend isEqualToString:@"metal-q4"]);
            }
            CHECK(draft);
            taps=native_model_checkpoint_enable_dflash_taps(decoder);
            draft_embedding=[device newBufferWithLength:DFLASH2_BLOCK*DFLASH2_HIDDEN*sizeof(float)
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            draft_hidden=[device newBufferWithLength:DFLASH2_BLOCK*DFLASH2_HIDDEN*sizeof(float)
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            draft_logits=[device newBufferWithLength:DFLASH2_BLOCK*DFLASH2_VOCAB*sizeof(float)
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            CHECK(taps && draft_embedding && draft_hidden && draft_logits);
        }
        if (dspark_path) {
            NSString *config=[dspark_path stringByAppendingPathComponent:@"config.json"];
            NSString *weights=[dspark_path stringByAppendingPathComponent:@"mtp.safetensors"];
            dspark=native_dspark_create(device,library(device,directory,@"native_dspark.metallib"),
                config.fileSystemRepresentation,weights.fileSystemRepresentation,capacity);
            CHECK(dspark);
            NSString *markov_path=spec[@"dspark_coreml_markov"];
            if (markov_path) {
                char error[512]={0};
                markov=native_dspark_markov_open(markov_path.fileSystemRepresentation,8,2304,
                    DFLASH2_VALID_VOCAB,0,error,sizeof(error));
                if (!markov) fprintf(stderr,"DSpark Core ML Markov: %s\n",error);
                CHECK(markov);
            }
            NSString *coreml_path=spec[@"dspark_coreml_backbone"];
            if (coreml_path) {
                uint32_t coreml_capacity=[spec[@"dspark_coreml_capacity"] unsignedIntValue];
                CHECK(coreml_capacity>=prompt.count+count-1);
                coreml=native_dspark_coreml_create(coreml_path.fileSystemRepresentation,coreml_capacity,0);
                CHECK(coreml);
            }
            taps=native_model_checkpoint_enable_dflash_taps(decoder);
            MTLResourceOptions options=MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked;
            packed_taps=[device newBufferWithLength:DFLASH2_BLOCK*DFLASH2_TAPS*DFLASH2_HIDDEN*sizeof(float) options:options];
            draft_embedding=[device newBufferWithLength:DFLASH2_HIDDEN*sizeof(float) options:options];
            draft_hidden=[device newBufferWithLength:DFLASH2_HIDDEN*sizeof(float) options:options];
            CHECK(taps && packed_taps && draft_embedding && draft_hidden);
            for (unsigned i=0;i<DFLASH2_BLOCK;++i) {
                id<MTLBuffer> token=[device newBufferWithLength:sizeof(uint32_t) options:options];
                CHECK(token);
                [draft_tokens addObject:token];
            }
        }
        passes=(uint32_t)native_model_checkpoint_geometry(decoder)->passes;
        initialized_model_free(&model);
        id<MTLCommandQueue> queue=[device newCommandQueue];
        if (streaming)
            CHECK(native_model_checkpoint_ssd_stream_enable(decoder,
                initial_memory.ssd_slots?library(device,directory,@"native_ssd_stream_metal.metallib"):nil,
                queue,spec[@"ssd_stream_chunk_pages"]?
                    [spec[@"ssd_stream_chunk_pages"] unsignedIntValue]:32));
        CHECK(queue);
        queue.label=@"Inkling target verification";
        BOOL background=[spec[@"draft_background"] boolValue];
        CHECK(!background || draft || dspark);
        id<MTLCommandQueue> draft_queue=background?[device newCommandQueue]:queue;
        CHECK(draft_queue);
        if (background) draft_queue.label=@"Inkling isolated draft work";
        native_draft_worker draft_worker;
        if (background) CHECK(native_draft_worker_create(&draft_worker)==0);
        draft_job job={0};
        double draft_worker_wait_seconds=0;
        uint32_t draft_jobs=0;
        id<MTLCounterSampleBuffer> counters=nil;
        NSMutableDictionary *prefill_stages=[NSMutableDictionary dictionary];
        NSMutableDictionary *decode_stages=[NSMutableDictionary dictionary];
        NSMutableDictionary *dspark_stages=[NSMutableDictionary dictionary];
        if ([spec[@"profile_stages"] boolValue]) {
            const native_model_checkpoint_plan *geometry=native_model_checkpoint_geometry(decoder);
            NSUInteger spans=shared?max_rows:1;
            /* Generous bound for each physical visit, loop copies and roots. */
            NSUInteger samples=2*(64*(geometry->cache.slot_count+passes+1)*spans+8);
            counters=stage_buffer(device,MIN(samples,4096));
            CHECK(counters);
        }
        double load_seconds=now()-start, prefill_gpu=0, decode_gpu=0;
        double dspark_push_gpu=0, dspark_proposal_gpu=0, dspark_proposal_seconds=0;
        BOOL decode_only=[spec[@"profile_decode_only"] boolValue];
        BOOL region_profile=[spec[@"profile_verification_regions"] boolValue];
        NSMutableArray *prefill_picks=[NSMutableArray array], *output=[NSMutableArray array];
        NSMutableArray *windows=[NSMutableArray array];
        start=now();
        for (NSUInteger pos=0;pos<prompt.count;) {
            NSUInteger rows=MIN(prefill,prompt.count-pos);
            CHECK(run(target,decoder,queue,[prompt subarrayWithRange:NSMakeRange(pos,rows)],
                (uint32_t)rows,prefill_picks,nil,NO,&prefill_gpu,decode_only?nil:counters,prefill_stages,full_logits,logit_file,visit_trace,trace_file,draft,dspark,taps,packed_taps,&dspark_push_gpu,NO,draft_queue));
            pos+=rows;
        }
        [output addObject:prefill_picks.lastObject];
        double prefill_seconds=now()-start;
        double dspark_prefill_push_gpu=dspark_push_gpu;
        dspark_push_gpu=0;
        start=now();
        NSUInteger proposed=0, matched=0;
        while (output.count<count) {
            NSUInteger pos=output.count-1, remaining=count-output.count;
            NSMutableArray *inputs=[NSMutableArray array];
            NSUInteger rows=MIN(width,remaining);
            if ((!background && [spec[@"ssd_speculative_prefetch"] boolValue]) ||
                [spec[@"ssd_prefetch_validation"] boolValue]) {
                CHECK((greedy && (draft || dspark)) ||
                    (!greedy && [spec[@"ssd_prefetch_validation"] boolValue]));
                CHECK(native_model_checkpoint_ssd_prefetch(decoder,(uint32_t)rows));
            }
            if (greedy) {
                [inputs addObject:output.lastObject];
                // Optional reference proposals are only for a replay/verification benchmark.
                if (background) {
                    job=(draft_job){.target=target,.draft=draft,.dspark=dspark,
                        .coreml=coreml,.markov=markov,.decoder=decoder,.queue=draft_queue,
                        .embedding=draft_embedding,.hidden=draft_hidden,.logits=draft_logits,
                        .tokens=draft_tokens,.inputs=inputs,.counters=counters,.stages=dspark_stages,
                        .rows=rows,.feature_prefetch=feature_prefetch,.gpu_seconds=&dspark_proposal_gpu};
                    CHECK(native_draft_worker_submit(&draft_worker,execute_draft_job,&job)==0);
                    /* Nonblocking submit returns ownership of the host thread.
                     * Current verifier requires the complete proposals: only
                     * independent host work may be placed before this join. */
                    int staging_ok=![spec[@"ssd_speculative_prefetch"] boolValue] ||
                        native_model_checkpoint_ssd_prefetch(decoder,(uint32_t)rows);
                    double wait_start=now();
                    int success=0;
                    int wait_error=native_draft_worker_wait(&draft_worker,&success);
                    draft_worker_wait_seconds+=now()-wait_start;
                    CHECK(wait_error==0);
                    CHECK(staging_ok);
                    if (!success) fprintf(stderr,"Draft worker failed: %s\n",strerror(job.error));
                    CHECK(success);
                    ++draft_jobs;
                    if (dspark) dspark_proposal_seconds+=job.seconds;
                } else if (draft) {
                    CHECK(propose(target,draft,queue,draft_embedding,draft_hidden,draft_logits,inputs,rows,
                        decoder,feature_prefetch));
                } else if (dspark) {
                    double proposal_start=now();
                    CHECK(propose_dspark(target,dspark,coreml,markov,queue,draft_embedding,draft_hidden,draft_tokens,inputs,rows,&dspark_proposal_gpu,counters,dspark_stages,
                        decoder,feature_prefetch));
                    dspark_proposal_seconds+=now()-proposal_start;
                } else {
                    for (NSUInteger i=1;i<rows && pos+i<reference.count;++i)
                        [inputs addObject:reference[pos+i]];
                }
            } else {
                if (teacher_draft) {
                    NSMutableArray *proposals=[NSMutableArray arrayWithObject:teacher[pos]];
                    if (draft) {
                        CHECK(propose(target,draft,queue,draft_embedding,draft_hidden,draft_logits,
                            proposals,rows,decoder,feature_prefetch));
                    } else {
                        CHECK(propose_dspark(target,dspark,coreml,markov,queue,draft_embedding,
                            draft_hidden,draft_tokens,proposals,rows,&dspark_proposal_gpu,
                            counters,dspark_stages,decoder,feature_prefetch));
                    }
                }
                [inputs addObjectsFromArray:[teacher subarrayWithRange:NSMakeRange(pos,rows)]];
            }
            NSUInteger before=output.count;
            NSMutableArray *all_picks=[NSMutableArray array];
            CHECK(run(target,decoder,queue,inputs,(uint32_t)inputs.count,output,all_picks,greedy,&decode_gpu,counters,decode_stages,full_logits,logit_file,visit_trace,trace_file,draft,dspark,taps,packed_taps,&dspark_push_gpu,region_profile,draft_queue));
            if (draft || dspark) {
                proposed+=inputs.count-1;
                matched+=output.count-before-1;
            }
            [windows addObject:@{@"position":@(prompt.count+pos), @"input_ids":inputs,
                @"accepted":@(output.count-before), @"picks":all_picks}];
        }
        double decode_seconds=now()-start;
        if (background) CHECK(native_draft_worker_destroy(&draft_worker)==0);
        if (logit_file) CHECK(fclose(logit_file)==0);
        if (trace_file) CHECK(fclose(trace_file)==0);
        CHECK(native_model_checkpoint_position(decoder)==prompt.count+count-1);
        native_model_kv_memory kv_memory;
        CHECK(native_model_checkpoint_kv_memory(decoder,&kv_memory));
        NSMutableDictionary *report=[@{@"draft_background":@(background),
            @"teacher_draft_features":@(teacher_draft),
            @"draft_queue_isolated":@(background && draft_queue!=queue),
            @"draft_worker_jobs":@(draft_jobs), @"draft_worker_wait_seconds":@(draft_worker_wait_seconds),
            @"mode":spec[@"mode"], @"width":@(width),
            @"prefill_width":@(prefill), @"context":@(capacity), @"prompt_ids":prompt,
            @"loop_passes":@(passes), @"shared_loop_kv":@(shared),
            @"output_ids":output, @"prefill_picks":prefill_picks, @"windows":windows,
            @"load_seconds":@(load_seconds), @"first_token_seconds":@(prefill_seconds),
            @"decode_seconds":@(decode_seconds), @"decode_gpu_seconds":@(decode_gpu),
            @"prefill_gpu_seconds":@(prefill_gpu), @"wall_seconds":@(prefill_seconds+decode_seconds),
            @"decode_tokens_per_second":@(count>1?(count-1)/decode_seconds:0),
            @"kv_global_allocated_bytes":@(kv_memory.global_bytes),
            @"kv_sliding_allocated_bytes":@(kv_memory.sliding_bytes),
            @"kv_cold_allocated_bytes":@(kv_memory.cold_bytes),
            @"kv_ssd_slots":@(kv_memory.ssd_slots),
            @"kv_ssd_sink_tokens":@(kv_memory.ssd_sink_tokens),
            @"kv_ssd_recent_pages":@(kv_memory.ssd_recent_pages),
            @"kv_ssd_resident_recent":@(kv_memory.ssd_resident_recent),
            @"kv_ssd_ring_allocated_bytes":@(kv_memory.ssd_ring_bytes),
            @"kv_ssd_staging_allocated_bytes":@(kv_memory.ssd_staging_bytes),
            @"kv_ssd_cpu_staging_allocated_bytes":@(kv_memory.ssd_cpu_staging_bytes),
            @"kv_ssd_index_allocated_bytes":@(kv_memory.ssd_index_allocated_bytes),
            @"kv_ssd_archive_bytes":@(kv_memory.ssd_archive_bytes),
            @"kv_ssd_read_bytes":@(kv_memory.ssd_read_bytes),
            @"kv_ssd_write_bytes":@(kv_memory.ssd_write_bytes),
            @"device_current_allocated_bytes":@(device.currentAllocatedSize),
            @"full_logits_available":@(full_logits!=nil)} mutableCopy];
        report[@"disable_debug"]=@(NATIVE_DISABLE_DEBUG);
        if (spec[@"runtime_configuration"]) report[@"runtime_configuration"]=spec[@"runtime_configuration"];
        report[@"ssd_speculative_prefetch"]=@([spec[@"ssd_speculative_prefetch"] boolValue]);
        report[@"ssd_prefetch_validation"]=@([spec[@"ssd_prefetch_validation"] boolValue]);
        report[@"ssd_feature_prefetch"]=@([spec[@"ssd_feature_prefetch"] boolValue]);
        report[@"ssd_feature_active"]=@(feature_prefetch);
        report[@"ssd_feature_observe"]=@(feature_observe);
        report[@"ssd_feature_source"]=!feature_prefetch?@"disabled":
            (dspark_path?@"dspark-backbone-proxy":@"dflash2-head-input");
        NSDictionary *feature_stats=feature_profile(decoder);
        CHECK(feature_stats);
        report[@"ssd_feature_profile"]=feature_stats;
        report[@"ssd_feature_replay"]=@(feature_replay);
        report[@"benchmark_kind"]=ranked_attention?@"actual-query-ranked-split":
            split_contract_test?@"split-readiness-contract":
            feature_replay?@"frozen-query-replay":@"end-to-end";
        report[@"production_throughput_valid"]=(feature_replay || split_contract_test || ranked_attention)?@NO:@YES;
        report[@"ssd_actual_q_ranked"]=@(ranked_attention);
        report[@"ssd_adaptive_stream"]=@(streaming);
        report[@"ssd_omission_tolerance"]=@0;
        native_model_ssd_ranked_stats ranked={0};
        CHECK(native_model_checkpoint_ssd_ranked_stats(decoder,&ranked));
        report[@"ssd_ranked_profile"]=@{@"enabled":@(ranked.enabled),
            @"visits":@(ranked.visits), @"failures":@(ranked.failures),
            @"demand_read_bytes":@(ranked.demand_read_bytes),
            @"archive_read_bytes":@(ranked.archive_read_bytes),
            @"preload_joins_at_q":@(ranked.preload_joins_at_q),
            @"preload_inflight_at_q":@(ranked.preload_inflight_at_q),
            @"preload_wait_at_q_seconds":@(ranked.preload_wait_at_q_seconds),
            @"demand_hits":@(ranked.demand_hits), @"demand_misses":@(ranked.demand_misses),
            @"selection_hash":@(ranked.selection_hash), @"payload_hash":@(ranked.payload_hash),
            @"demand_seconds":@(ranked.demand_seconds),
            @"streaming_enabled":@(ranked.streaming_enabled),
            @"stream_chunks":@(ranked.stream_chunks), @"stream_pages":@(ranked.stream_pages),
            @"stream_allocated_bytes":@(ranked.stream_allocated_bytes)};
        report[@"ssd_split_contract_test"]=@(split_contract_test);
        report[@"split_contract_visits"]=@(split_contract_visits);
        report[@"split_contract_commands"]=@(split_contract_commands);
        if (feature_replay) {
            NSDictionary *replay_stats=feature_replay_profile(decoder);
            CHECK(replay_stats);
            report[@"ssd_feature_replay_profile"]=replay_stats;
        }
        native_model_ssd_prefetch_stats preload={0};
        CHECK(native_model_checkpoint_ssd_prefetch_stats(decoder,&preload));
        report[@"ssd_prefetch_profile"]=@{
            @"submitted":@(preload.submitted), @"completed":@(preload.completed),
            @"consumed":@(preload.consumed), @"discarded":@(preload.discarded),
            @"failures":@(preload.failures), @"ready_before_wait":@(preload.ready_before_wait),
            @"worker_seconds":@(preload.worker_seconds), @"wait_seconds":@(preload.wait_seconds)};
        if (counters) report[@"stage_profile"]=@{
            @"method":@"metal_compute_encoder_timestamp_counters",
            @"decode_only":@(decode_only),
            @"verification_regions":@(region_profile),
            @"prefill":phase_profile(prefill_stages,prefill_gpu),
            @"decode":phase_profile(decode_stages,decode_gpu)};
        NSString *draft_backend=draft ? (spec[@"dflash2_backend"] ?: @"cpu") : @"none";
        report[@"dflash2_cpu_reference"]=@([draft_backend isEqualToString:@"cpu"]);
        report[@"dflash2_backend"]=draft_backend;
        if (draft || dspark) {
            report[@"drafted_tokens"]=@(proposed);
            report[@"matched_draft_tokens"]=@(matched);
            report[@"verification_rounds"]=@(windows.count);
        }
        if (dspark) {
            report[@"dspark_backend"]=coreml?@"coreml-backbone-metal-head":@"metal-bf16";
            if (markov) report[@"dspark_backend"]=coreml?@"coreml-backbone-markov":@"metal-backbone-coreml-markov";
            report[@"dspark_prefill_push_gpu_seconds"]=@(dspark_prefill_push_gpu);
            report[@"dspark_decode_push_gpu_seconds"]=@(dspark_push_gpu);
            report[@"dspark_proposal_gpu_seconds"]=@(dspark_proposal_gpu);
            report[@"dspark_proposal_seconds"]=@(dspark_proposal_seconds);
            if (counters) report[@"dspark_proposal_profile"]=phase_profile(dspark_stages,dspark_proposal_gpu);
            if (coreml) {
                native_dspark_coreml_profile p={0};
                native_dspark_coreml_get_profile(coreml,&p);
                report[@"dspark_coreml_profile"]=@{@"calls":@(p.calls),@"failures":@(p.failures),
                    @"seeds":@(p.seeds),@"seed_bytes":@(p.seed_bytes),@"delta_bytes":@(p.delta_bytes),
                    @"setup_seconds":@(p.setup_seconds),@"input_seconds":@(p.input_seconds),
                    @"predict_seconds":@(p.predict_seconds),@"output_seconds":@(p.output_seconds),
                    @"wait_seconds":@(p.wait_seconds)};
            }
        }
        if (full_logits) {
            report[@"full_logits_shape"]=@[@(prompt.count+count-1),@(vocabulary)];
            report[@"full_logits_dtype"]=@"float32";
        }
        if (trace_path) {
            report[@"visit_trace_shape"]=@[@(prompt.count+count-1),
                @(native_model_checkpoint_geometry(decoder)->cache.slot_count),@3,@2304];
            report[@"visit_trace_roots"]=@[@"attention_residual",@"moe_input",@"output"];
            report[@"visit_trace_path"]=trace_path;
            report[@"visit_trace_dtype"]=@"float32";
            report[@"visit_trace_input_ids"]=[prompt arrayByAddingObjectsFromArray:
                [teacher subarrayWithRange:NSMakeRange(0,count-1)]];
        }
        if (reference.count==count) {
            NSUInteger matches=0;
            for (NSUInteger i=0;i<count;++i) if ([output[i] isEqual:reference[i]]) ++matches;
            report[@"exact_output_match"]=@(matches==count);
            report[@"matching_output_ids"]=@(matches);
        }
        NSData *json=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:nil];
        CHECK(json);
        fwrite(json.bytes,1,json.length,stdout);
        puts("");
        native_target_checkpoint_free(target);
        native_model_checkpoint_free(decoder);
        native_dflash2_close(draft);
        if (dspark) native_dspark_free(dspark);
        if (coreml) native_dspark_coreml_free(coreml);
        if (markov) native_dspark_markov_close(markov);
        return 0;
    }
}
