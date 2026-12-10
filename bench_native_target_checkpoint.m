#import "native_target_checkpoint.h"
#import "native_stage_counters.h"
#include "native_dflash2.h"
#include "native_dspark_metal.h"
#include "native_dspark_markov.h"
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

static int run(native_target_checkpoint *target, native_model_checkpoint *decoder,
    id<MTLCommandQueue> queue, NSArray<NSNumber *> *inputs, uint32_t keep,
    NSMutableArray *picks, NSMutableArray *all_picks, BOOL greedy, double *gpu_seconds,
    id<MTLCounterSampleBuffer> counters, NSMutableDictionary *stage_totals,
    id<MTLBuffer> full_logits, FILE *logit_file, id<MTLBuffer> visit_trace, FILE *trace_file,
    native_dflash2 *draft, native_dspark *dspark, id<MTLBuffer> taps,
    id<MTLBuffer> packed_taps, double *dspark_push_gpu, BOOL region_profile) {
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
        if (!native_target_checkpoint_encode_logits(target,decoder,cb,rows,NULL,full_logits)) return 0;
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
                id<MTLCommandBuffer> push=[queue commandBuffer];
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
    double *gpu_seconds, id<MTLCounterSampleBuffer> counters, NSMutableDictionary *totals) {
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
    NSMutableArray *stages=[NSMutableArray array];
    if (counters)
        objc_setAssociatedObject(cb,native_stage_key(),@{@"buffer":counters,@"stages":stages},OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    if (!coreml && (!native_target_checkpoint_draft_embedding(target,cb,1,embedding) ||
        !native_dspark_encode_backbone(draft,cb,embedding))) return 0;
    if (!markov) for (uint32_t s=1;s<rows;++s)
        if (!native_dspark_encode_step(draft,cb,s,tokens[s-1],hidden) ||
            !native_target_checkpoint_draft_pick(target,cb,hidden,tokens[s])) return 0;
    MTLTimestamp gpu_start=0, gpu_end=0;
    double host_start=counters?correlate(cb.device,&gpu_start):0;
    if (!(coreml && markov)) {
        [cb commit]; [cb waitUntilCompleted];
        if (cb.status!=MTLCommandBufferStatusCompleted) return 0;
    }
    if (counters && !(coreml && markov)) {
        double host_end=correlate(cb.device,&gpu_end);
        if (gpu_end<=gpu_start || !collect_stages(counters,stages,totals,
            (host_end-host_start)/(gpu_end-gpu_start))) return 0;
    }
    if (!(coreml && markov)) *gpu_seconds+=cb.GPUEndTime-cb.GPUStartTime;
    if (markov) {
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

static int propose(native_target_checkpoint *target, native_dflash2 *draft,
    id<MTLCommandQueue> queue, id<MTLBuffer> embedding, id<MTLBuffer> hidden,
    id<MTLBuffer> logits, NSMutableArray *inputs, NSUInteger rows) {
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
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) return 0;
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

#include "native_kernel_config.h"

int main(int argc,char **argv) {
    @autoreleasepool {
        NSDictionary *options=nil;
        if (argc>1 && !strncmp(argv[1],"--",2)) {
            options=native_cli_options(argc,argv,@[@"checkpoint",@"build-dir",@"spec",@"kernel-config"]);
        } else if (argc==4 || (argc==6 && !strcmp(argv[4],"--kernel-config"))) {
            NSMutableDictionary *legacy=[@{@"checkpoint":@(argv[1]),@"build-dir":@(argv[2]),
                @"spec":@(argv[3])} mutableCopy];
            if (argc==6) legacy[@"kernel-config"]=@(argv[5]);
            options=legacy;
        }
        NSString *checkpoint=options[@"checkpoint"], *directory=options[@"build-dir"];
        if (!checkpoint.length || !directory.length || ![options[@"spec"] length]) {
            fprintf(stderr,"usage: %s --checkpoint=PATH --build-dir=PATH --spec=PATH [--kernel-config=PATH]\n",argv[0]);
            return 2;
        }
        if (options[@"kernel-config"] && !native_kernel_configure(directory,options[@"kernel-config"])) return 2;
        NSData *data=[NSData dataWithContentsOfFile:options[@"spec"]];
        CHECK(data);
        NSDictionary *spec=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        CHECK([spec isKindOfClass:NSDictionary.class]);
        NSArray *prompt=spec[@"prompt_ids"], *reference=spec[@"output_ids"], *teacher=spec[@"decode_ids"];
        uint32_t count=[spec[@"tokens"] unsignedIntValue], capacity=[spec[@"context"] unsignedIntValue];
        uint32_t width=[spec[@"width"] unsignedIntValue], prefill=[spec[@"prefill_width"] unsignedIntValue];
        BOOL greedy=[spec[@"mode"] isEqual:@"greedy"];
        NSString *draft_path=spec[@"dflash2_checkpoint"];
        NSString *dspark_path=spec[@"dspark_checkpoint"];
        CHECK(!draft_path || (greedy && width==DFLASH2_BLOCK));
        CHECK(!dspark_path || (!draft_path && greedy && width==DFLASH2_BLOCK));
        CHECK(prompt.count && count && capacity>=prompt.count && count-1<=capacity-prompt.count);
        CHECK((width==1 || width==8) && prefill>=1 && prefill<=8);
        CHECK(greedy || teacher.count>=count-1);
        double start=now();
        initialized_model model={0};
        CHECK(initialized_model_load(&model,checkpoint.fileSystemRepresentation,1));
        uint32_t passes=[spec[@"loop_passes"] unsignedIntValue];
        if (passes) json_object_object_add(model.weights.config,"loop_passes",json_object_new_int64(passes));
        BOOL shared=[spec[@"shared_loop_kv"] boolValue];
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        CHECK(device);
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
        native_model_checkpoint *decoder=native_model_checkpoint_create(device,
            library(device,directory,@"native_decoder_metal.metallib"),
            library(device,directory,@"native_attention_prep_metal.metallib"),
            library(device,directory,@"native_kv_metal.metallib"),
            library(device,directory,@"native_conv_metal.metallib"),&model,max_rows,capacity,shared,1);
        CHECK(decoder);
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
        CHECK(queue);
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
                (uint32_t)rows,prefill_picks,nil,NO,&prefill_gpu,decode_only?nil:counters,prefill_stages,full_logits,logit_file,visit_trace,trace_file,draft,dspark,taps,packed_taps,&dspark_push_gpu,NO));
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
            if (greedy) {
                [inputs addObject:output.lastObject];
                // Optional reference proposals are only for a replay/verification benchmark.
                if (draft) {
                    CHECK(propose(target,draft,queue,draft_embedding,draft_hidden,draft_logits,inputs,rows));
                } else if (dspark) {
                    double proposal_start=now();
                    CHECK(propose_dspark(target,dspark,coreml,markov,queue,draft_embedding,draft_hidden,draft_tokens,inputs,rows,&dspark_proposal_gpu,counters,dspark_stages));
                    dspark_proposal_seconds+=now()-proposal_start;
                } else {
                    for (NSUInteger i=1;i<rows && pos+i<reference.count;++i)
                        [inputs addObject:reference[pos+i]];
                }
            } else {
                [inputs addObjectsFromArray:[teacher subarrayWithRange:NSMakeRange(pos,rows)]];
            }
            NSUInteger before=output.count;
            NSMutableArray *all_picks=[NSMutableArray array];
            CHECK(run(target,decoder,queue,inputs,(uint32_t)inputs.count,output,all_picks,greedy,&decode_gpu,counters,decode_stages,full_logits,logit_file,visit_trace,trace_file,draft,dspark,taps,packed_taps,&dspark_push_gpu,region_profile));
            if (draft || dspark) {
                proposed+=inputs.count-1;
                matched+=output.count-before-1;
            }
            [windows addObject:@{@"position":@(prompt.count+pos), @"input_ids":inputs,
                @"accepted":@(output.count-before), @"picks":all_picks}];
        }
        double decode_seconds=now()-start;
        if (logit_file) CHECK(fclose(logit_file)==0);
        if (trace_file) CHECK(fclose(trace_file)==0);
        CHECK(native_model_checkpoint_position(decoder)==prompt.count+count-1);
        native_model_kv_memory kv_memory;
        CHECK(native_model_checkpoint_kv_memory(decoder,&kv_memory));
        NSMutableDictionary *report=[@{@"mode":spec[@"mode"], @"width":@(width),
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
