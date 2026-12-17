#import <Foundation/Foundation.h>
#import "native_model_metal.h"
#import "native_stage_counters.h"
#include <assert.h>

@interface TestCommand : NSObject
@property(nonatomic) MTLCommandBufferStatus status;
@property(nonatomic) BOOL encoderOpen;
@property(nonatomic) unsigned encoders;
@property(nonatomic) NSUInteger resourceBarriers, scopeBarriers;
@property(nonatomic,strong) id deviceOwner;
@property(nonatomic) BOOL failGPU, throwWait;
@property(nonatomic) unsigned commits, waits;
@end
@implementation TestCommand
- (BOOL)retainedReferences { return YES; }
- (id)device { return self.deviceOwner?:self; }
- (void)commit {
    assert(!self.encoderOpen && self.status==MTLCommandBufferStatusNotEnqueued);
    ++self.commits; self.status=MTLCommandBufferStatusCommitted;
}
- (void)waitUntilCompleted {
    assert(self.status==MTLCommandBufferStatusCommitted);
    ++self.waits;
    if (self.throwWait) { self.throwWait=NO; @throw [NSException exceptionWithName:@"wait" reason:nil userInfo:nil]; }
    self.status=self.failGPU?MTLCommandBufferStatusError:MTLCommandBufferStatusCompleted;
}
- (id)computeCommandEncoder {
    assert(!self.encoderOpen);
    self.encoderOpen=YES;
    ++self.encoders;
    return self;
}
- (id)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)descriptor {
    assert(descriptor.sampleBufferAttachments[0].sampleBuffer!=nil);
    return [self computeCommandEncoder];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    assert(self.encoderOpen && scope==MTLBarrierScopeBuffers);
    ++self.scopeBarriers;
}
- (void)memoryBarrierWithResources:(const id<MTLResource>[])resources count:(NSUInteger)count {
    assert(self.encoderOpen && count==2 && resources[0]!=resources[1]);
    ++self.resourceBarriers;
}
- (void)endEncoding {
    assert(self.encoderOpen);
    self.encoderOpen=NO;
}
@end
@interface TestQueue : NSObject
@property(nonatomic,strong) id device;
@property(nonatomic,strong) NSMutableArray<TestCommand *> *commands;
@property(nonatomic) unsigned failAt, gpuErrorAt, throwWaitAt;
@end
@implementation TestQueue
- (id)commandBuffer {
    if (self.failAt && self.commands.count+1==self.failAt) return nil;
    TestCommand *c=[TestCommand new]; c.deviceOwner=self.device;
    c.failGPU=self.gpuErrorAt && self.commands.count+1==self.gpuErrorAt;
    c.throwWait=self.throwWaitAt && self.commands.count+1==self.throwWaitAt;
    [self.commands addObject:c]; return c;
}
@end
@interface TestPipeline : NSObject
@property(nonatomic,strong) NSString *label;
@end
@implementation TestPipeline
@end
@interface TestCounters : NSObject
@end
@implementation TestCounters
- (NSUInteger)sampleCount { return 4096; }
@end
@interface TestBuffer : NSObject
@property(nonatomic,strong) TestCommand *device;
@property(nonatomic) unsigned *values;
@property(nonatomic) NSUInteger markerWidth;
@end
@implementation TestBuffer
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (NSUInteger)length { return 64*(self.markerWidth?self.markerWidth:2304)*sizeof(float); }
- (void)dealloc { free(_values); }
@end
static unsigned *data(native_decoder_view v) {
    TestBuffer *b=(TestBuffer *)v.buffer;
    return b.values+v.offset/((b.markerWidth?b.markerWidth:2304)*4);
}
static unsigned calls, failure, visits, messages, half_messages, half_mode, copies;
static int tick(void) { return ++calls!=failure; }
int native_decoder_encode(id<MTLComputeCommandEncoder> enc,native_decoder_op op,
    native_decoder_config c,id<MTLComputePipelineState> const p[],const native_decoder_view v[ND_BUFFER_COUNT]) {
    assert(((TestCommand *)enc).encoderOpen); (void)p;
    if (!tick()) return 0;
    for (unsigned t=0;t<c.rows;++t) {
        unsigned x=data(v[op==ND_DEPTH?1:0])[t];
        switch (op) {
        case ND_COPY: ++copies; data(v[1])[t]=x; break;
        case ND_RMS: data(v[2])[t]=x; break;
        case ND_DEPTH:
            for (unsigned q=0;q<c.queries;++q) data(v[4])[q*c.span_rows+t]=x;
            if (c.queries==4) {
                assert(c.blocks==1 && data(v[0])[t]+1==x);
                ++messages;
            }
            break;
        case ND_MESSAGE:
            assert(data(v[1])[t]>0 && c.weighted==half_mode);
            if (c.weighted) {
                assert(c.rank==64 && v[4].buffer && v[7].buffer);
                ++half_messages;
            }
            data(v[7])[t]=x; break;
        default: assert(0);
        }
    }
    return 1;
}
int native_decoder_layer_encode(const native_layer_metal_pipelines *p,const native_layer_metal_bindings *b,
    id<MTLCommandBuffer> command,native_kv_transaction *kv,native_conv_transaction conv[NLC_COUNT],
    uint32_t tokens,int commit,id<MTLBuffer> q,id<MTLBuffer> k,id<MTLBuffer> v,id<MTLBuffer> h,
    native_layer_mlp_input_fn mlp,void *user) {
    (void)p;(void)k;(void)v;
    assert(((TestCommand *)command).encoderOpen==!!native_shared_encoder(command));
    if (!tick()) return 0;
    ++visits;
    native_kv_config kc; native_conv_config cc[NLC_COUNT];
    assert(native_layer_stage(kv,conv,tokens,commit,&kc,cc));
    unsigned *src=((TestBuffer *)q).values;
    unsigned *res=((TestBuffer *)b->conv[NLC_ATTENTION][NC_OUTPUT]).values;
    unsigned *out=((TestBuffer *)b->conv[NLC_MOE][NC_OUTPUT]).values;
    for (unsigned t=0;t<tokens;++t) {
        if (h) assert(((TestBuffer *)h).values[t]==src[t]);
        res[t]=src[t];
        if (b->prepared_q_capture)
            ((TestBuffer *)b->prepared_q_capture).values[t]=3*src[t]+7;
    }
    if (!mlp(user,command,tokens,b->conv[NLC_ATTENTION][NC_OUTPUT],b->moe_input)) return 0;
    assert(((TestCommand *)command).encoderOpen==!!native_shared_encoder(command));
    for (unsigned t=0;t<tokens;++t) out[t]=res[t]+1;
    return 1;
}
int native_decoder_layer_prepare_split(native_layer_metal_split *t,
    const native_layer_metal_pipelines *p,const native_layer_metal_bindings *b,
    id<MTLCommandBuffer> source,native_kv_transaction *kv,native_conv_transaction conv[NLC_COUNT],
    uint32_t tokens,int commit,id<MTLBuffer> q,id<MTLBuffer> k,id<MTLBuffer> v,id<MTLBuffer> h) {
    assert(!((TestCommand *)source).encoderOpen);
    if (!tick()) return 0;
    *t=(native_layer_metal_split){.pipelines=p,.bindings=b,.source=source,
        .kv=kv,.conv=conv,.tokens=tokens,.kv_commit=commit,.q=q,.k=k,.v=v,.hidden=h,.active=1};
    for (unsigned r=0;r<tokens;++r)
        ((TestBuffer *)b->prepared_q_capture).values[r]=3*((TestBuffer *)q).values[r]+7;
    return 1;
}
int native_decoder_layer_resume_split(native_layer_metal_split *t,
    id<MTLCommandBuffer> destination,native_layer_mlp_input_fn mlp,void *user) {
    assert(t->active && t->source.status==MTLCommandBufferStatusCompleted &&
        destination!=t->source && destination.device==t->source.device &&
        destination.status==MTLCommandBufferStatusNotEnqueued);
    t->active=0;
    return native_decoder_layer_encode(t->pipelines,t->bindings,destination,t->kv,t->conv,
        t->tokens,t->kv_commit,t->q,t->k,t->v,t->hidden,mlp,user);
}
typedef struct { unsigned calls, failAt; } ready_context;
static int ready(void *user,const native_model_event *event,size_t first,uint32_t rows,
    const native_layer_metal_bindings *visit) {
    ready_context *c=user;
    assert(event->kind==NATIVE_MODEL_LAYER && rows && first+rows<=8 &&
        ((TestBuffer *)visit->prepared_q_capture).values[0]);
    ++c->calls;
    return c->calls!=c->failAt && tick();
}
int main(void) { @autoreleasepool {
    TestCommand *cmd=[TestCommand new]; NSMutableArray *owners=[NSMutableArray new];
#define BUFFER(x) do { TestBuffer *buf=[TestBuffer new]; buf.device=cmd; buf.values=calloc(64,sizeof(unsigned)); [owners addObject:buf]; x=(id<MTLBuffer>)buf; } while(0)
    inference_cache cache={0}; assert(inference_cache_init(&cache,4,1,3,2,1)==KV_SLAB_OK);
    native_model_layer_schedule flags[4]={{1,1},{0,1},{0,1},{1,0}};
    native_model_metal_workspace w={0};
    BUFFER(w.hidden); BUFFER(w.saved); BUFFER(w.previous); BUFFER(w.output); BUFFER(w.blocks); BUFFER(w.previous_blocks);
    BUFFER(w.depth_raw); BUFFER(w.messages); BUFFER(w.scores); BUFFER(w.gated); BUFFER(w.cat); BUFFER(w.down); BUFFER(w.residual);
    for (unsigned i=0;i<3;++i) BUFFER(w.qkv[i]);
    native_model_metal_layer layers[4]={0}; native_layer_metal_bindings layer[6]={0};
    for (unsigned i=0;i<4;++i) {
        BUFFER(layers[i].attention_query); BUFFER(layers[i].mlp_query);
        for (unsigned j=0;j<4;++j) { BUFFER(layers[i].norms[j]); BUFFER(layers[i].gates[j].down);
            BUFFER(layers[i].gates[j].forget); BUFFER(layers[i].gates[j].message); layers[i].gates[j].rank=1; }
    }
    for (unsigned i=0;i<6;++i) {
        BUFFER(layer[i].moe_input); BUFFER(layer[i].conv[NLC_ATTENTION][NC_OUTPUT]);
        /* The real checkpoint reuses the same compact output scratch. */
        if (!i) BUFFER(layer[i].conv[NLC_MOE][NC_OUTPUT]);
        else layer[i].conv[NLC_MOE][NC_OUTPUT]=layer[0].conv[NLC_MOE][NC_OUTPUT];
    }
    id<MTLBuffer> query[2]; BUFFER(query[0]); BUFFER(query[1]);
    native_model_metal_bindings b={.width=2304,.eps=1e-6,.layers=layers,.visits=layer,.message_queries=query,.message_query_count=2};
    BUFFER(b.final_query); BUFFER(b.final_norm); id<MTLBuffer> initial; BUFFER(initial);
    ((TestBuffer *)initial).values[0]=10; ((TestBuffer *)initial).values[1]=20;
    native_model_metal_pipelines p={0}; native_model_metal_pending pending={0};
    // Resource lists deduplicate aliased views and skip inactive buffers.
    id<MTLBuffer> dependencies[]={w.hidden,nil,w.hidden,w.saved};
    assert(setenv("NATIVE_METAL_RESOURCE_BARRIERS","1",1)==0);
    id<MTLComputeCommandEncoder> encoder=native_stage_encoder((id<MTLCommandBuffer>)cmd,@"test");
    native_buffer_barrier(encoder,dependencies,4);
    native_stage_end_ordered((id<MTLCommandBuffer>)cmd,encoder);
    assert(cmd.resourceBarriers==1 && !cmd.scopeBarriers);
    assert(setenv("NATIVE_METAL_RESOURCE_BARRIERS","0",1)==0);
    encoder=native_stage_encoder((id<MTLCommandBuffer>)cmd,@"test");
    native_buffer_barrier(encoder,dependencies,4);
    native_stage_end_ordered((id<MTLCommandBuffer>)cmd,encoder);
    assert(cmd.resourceBarriers==1 && cmd.scopeBarriers==1);
    unsigned baseline_encoders=0, baseline_copies=0;
    for (half_mode=0;half_mode<2;++half_mode) {
        NSString *half_label=@"native_decoder_message_half_cat";
        TestPipeline *pipeline=[TestPipeline new]; pipeline.label=half_label;
        p.arithmetic[ND_MESSAGE][0]=half_mode?(id<MTLComputePipelineState>)pipeline:nil;
        for (unsigned i=0;i<4;++i) for (unsigned j=0;j<4;++j)
            layers[i].gates[j].rank=half_mode?64:1;
        objc_setAssociatedObject(cmd,native_stage_key(),nil,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        for (unsigned mode=0;mode<10;++mode) {
            unsigned encoder_mode=mode%5;
            if (NATIVE_DISABLE_DEBUG && (encoder_mode==2 || encoder_mode==4)) continue;
            assert(setenv("NATIVE_METAL_CARRY_HIDDEN",mode>=5?"1":"0",1)==0);
            assert(setenv("NATIVE_METAL_CONSOLIDATE_DECODER",encoder_mode?"1":"0",1)==0);
            assert(setenv("NATIVE_METAL_CONSOLIDATE_SUBSYSTEMS",encoder_mode>=3?"1":"0",1)==0);
            assert(setenv("NATIVE_METAL_RESOURCE_BARRIERS",encoder_mode>=3?"1":"0",1)==0);
            objc_setAssociatedObject(cmd,native_stage_key(),nil,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            NSMutableArray *stages=[NSMutableArray array];
            if (encoder_mode==2 || encoder_mode==4)
                objc_setAssociatedObject(cmd,native_stage_key(),@{@"buffer":[TestCounters new],@"stages":stages},
                    OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            unsigned max_calls=0;
            for (failure=0;failure<=max_calls+1;++failure) {
                native_kv_transaction kv[6]={0}; native_conv_transaction conv[6][NLC_COUNT]={0};
                for (unsigned i=0;i<6;++i) {
                    kv[i].committed=(native_kv_config){.heads=8,.kv_heads=2,.dim=64,.capacity=8};
                    for (unsigned j=0;j<NLC_COUNT;++j) conv[i][j].committed=(native_conv_config){.channels=128,.kernel=3,.capacity=8};
                }
                calls=visits=messages=half_messages=copies=cmd.encoders=0; cmd.status=MTLCommandBufferStatusNotEnqueued;
                [stages removeAllObjects];
                int ok=native_model_metal_encode(&cache,2,flags,2,&p,&b,&w,(id<MTLCommandBuffer>)cmd,initial,kv,conv,&pending);
                assert(!cmd.encoderOpen && !native_shared_encoder((id<MTLCommandBuffer>)cmd));
                if (!failure) { max_calls=calls; assert(ok && visits==10 && messages==4 && half_messages==half_mode*16);
                    if (!encoder_mode) baseline_encoders=cmd.encoders;
                    else if (encoder_mode==1) {
                        assert(cmd.encoders<baseline_encoders);
                        if (mode<5) assert(cmd.encoders==2*visits+1);
                        else assert(cmd.encoders<=2*visits+1);
                    }
                    else if (encoder_mode==3) assert(cmd.encoders==1);
                    else assert(cmd.encoders==baseline_encoders && stages.count==baseline_encoders);
                    if (!mode) baseline_copies=copies;
                    else if (mode>=5) assert(copies<baseline_copies);
                    else assert(copies==baseline_copies);
                    assert(((TestBuffer *)w.output).values[0]==14 && ((TestBuffer *)w.output).values[1]==24);
                    assert(((TestBuffer *)w.hidden).values[0]==14 && ((TestBuffer *)w.hidden).values[1]==24);
                    assert(!native_model_metal_finish(&pending,1)); cmd.status=MTLCommandBufferStatusCommitted;
                    assert(!native_model_metal_finish(&pending,0)); cmd.status=MTLCommandBufferStatusCompleted;
                    assert(native_model_metal_finish(&pending,1));
                } else if (failure<=max_calls) assert(!ok && calls==failure);
                else { assert(ok); cmd.status=MTLCommandBufferStatusError; assert(!native_model_metal_finish(&pending,1)); }
                assert(!pending.command);
                for (unsigned i=0;i<6;++i) {
                    assert(!kv[i].active && kv[i].committed.position0==(!failure && i!=1 && i!=2));
                    for (unsigned j=0;j<NLC_COUNT;++j) assert(!conv[i][j].active && conv[i][j].committed.old==!failure);
                }
            }
        }
    }
    BUFFER(w.visit_trace);
    assert(setenv("NATIVE_METAL_CONSOLIDATE_SUBSYSTEMS","0",1)==0);
    assert(setenv("NATIVE_METAL_CARRY_HIDDEN","1",1)==0);
    objc_setAssociatedObject(cmd,native_stage_key(),nil,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    half_mode=1; failure=0; visits=0;
    TestPipeline *trace_pipeline=[TestPipeline new];
    trace_pipeline.label=@"native_decoder_message_half_cat";
    p.arithmetic[ND_MESSAGE][0]=(id<MTLComputePipelineState>)trace_pipeline;
    for (unsigned rowwise=0;rowwise<2;++rowwise) {
        assert(setenv("NATIVE_METAL_ROWWISE_VERIFY",rowwise?"1":"0",1)==0);
        visits=0;
        native_kv_transaction kv[6]={0}; native_conv_transaction conv[6][NLC_COUNT]={0};
        for (unsigned i=0;i<6;++i) {
            kv[i].committed=(native_kv_config){.heads=8,.kv_heads=2,.dim=64,.capacity=8};
            for (unsigned j=0;j<NLC_COUNT;++j) conv[i][j].committed=(native_conv_config){.channels=128,.kernel=3,.capacity=8};
        }
        cmd.status=MTLCommandBufferStatusNotEnqueued;
        assert(native_model_metal_encode(&cache,2,flags,2,&p,&b,&w,(id<MTLCommandBuffer>)cmd,initial,kv,conv,&pending));
        assert(visits==(rowwise?12:10));
        unsigned *trace=((TestBuffer *)w.visit_trace).values;
        for (unsigned i=0;i<6;++i) {
            assert(trace[i*6+0]+1==trace[i*6+4]);
            assert(trace[i*6+2]==trace[i*6+0]);
            assert(trace[i*6+1]+1==trace[i*6+5]);
            assert(trace[i*6+3]==trace[i*6+1]);
        }
        cmd.status=MTLCommandBufferStatusCompleted;
        assert(native_model_metal_finish(&pending,1));
        for (unsigned i=0;i<6;++i)
            for (unsigned j=0;j<NLC_COUNT;++j) assert(conv[i][j].committed.old==1);
    }
    /* CPU command mocks exercise the actual model span scheduler and copy
     * offsets for all eight rows. Recurrent single-row captures must match
     * fully rowwise verification, not repeatedly overwrite archive row zero. */
    w.visit_trace=nil;
    unsigned captured[6][8]={0};
    for (unsigned i=0;i<6;++i) {
        BUFFER(layer[i].prepared_q_capture); BUFFER(layer[i].prepared_q_archive);
        ((TestBuffer *)layer[i].prepared_q_capture).markerWidth=3072;
        ((TestBuffer *)layer[i].prepared_q_archive).markerWidth=3072;
        layer[i].prep.heads=24; layer[i].prep.dim=128;
    }
    for (unsigned r=0;r<8;++r) ((TestBuffer *)initial).values[r]=10*(r+1);
    for (unsigned rowwise=0;rowwise<2;++rowwise) {
        assert(setenv("NATIVE_METAL_ROWWISE_VERIFY",rowwise?"1":"0",1)==0);
        native_kv_transaction kv[6]={0}; native_conv_transaction conv[6][NLC_COUNT]={0};
        for (unsigned i=0;i<6;++i) {
            memset(((TestBuffer *)layer[i].prepared_q_archive).values,0,64*sizeof(unsigned));
            kv[i].committed=(native_kv_config){.heads=8,.kv_heads=2,.dim=64,.capacity=8};
            for (unsigned j=0;j<NLC_COUNT;++j)
                conv[i][j].committed=(native_conv_config){.channels=128,.kernel=3,.capacity=8};
        }
        cmd.status=MTLCommandBufferStatusNotEnqueued;
        assert(native_model_metal_encode(&cache,2,flags,8,&p,&b,&w,
            (id<MTLCommandBuffer>)cmd,initial,kv,conv,&pending));
        for (unsigned i=0;i<6;++i) for (unsigned r=0;r<8;++r) {
            unsigned value=((TestBuffer *)layer[i].prepared_q_archive).values[r];
            assert(value && (!r || value!=((TestBuffer *)layer[i].prepared_q_archive).values[r-1]));
            if (!rowwise) captured[i][r]=value;
            else assert(value==captured[i][r]);
        }
        cmd.status=MTLCommandBufferStatusCompleted;
        assert(native_model_metal_finish(&pending,0));
    }
    native_layer_ssd_history histories[6]={0};
    for (unsigned i=0;i<6;++i) layer[i].ssd=&histories[i];
    unsigned split_cases=0;
    for (unsigned rowwise=0;rowwise<2;++rowwise)
    for (unsigned carry=0;carry<2;++carry)
    for (unsigned rows=1;rows<=8;++rows) {
        assert(setenv("NATIVE_METAL_ROWWISE_VERIFY",rowwise?"1":"0",1)==0);
        assert(setenv("NATIVE_METAL_CARRY_HIDDEN",carry?"1":"0",1)==0);
        unsigned max_calls=0;
        // Every arithmetic/layer/ready failure, plus queue, GPU and wait errors.
        for (unsigned scenario=0;scenario<11;++scenario)
        for (failure=0;failure<=(scenario?0:max_calls);++failure) {
            native_kv_transaction kv[6]={0}; native_conv_transaction conv[6][NLC_COUNT]={0};
            for (unsigned i=0;i<6;++i) {
                kv[i].committed=(native_kv_config){.heads=8,.kv_heads=2,.dim=64,.capacity=8};
                for (unsigned j=0;j<NLC_COUNT;++j)
                    conv[i][j].committed=(native_conv_config){.channels=128,.kernel=3,.capacity=8};
            }
            TestQueue *queue=[TestQueue new]; queue.device=cmd;
            queue.commands=[NSMutableArray new];
            queue.failAt=scenario==1?1:scenario==2?3:0;
            queue.gpuErrorAt=scenario==3?1:0;
            queue.throwWaitAt=scenario==4?1:0;
            cmd.status=MTLCommandBufferStatusNotEnqueued;
            cmd.failGPU=scenario==5; cmd.throwWait=scenario==6;
            ready_context rc={.failAt=scenario==7?2:0};
            calls=visits=0;
            id<MTLCommandBuffer> final=nil;
            for (unsigned i=0;i<6;++i) layer[i].ssd=scenario==10?NULL:&histories[i];
            int ok=native_model_metal_encode_split(&cache,2,flags,rows,&p,&b,&w,
                (id<MTLCommandBuffer>)cmd,(id<MTLCommandQueue>)queue,initial,kv,conv,
                &pending,ready,&rc,&final);
            ++split_cases;
            if ((!scenario && !failure) || scenario>=8) {
                if (!scenario) max_calls=calls;
                assert(ok && final && final==pending.command &&
                    final.status==MTLCommandBufferStatusNotEnqueued);
                if (scenario==10) assert(final==cmd && !rc.calls && !queue.commands.count);
                else assert(final!=cmd && rc.calls==visits);
                // Full recurrent/rowwise traversal must produce the same roots.
                for (unsigned r=0;r<rows;++r)
                    assert(((TestBuffer *)w.output).values[r]==10*(r+1)+4);
                assert(!native_model_metal_finish(&pending,1));
                if (scenario==8) assert(native_model_metal_finish(&pending,0));
                else {
                    ((TestCommand *)final).failGPU=scenario==9;
                    [(TestCommand *)final commit]; [(TestCommand *)final waitUntilCompleted];
                    assert(native_model_metal_finish(&pending,1)==(scenario!=9));
                }
            } else {
                assert(!ok && !final && !pending.command);
                assert(cmd.status!=MTLCommandBufferStatusCommitted);
                for (TestCommand *c in queue.commands)
                    assert(!c.encoderOpen && c.status!=MTLCommandBufferStatusCommitted);
            }
            for (unsigned i=0;i<6;++i) {
                unsigned accepted=(!scenario && !failure) || scenario==10;
                assert(!kv[i].active && kv[i].committed.position0==(accepted && i!=1 && i!=2));
                for (unsigned j=0;j<NLC_COUNT;++j)
                    assert(!conv[i][j].active && conv[i][j].committed.old==accepted);
            }
        }
    }
    printf("PASS: %u full-model split cases, recurrent/rowwise widths 1-8, final-command propagation, drained rollback\n",split_cases);
    inference_cache_free(&cache);
#undef BUFFER
} return 0; }
