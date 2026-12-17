#import <Foundation/Foundation.h>
#import "native_decoder_layer_metal.h"
#include <assert.h>
#include <stdio.h>

/* Offline mock of the Metal protocol objects and leaf encoders. No GPU. */
@interface FakeCommand : NSObject
@property(nonatomic) unsigned encoders, ended;
@property(nonatomic) MTLCommandBufferStatus commandStatus;
@property(nonatomic,strong) FakeCommand *deviceOwner;
@end
@implementation FakeCommand
- (MTLCommandBufferStatus)status { return _commandStatus; }
- (BOOL)retainedReferences { return YES; }
- (id)device { return _deviceOwner?:self; }
- (id)computeCommandEncoder { ++_encoders; return self; }
- (void)endEncoding { ++_ended; }
@end
@interface FakeBuffer : NSObject
@property(nonatomic,strong) FakeCommand *device;
@end
@implementation FakeBuffer
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (NSUInteger)length { return 8*24*128*sizeof(float); }
@end
static native_layer_metal_bindings b;
static unsigned expect_conv_simd;
static id<MTLBuffer> q,k,v,h;
static unsigned stage, fail;
static unsigned tokens=2, grouped_calls, window_calls, o_calls, o_pair_calls, reuse_calls;
static unsigned align, serial;
static unsigned split_cases;
static int tick(void) { return ++stage!=fail; }
int native_dense_projection_encode(id<MTLComputeCommandEncoder> e,
    id<MTLComputePipelineState> r,id<MTLComputePipelineState> p,
    native_dense_projection_config c,id<MTLBuffer> const a[NDP_BUFFER_COUNT]) {
    (void)e;(void)r;(void)p;
    unsigned slot=stage<5?stage:NLP_OUT;
    id<MTLBuffer> inputs[]={q,k,v,q,q,b.gated};
    assert(c.tokens==tokens && a[NDP_INPUT]==inputs[slot] && a[NDP_OUTPUT]==b.dense[slot][NDP_OUTPUT]);
    return tick();
}
int native_dense_projection_encode_window(id<MTLComputeCommandEncoder> e,
    id<MTLComputePipelineState> r,id<MTLComputePipelineState> p,
    native_dense_projection_config c,id<MTLBuffer> const a[NDP_BUFFER_COUNT]) {
    ++window_calls;
    return native_dense_projection_encode(e,r,p,c,a);
}
int native_dense_projection_encode_reuse4(id<MTLComputeCommandEncoder> e,
    id<MTLComputePipelineState> r,id<MTLComputePipelineState> p,
    native_dense_projection_config c,id<MTLBuffer> const a[NDP_BUFFER_COUNT]) {
    assert(c.tokens>=(align?1:2) && c.tokens<=8 && p);
    ++reuse_calls;
    return native_dense_projection_encode(e,r,p,c,a);
}
int native_dense_projection_encode_o(id<MTLComputeCommandEncoder> e,
    id<MTLComputePipelineState> r,id<MTLComputePipelineState> r3072,
    id<MTLComputePipelineState> p,native_dense_projection_config c,
    id<MTLBuffer> const a[NDP_BUFFER_COUNT]) {
    assert(r3072 && p && c.n==3072 && stage==10);
    ++o_calls;
    return native_dense_projection_encode(e,r,p,c,a);
}
int native_dense_projection_encode_o_pair(id<MTLComputeCommandEncoder> e,
    id<MTLComputePipelineState> r,id<MTLComputePipelineState> r3072,
    id<MTLComputePipelineState> p,native_dense_projection_config c,
    id<MTLBuffer> const a[NDP_BUFFER_COUNT]) {
    assert(r3072 && p && c.n==3072 && stage==10 && c.tokens>1 && serial && !align);
    ++o_pair_calls;
    return native_dense_projection_encode(e,r,p,c,a);
}
int native_dense_attention_encode(id<MTLComputeCommandEncoder> e,
    id<MTLComputePipelineState> r,id<MTLComputePipelineState> gr,
    id<MTLComputePipelineState> gp,id<MTLBuffer> paley,
    const native_dense_projection_config c[NDP_ATTENTION_COUNT],
    id<MTLBuffer> const a[NDP_ATTENTION_COUNT][NDP_BUFFER_COUNT]) {
    assert(gr && paley && (tokens==1 || serial));
    ++grouped_calls;
    for (unsigned i=0;i<NDP_ATTENTION_COUNT;++i)
        if (!native_dense_projection_encode(e,r,gp,c[i],a[i])) return 0;
    return 1;
}
static int check_conv(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,
    id<MTLComputePipelineState> d,id<MTLComputePipelineState> a,native_conv_config c,
    int commit,id<MTLBuffer> const buf[NC_BUFFER_COUNT]) {
    (void)e;(void)p;(void)d;(void)a;
    unsigned slot=stage==5?NLC_K:stage==6?NLC_V:stage==11?NLC_ATTENTION:NLC_MOE;
    id<MTLBuffer> input[]={b.dense[NLP_K][NDP_OUTPUT],b.dense[NLP_V][NDP_OUTPUT],b.dense[NLP_OUT][NDP_OUTPUT],b.moe_raw};
    id<MTLBuffer> dyn[]={k,v,nil,nil}, residual[]={nil,nil,h,b.conv[NLC_ATTENTION][NC_OUTPUT]};
    assert(commit && c.tokens==tokens && c.old==(b.tiers.recent?600:0) && buf[NC_INPUT]==input[slot] &&
           buf[NC_DYN_INPUT]==dyn[slot] && buf[NC_RESIDUAL]==residual[slot]);
    return tick();
}
int native_conv_encode(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,
    id<MTLComputePipelineState> d,id<MTLComputePipelineState> a,native_conv_config c,
    int commit,id<MTLBuffer> const buf[NC_BUFFER_COUNT]) {
    assert(!c.heads || !expect_conv_simd);
    return check_conv(e,p,d,a,c,commit,buf);
}
int native_conv_encode_with_simd(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,
    id<MTLComputePipelineState> d,id<MTLComputePipelineState> a,native_conv_config c,
    int commit,int simd,id<MTLBuffer> const buf[NC_BUFFER_COUNT]) {
    assert(simd==(int)expect_conv_simd && c.heads && expect_conv_simd && d);
    return check_conv(e,p,d,a,c,commit,buf);
}
int native_attention_prep_encode(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,
    native_attention_prep_config c,id<MTLBuffer> const a[NAP_BUFFER_COUNT]) {
    (void)e;(void)p;
    assert(stage==7 && c.position0==(b.tiers.recent?600:0) && a[NAP_Q]==b.dense[NLP_Q][NDP_OUTPUT] &&
           a[NAP_K]==b.conv[NLC_K][NC_OUTPUT] && a[NAP_V]==b.conv[NLC_V][NC_OUTPUT] &&
           a[NAP_REL]==b.dense[NLP_REL][NDP_OUTPUT] && a[NAP_INPUT]==q);
    return tick();
}
int native_kv_encode(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,
    id<MTLComputePipelineState> a,native_kv_config c,int commit,id<MTLBuffer> const x[9]) {
    (void)e;(void)p;(void)a;
    assert(stage==8 && c.tokens==tokens && c.align_rows==(align || (serial && tokens>1)) && commit &&
           x[0]==(b.prepared_q_capture?:b.attention[NAP_OUT_Q]) &&
           x[3]==b.attention[NAP_OUT_K] && x[4]==b.attention[NAP_OUT_V] &&
           x[5]==b.attention[NAP_OUT_SINK] && x[6]==b.attention[NAP_OUT_REL]);
    return tick();
}
int native_kv_encode_ordered(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> compact,id<MTLComputePipelineState> p,
    id<MTLComputePipelineState> r,id<MTLComputePipelineState> a,native_kv_config c,
    int commit,id<MTLBuffer> const x[9],id<MTLBuffer> scratch) {
    assert(compact && p && r && scratch==b.kv_partial);
    return native_kv_encode(e,p,a,c,commit,x);
}
int native_kv_encode_tiered_ordered(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,
    id<MTLComputePipelineState> a,id<MTLComputePipelineState> partial,id<MTLComputePipelineState> reduce,
    native_kv_config c,native_kv_tiers tiers,int commit,
    id<MTLBuffer> const x[9],id<MTLBuffer> const cold[2],id<MTLBuffer> scratch) {
    assert(tiers.cold_len==256 && c.old==600 && native_kv_ordered_splits(c)==4);
    assert(partial && reduce && scratch==b.kv_partial && cold[0]==b.cold[0] && cold[1]==b.cold[1]);
    return native_kv_encode(e,p,a,c,commit,x);
}
int native_attention_gate_encode(id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,
    uint32_t count,id<MTLBuffer> a,id<MTLBuffer> g,id<MTLBuffer> out) {
    (void)e;(void)p;
    assert(stage==9 && count==3072*tokens && a==b.kv[8] && g==b.dense[NLP_GATE][NDP_OUTPUT] && out==b.gated);
    return tick();
}
static int mlp(void *user,id<MTLCommandBuffer> cmd,uint32_t count,id<MTLBuffer> residual,id<MTLBuffer> out) {
    (void)user;(void)cmd;
    assert(stage==12 && count==tokens && residual==b.conv[NLC_ATTENTION][NC_OUTPUT] && out==b.moe_input);
    return tick();
}
int packed_moe_region_encode(const packed_moe_region_layer *l,packed_moe_region_workspace *w,
    void *cmd,void *input,void *output,size_t count,float gate,float up,int paired) {
    (void)l;(void)w;(void)cmd;(void)gate;(void)up;(void)paired;
    assert(stage==13 && count==tokens && input==(__bridge void *)b.moe_input && output==(__bridge void *)b.moe_raw);
    return tick();
}
int packed_moe_region_encode_conv_t1(const packed_moe_region_layer *l,packed_moe_region_workspace *w,
    void *cmd,void *input,size_t count,float gate,float up,int paired,native_conv_config c,
    void *history,void *weight,void *residual,void *output) {
    (void)l;(void)w;(void)cmd;(void)gate;(void)up;(void)paired;
    assert(stage==13 && count==1 && c.tokens==1 && c.channels==2304 && c.residual && !c.heads &&
        c.old==(b.tiers.recent?600:0));
    assert(input==(__bridge void *)b.moe_input && history==(__bridge void *)b.conv[NLC_MOE][NC_HISTORY] &&
        weight==(__bridge void *)b.conv[NLC_MOE][NC_WEIGHT] && residual==(__bridge void *)b.conv[NLC_ATTENTION][NC_OUTPUT] &&
        output==(__bridge void *)b.conv[NLC_MOE][NC_OUTPUT]);
    return tick();
}
int main(void) {
    @autoreleasepool {
        FakeCommand *cmd=[FakeCommand new];
        FakeCommand *destination=[FakeCommand new]; destination.deviceOwner=cmd;
        FakeBuffer *capture=[FakeBuffer new]; capture.device=cmd;
        NSMutableArray *owners=[NSMutableArray new];
#define BUFFER(target) do { FakeBuffer *x=[FakeBuffer new]; x.device=cmd; [owners addObject:x]; target=(id<MTLBuffer>)x; } while(0)
        BUFFER(q); BUFFER(k); BUFFER(v); BUFFER(h); BUFFER(b.gated); BUFFER(b.moe_input); BUFFER(b.moe_raw);
        for (unsigned i=0;i<NLP_COUNT;++i) BUFFER(b.dense[i][NDP_OUTPUT]);
        for (unsigned i=0;i<NLC_COUNT;++i) BUFFER(b.conv[i][NC_OUTPUT]);
        for (unsigned i=NAP_OUT_Q;i<NAP_BUFFER_COUNT;++i) BUFFER(b.attention[i]);
        BUFFER(b.conv[NLC_MOE][NC_HISTORY]); BUFFER(b.conv[NLC_MOE][NC_WEIGHT]);
        BUFFER(b.kv[8]); BUFFER(b.kv_partial); BUFFER(b.cold[0]); BUFFER(b.cold[1]);
#undef BUFFER
        b.prep=(native_attention_prep_config){.heads=24,.kv_heads=8,.dim=128,.rel_dim=8,.hidden=2304,.eps=1e-6};
        unsigned widths[]={3072,1024,1024,192,3072,2304};
        for (unsigned i=0;i<NLP_COUNT;++i) b.projection[i]=(native_dense_projection_config){.n=i==NLP_OUT?3072:2304,.m=widths[i]};
        b.moe=(const packed_moe_region_layer *)1; b.workspace=(packed_moe_region_workspace *)1;
        native_layer_metal_pipelines p={0};
        p.attention_rotate=p.attention_project=p.project_window=(id<MTLComputePipelineState>)cmd;
        p.paley72=q;
        for (unsigned mode=0;mode<=4;++mode) {
            unsigned optimized=mode==1 || mode>=3;
            unsigned tiered=mode==2;
            expect_conv_simd=mode>=3 ? mode-1 : optimized;
            p.dynamic_simd=optimized?(id<MTLComputePipelineState>)cmd:nil;
            p.dynamic_simd_mode=mode>=3 ? (int)expect_conv_simd : 0;
            p.rotate3072=p.project_o=optimized?(id<MTLComputePipelineState>)cmd:nil;
            p.kv_compact=p.kv_partial=p.kv_reduce=optimized?(id<MTLComputePipelineState>)cmd:nil;
            p.kv_tiered_attention=p.kv_tiered_append=p.kv_tiered_partial=tiered?(id<MTLComputePipelineState>)cmd:nil;
            if (tiered) p.kv_reduce=p.kv_tiered_partial;
            else memset(&b.tiers,0,sizeof(b.tiers));
            for (align=0;align<=1;++align)
            for (serial=0;serial<=!align;++serial)
            for (unsigned reuse=align;reuse<=1;++reuse)
            for (unsigned pair=0;pair<=optimized;++pair)
            for (unsigned fuse=0;fuse<=1;++fuse) for (tokens=1;tokens<=8;++tokens) {
                assert(setenv("NATIVE_METAL_ALIGN_ATTENTION",align?"1":"0",1)==0);
                assert(setenv("NATIVE_METAL_ALIGN_ATTENTION_SERIAL",serial?"1":"0",1)==0);
                p.project_reuse4=reuse?(id<MTLComputePipelineState>)cmd:nil;
                p.project_o_pair=pair?(id<MTLComputePipelineState>)cmd:nil;
                p.moe_reduce_conv_t1=fuse;
                unsigned last=fuse && tokens==1?14:15;
                for (unsigned split=0;split<=1;++split)
                for (fail=0;fail<=last;++fail) {
                    stage=0; cmd.encoders=cmd.ended=0;
                    cmd.commandStatus=MTLCommandBufferStatusNotEnqueued;
                    destination.encoders=destination.ended=0;
                    b.prepared_q_capture=split?(id<MTLBuffer>)capture:nil;
                    grouped_calls=window_calls=o_calls=o_pair_calls=reuse_calls=0;
                    native_kv_transaction kv={.committed={.heads=24,.kv_heads=8,.dim=128,.capacity=8,.rel_extent=8,.rel_dim=8}};
                    if (tiered) {
                        kv.committed.capacity=1024;
                        kv.committed.tokens=tokens;
                        assert(native_kv_tiers_init(kv.committed,256,&b.tiers));
                        kv.committed.old=kv.committed.position0=600;
                    }
                    native_conv_transaction conv[NLC_COUNT]={0};
                    for (unsigned i=0;i<NLC_COUNT;++i) conv[i].committed=(native_conv_config){.channels=i<=NLC_V?1024:2304,.kernel=3,.capacity=8,.residual=i>=NLC_ATTENTION};
                    for (unsigned i=0;i<=NLC_V;++i) {
                        conv[i].committed.heads=8;
                        conv[i].committed.hidden=2304;
                    }
                    if (tiered) for (unsigned i=0;i<NLC_COUNT;++i) {
                        conv[i].committed.capacity=1024;
                        conv[i].committed.old=600;
                    }
                    assert(native_kv_group_begin(&kv,1,tokens) && native_conv_group_begin(conv,NLC_COUNT,tokens));
                    int ok;
                    if (!split)
                        ok=native_decoder_layer_encode(&p,&b,(id<MTLCommandBuffer>)cmd,&kv,conv,tokens,1,q,k,v,h,mlp,NULL);
                    else {
                        ++split_cases;
                        native_layer_metal_split ticket={0};
                        ok=native_decoder_layer_prepare_split(&ticket,&p,&b,(id<MTLCommandBuffer>)cmd,
                            &kv,conv,tokens,1,q,k,v,h);
                        assert(kv.staged==0);
                        for (unsigned i=0;i<NLC_COUNT;++i) assert(conv[i].staged==0);
                        if (ok) {
                            assert(stage==8 && ticket.active && cmd.encoders==cmd.ended);
                            assert(!native_decoder_layer_prepare_split(&ticket,&p,&b,(id<MTLCommandBuffer>)cmd,
                                &kv,conv,tokens,1,q,k,v,h));
                            /* No read/attention is permitted while source Q is incomplete. */
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL));
                            assert(stage==8 && ticket.active);
                            cmd.commandStatus=MTLCommandBufferStatusError;
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL));
                            cmd.commandStatus=MTLCommandBufferStatusCompleted;
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)cmd,mlp,NULL));
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,NULL,NULL));
                            destination.deviceOwner=nil;
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL));
                            destination.deviceOwner=cmd;
                            kv.staged=1;
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL));
                            kv.staged=0;
                            conv[0].staged=1;
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL));
                            conv[0].staged=0;
                            destination.commandStatus=MTLCommandBufferStatusCommitted;
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL));
                            destination.commandStatus=MTLCommandBufferStatusNotEnqueued;
                            assert(stage==8 && ticket.active);
                            ok=native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL);
                            assert(!ticket.active && destination.encoders==destination.ended);
                            assert(!native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL));
                        }
                    }
                    assert(ok==!fail && stage==(fail?fail:last) && cmd.encoders==cmd.ended);
                    assert(grouped_calls==((tokens==1 || serial) && !align));
                    unsigned out_reuse=reuse && (tokens>1 || align) && !(serial && optimized);
                    unsigned in_reuse=reuse && (tokens>1 || align) && !serial;
                    assert(reuse_calls==(in_reuse?(!fail || fail>5?5:fail):0)+
                        (out_reuse && (!fail || fail>=11)));
                    assert(window_calls==(!align && !optimized && tokens==1 && (!fail || fail>=11)));
                    unsigned out_pair=pair && serial && tokens>1 && (!fail || fail>=11);
                    assert(o_pair_calls==out_pair);
                    assert(o_calls==(!align && optimized && (tokens==1 || serial) && (!fail || fail>=11) && !out_pair));
                    assert(kv.staged==(ok?tokens:0));
                    for (unsigned i=0;i<NLC_COUNT;++i) assert(conv[i].staged==(ok?tokens:0));
                }
            }
        }
        printf("PASS: %u split cases, widths 1-8, readiness rejection, single-use tickets, "
            "unchanged metadata until resume, all dispatch failure positions\n",split_cases);
        /* A completed streaming result bypasses only attention, not the
         * remaining layer or transactional publication. Nonwriter visits
         * exercise this without submitting a GPU append in the CPU mock. */
        align=serial=expect_conv_simd=0;
        assert(setenv("NATIVE_METAL_ALIGN_ATTENTION","0",1)==0);
        assert(setenv("NATIVE_METAL_ALIGN_ATTENTION_SERIAL","0",1)==0);
        memset(&b.tiers,0,sizeof(b.tiers));
        p.project_reuse4=p.project_o_pair=p.dynamic_simd=nil;
        p.moe_reduce_conv_t1=0;
        native_layer_ssd_history streamed={.ring_capacity=8,.streamed_attention_ready=1};
        b.ssd=&streamed; b.prepared_q_capture=(id<MTLBuffer>)capture;
        unsigned stream_cases=0;
        for (tokens=1;tokens<=8;++tokens)
        for (unsigned failure=0;failure<=6;++failure) {
            fail=failure?failure+9:0; stage=0;
            cmd.commandStatus=MTLCommandBufferStatusNotEnqueued;
            destination.commandStatus=MTLCommandBufferStatusNotEnqueued;
            native_kv_transaction kv={.committed={.heads=24,.kv_heads=8,.dim=128,.capacity=8,.rel_extent=8,.rel_dim=8}};
            native_conv_transaction conv[NLC_COUNT]={0};
            for (unsigned i=0;i<NLC_COUNT;++i) {
                conv[i].committed=(native_conv_config){.channels=i<=NLC_V?1024:2304,
                    .kernel=3,.capacity=8,.residual=i>=NLC_ATTENTION};
                if (i<=NLC_V) { conv[i].committed.heads=8; conv[i].committed.hidden=2304; }
            }
            assert(native_kv_group_begin(&kv,1,tokens) && native_conv_group_begin(conv,NLC_COUNT,tokens));
            /* Stale readiness cannot bypass attention on the encode-only API. */
            assert(!native_decoder_layer_encode(&p,&b,(id<MTLCommandBuffer>)cmd,
                &kv,conv,tokens,0,q,k,v,h,mlp,NULL));
            assert(stage==8 && kv.staged==0);
            stage=0;
            native_layer_metal_split ticket={0};
            assert(native_decoder_layer_prepare_split(&ticket,&p,&b,(id<MTLCommandBuffer>)cmd,
                &kv,conv,tokens,0,q,k,v,h));
            assert(stage==8);
            cmd.commandStatus=MTLCommandBufferStatusCompleted;
            stage=9; /* Completed external attention is the skipped leaf. */
            int ok=native_decoder_layer_resume_split(&ticket,(id<MTLCommandBuffer>)destination,mlp,NULL);
            assert(ok==!failure && kv.staged==0 && !ticket.active);
            for (unsigned i=0;i<NLC_COUNT;++i) assert(conv[i].staged==(ok?tokens:0));
            assert(native_kv_finish(&kv,0) && native_conv_group_finish(conv,NLC_COUNT,0));
            assert(!kv.active && !kv.committed.old);
            for (unsigned i=0;i<NLC_COUNT;++i) assert(!conv[i].active && !conv[i].committed.old);
            ++stream_cases;
        }
        printf("PASS: %u completed-stream continuation/cancellation cases, widths 1-8\n",stream_cases);
    }
    return 0;
}
