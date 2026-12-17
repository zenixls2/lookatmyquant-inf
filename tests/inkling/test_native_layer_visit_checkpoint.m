#import "native_decoder_layer_checkpoint.h"
#import "native_decoder_metal.h"
#include "block_attention_residual.h"
#include "native_attention_forward.h"
#include "conv_forward.h"
#include "packed_moe_forward.h"
#include <stdio.h>
#include <CommonCrypto/CommonDigest.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 2; } } while (0)
#define WIDTH 2304
#define CAPACITY 32
#define MAX_TOKENS 8
#define KV_WIDTH 1024

static id<MTLLibrary> library(id<MTLDevice> device, NSString *directory, NSString *name) {
    NSError *error=nil;
    NSString *source=[NSString stringWithContentsOfFile:[directory stringByAppendingPathComponent:name]
        encoding:NSUTF8StringEncoding error:&error];
    if (!source) return nil;
    MTLCompileOptions *options=[MTLCompileOptions new];
    if (@available(macOS 15.0,*)) options.mathMode=MTLMathModeSafe;
    else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled=NO;
#pragma clang diagnostic pop
    }
    id<MTLLibrary> result=[device newLibraryWithSource:source options:options error:&error];
    if (!result) NSLog(@"%@",error);
    return result;
}

static id<MTLBuffer> upload(id<MTLDevice> d, const float *data, size_t count) {
    return [d newBufferWithBytes:data length:count*sizeof(float)
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
}

static id<MTLBuffer> allocate(id<MTLDevice> d, size_t bytes, int shared) {
    return [d newBufferWithLength:bytes options:(shared?MTLResourceStorageModeShared:
        MTLResourceStorageModePrivate)|MTLResourceHazardTrackingModeTracked];
}

static int read_floats(FILE *file, float *data, size_t count) {
    if (fread(data,sizeof(float),count,file)!=count) return 0;
    for (size_t i=0;i<count;++i) if (!isfinite(data[i])) return 0;
    return 1;
}

/* Recompute MLP input on the candidate's own attention residual. The block
 * states are captured predecessors, including the incoming hidden at boundaries. */
@interface VisitMLP : NSObject
@property(nonatomic,strong) id<MTLBuffer> blocks, query, weight, scores, blended;
@property(nonatomic,strong) id<MTLComputePipelineState> depthScores, depthBlend, rms;
@property(nonatomic) uint32_t count;
@property(nonatomic) float eps;
@end
@implementation VisitMLP
@end

static int mlp_input(void *user, id<MTLCommandBuffer> command, uint32_t tokens,
                     id<MTLBuffer> residual, id<MTLBuffer> normalized) {
    VisitMLP *ctx=(__bridge VisitMLP *)user;
    native_decoder_config c={.rows=tokens,.width=WIDTH,.span_rows=tokens,
        .blocks=ctx.count,.queries=1,.weighted=1,.eps=ctx.eps};
    native_decoder_view depth[ND_BUFFER_COUNT]={{ctx.blocks,0},{residual,0},
        {ctx.query,0},{ctx.scores,0},{ctx.blended,0}};
    native_decoder_view rms[ND_BUFFER_COUNT]={{ctx.blended,0},{ctx.weight,0},{normalized,0}};
    id<MTLComputePipelineState> dp[3]={ctx.depthScores,ctx.depthBlend,nil};
    id<MTLComputePipelineState> rp[3]={ctx.rms,nil,nil};
    id<MTLComputeCommandEncoder> e=[command computeCommandEncoder];
    if (!e) return 0;
    int ok=native_decoder_encode(e,ND_DEPTH,c,dp,depth) && native_decoder_encode(e,ND_RMS,c,rp,rms);
    [e endEncoding];
    return ok;
}

static int compare(unsigned layer, unsigned position, const char *label,
                   const float *actual, const float *expected, size_t count) {
    double sum=0, maximum=0;
    size_t bad=0;
    for (size_t i=0;i<count;++i) {
        if (!isfinite(actual[i]) || !isfinite(expected[i])) return 0;
        double delta=fabs((double)actual[i]-expected[i]);
        sum+=delta*delta;
        maximum=fmax(maximum,delta);
        bad+=delta>0.01+0.01*fabs(expected[i]);
    }
    printf("layer=%u position=%u stage=%s max_abs=%.9g rms_abs=%.9g outside=%zu/%zu\n",
           layer,position,label,maximum,sqrt(sum/count),bad,count);
    return !bad;
}

/* The CPU attention oracle emits compact head-major FP32 tails. Preserve
 * chronological prefixes independently; GPU uses its native FP16 cache. */
static void append(float *prefix, const float *tail, unsigned old, unsigned tokens) {
    for (int h=7;h>=0;--h) {
        float *dst=prefix+h*(old+tokens)*128;
        memmove(dst,prefix+h*old*128,old*128*sizeof(float));
        memcpy(dst+old*128,tail+h*tokens*128,tokens*128*sizeof(float));
    }
}

static int visit_layer(const initialized_model *model, unsigned layer, id<MTLDevice> d,
    id<MTLCommandQueue> queue, const native_layer_checkpoint_pipelines *p, id<MTLLibrary> decoder,
    NSString *directory, int split) {
    decoder_linears linears={0};
    CHECK(decoder_linears_init(&linears,model->weights.layers[layer].packed,model->weights.luts));
    native_layer_checkpoint_plan cpu_plan={0};
    CHECK(native_layer_checkpoint_plan_init(&cpu_plan,model,layer,&linears,MAX_TOKENS,CAPACITY));
    const native_layer_checkpoint_plan *plan=&cpu_plan;
    native_layer_checkpoint_weights *w=NULL;
    native_layer_checkpoint_scratch *scratch=NULL;
    id<MTLBuffer> kv[2]={nil}, conv[NLC_COUNT]={nil};
    size_t bytes[NAP_BUFFER_COUNT];
    native_kv_config kc=plan->kv;
    CHECK(native_kv_sizes(&kc,1,bytes));
    if (d)
        for (unsigned i=0;i<2;++i) kv[i]=allocate(d,bytes[i+1],0);
    native_conv_transaction conv_tx[NLC_COUNT]={0};
    conv_history history[NLC_COUNT]={0};
    for (unsigned i=0;i<NLC_COUNT;++i) {
        native_conv_config c=plan->conv[i];
        CHECK(native_conv_sizes(&c,1,bytes));
        if (d) conv[i]=allocate(d,bytes[NC_HISTORY],0);
        conv_tx[i].committed=plan->conv[i];
        CHECK(conv_history_init(&history[i],1,c.channels,c.kernel,MAX_TOKENS)==KV_SLAB_OK);
    }
    native_kv_transaction kv_tx={.committed=plan->kv};
    native_layer_metal_bindings b={0};
    if (d) {
        w=native_layer_checkpoint_weights_create(p,model,layer,MAX_TOKENS,CAPACITY);
        CHECK(w);
        scratch=native_layer_checkpoint_scratch_create(p,native_layer_checkpoint_weights_plan(w));
        CHECK(scratch && native_layer_checkpoint_bind(&b,w,scratch,kv,conv,1));
    }
    id<MTLBuffer> query_capture=split?allocate(d,MAX_TOKENS*24*128*sizeof(float),1):nil;
    if (split) {
        CHECK(query_capture);
        b.prepared_q_capture=query_capture;
    }
    const attention_steering *a=&model->attention[layer];
    const initialized_conv_layer *c=&model->convolutions[layer];
    const native_attention_prep_config *prep=&plan->prep;
    native_attention_config cpu={WIDTH,prep->heads,prep->kv_heads,prep->dim,prep->rel_dim,
        kc.rel_extent,kc.window,prep->eps,prep->qk_clip,prep->rel_clip,prep->log_alpha,(int32_t)prep->log_floor};
    float *prefix_k=calloc(CAPACITY*KV_WIDTH,sizeof(float)), *prefix_v=calloc(CAPACITY*KV_WIDTH,sizeof(float));
    float *blocks=malloc(25*MAX_TOKENS*WIDTH*sizeof(float));
    CHECK(prefix_k && prefix_v && blocks);
    VisitMLP *ctx=nil;
    if (d) {
        ctx=[VisitMLP new];
        ctx.depthScores=[d newComputePipelineStateWithFunction:[decoder newFunctionWithName:@"native_decoder_depth_scores"] error:nil];
        ctx.depthBlend=[d newComputePipelineStateWithFunction:[decoder newFunctionWithName:@"native_decoder_depth_blend"] error:nil];
        ctx.rms=[d newComputePipelineStateWithFunction:[decoder newFunctionWithName:@"native_decoder_rms"] error:nil];
        ctx.query=upload(d,a->mlp_in_q.data,WIDTH);
        ctx.weight=upload(d,model->norms[layer].post_attn_ln.data,WIDTH);
        ctx.eps=prep->eps;
        CHECK(ctx.depthScores && ctx.depthBlend && ctx.rms && ctx.query && ctx.weight);
    }
    FILE *file=fopen([[directory stringByAppendingPathComponent:[NSString stringWithFormat:@"visit-%u.bin",layer]] fileSystemRepresentation],"rb");
    CHECK(file);
    uint32_t steps=0;
    CHECK(fread(&steps,sizeof(steps),1,file)==1 && steps && steps<=CAPACITY);
    unsigned position=0;
    int passed=1;
    for (unsigned step=0;step<steps;++step) @autoreleasepool {
        uint32_t header[3];
        CHECK(fread(header,sizeof(uint32_t),3,file)==3);
        unsigned tokens=header[0], count=header[1], boundary=header[2];
        CHECK(tokens && tokens<=MAX_TOKENS && position+tokens<=CAPACITY && count<=24 &&
              boundary==(unsigned)model->weights.layers[layer].is_block_boundary);
        size_t n=tokens*WIDTH, nk=tokens*KV_WIDTH, row_bytes=n*sizeof(float);
        float qkv[3][MAX_TOKENS*WIDTH], hidden[MAX_TOKENS*WIDTH];
        const float *inputs[3]={qkv[0],qkv[1],qkv[2]};
        for (unsigned i=0;i<3;++i) CHECK(read_floats(file,qkv[i],n));
        CHECK(read_floats(file,hidden,n) && read_floats(file,blocks,count*n));
        if (boundary) memcpy(blocks+count++*n,hidden,row_bytes);

        /* Independent CPU path from precisely the same captured visit inputs. */
        float new_k[MAX_TOKENS*KV_WIDTH], new_v[MAX_TOKENS*KV_WIDTH];
        enum { ATTENTION, RESIDUAL, MLP_INPUT, MOE, OUTPUT, STAGES };
        float expected[STAGES][MAX_TOKENS*WIDTH];
        CHECK(native_attention_forward_normalized(&cpu,&linears,a,c,inputs,tokens,position,
            prefix_k,prefix_v,position,&history[NLC_K],&history[NLC_V],1,new_k,new_v,expected[ATTENTION]));
        append(prefix_k,new_k,position,tokens); append(prefix_v,new_v,position,tokens);
        CHECK(short_conv_forward_add(&history[NLC_ATTENTION],&c->post_attn_conv,expected[ATTENTION],
            tokens,1,boundary?NULL:hidden,expected[RESIDUAL])==KV_SLAB_OK);
        CHECK(block_attention_residual(a->mlp_in_q.data,blocks,expected[RESIDUAL],1,count,tokens,
            WIDTH,model->norms[layer].post_attn_ln.data,prep->eps,expected[MLP_INPUT]));
        CHECK(packed_moe_forward(&model->experts[layer],&model->expert_fallbacks[layer],&model->routers[layer],
            expected[MLP_INPUT],tokens,plan->gate_cap,plan->up_cap,expected[MOE])==PACKED_MOE_SUCCESS);
        CHECK(short_conv_forward_add(&history[NLC_MOE],&c->post_mlp_conv,expected[MOE],tokens,1,
            expected[RESIDUAL],expected[OUTPUT])==KV_SLAB_OK);
        if (!d) {
            for (unsigned i=0;i<STAGES;++i)
                for (size_t j=0;j<n;++j) CHECK(isfinite(expected[i][j]));
            printf("CPU oracle layer=%u position=%u tokens=%u\n",layer,position,tokens);
            position+=tokens;
            continue;
        }

        id<MTLBuffer> q=upload(d,qkv[0],n), k=upload(d,qkv[1],n), v=upload(d,qkv[2],n);
        id<MTLBuffer> h=boundary?nil:upload(d,hidden,n);
        ctx.count=count;
        ctx.blocks=count?upload(d,blocks,count*n):nil;
        ctx.scores=allocate(d,tokens*(count+1)*2*sizeof(float),0);
        ctx.blended=allocate(d,row_bytes,0);
        CHECK(q && k && v && (boundary || h) && (!count || ctx.blocks) && ctx.scores && ctx.blended);
        CHECK(native_kv_group_begin(&kv_tx,1,tokens) && native_conv_group_begin(conv_tx,NLC_COUNT,tokens));
        id<MTLCommandBuffer> command=[queue commandBuffer];
        CHECK(command);
        int encoded;
        if (split) {
            native_layer_metal_split ticket={0};
            CHECK(native_decoder_layer_prepare_split(&ticket,native_layer_checkpoint_pipeline_view(p),
                &b,command,&kv_tx,conv_tx,tokens,1,q,k,v,h));
            CHECK(kv_tx.staged==0);
            for (unsigned i=0;i<NLC_COUNT;++i) CHECK(conv_tx[i].staged==0);
            id<MTLCommandBuffer> continuation=[queue commandBuffer];
            CHECK(continuation && !native_decoder_layer_resume_split(&ticket,continuation,
                mlp_input,(__bridge void *)ctx));
            [command commit]; [command waitUntilCompleted];
            CHECK(command.status==MTLCommandBufferStatusCompleted);
            const float *prepared=query_capture.contents;
            for (size_t i=0;i<tokens*24*128;++i) CHECK(isfinite(prepared[i]));
            encoded=native_decoder_layer_resume_split(&ticket,continuation,mlp_input,(__bridge void *)ctx);
            CHECK(!ticket.active);
            command=continuation;
        } else
            encoded=native_decoder_layer_encode(native_layer_checkpoint_pipeline_view(p),&b,command,
                &kv_tx,conv_tx,tokens,1,q,k,v,h,mlp_input,(__bridge void *)ctx);
        if (!encoded) {
            native_kv_group_finish(&kv_tx,1,0); native_conv_group_finish(conv_tx,NLC_COUNT,0);
            fprintf(stderr,"layer=%u position=%u encode failed\n",layer,position);
            return 2;
        }
        CHECK(command.status==MTLCommandBufferStatusNotEnqueued);
        id<MTLBuffer> sources[STAGES]={b.dense[NLP_OUT][NDP_OUTPUT],b.conv[NLC_ATTENTION][NC_OUTPUT],
            b.moe_input,b.moe_raw,b.conv[NLC_MOE][NC_OUTPUT]};
        id<MTLBuffer> readback=allocate(d,STAGES*row_bytes+2*nk*sizeof(uint16_t),1);
        CHECK(readback);
        id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
        CHECK(blit);
        for (unsigned i=0;i<STAGES;++i)
            [blit copyFromBuffer:sources[i] sourceOffset:0 toBuffer:readback destinationOffset:i*row_bytes size:row_bytes];
        for (unsigned i=0;i<2;++i)
            [blit copyFromBuffer:b.attention[NAP_OUT_K+i] sourceOffset:0 toBuffer:readback
                destinationOffset:STAGES*row_bytes+i*nk*sizeof(uint16_t) size:nk*sizeof(uint16_t)];
        [blit endEncoding];
        [command commit]; [command waitUntilCompleted];
        if (command.status!=MTLCommandBufferStatusCompleted) {
            NSLog(@"%@",command.error);
            native_kv_group_finish(&kv_tx,1,0); native_conv_group_finish(conv_tx,NLC_COUNT,0);
            return 2;
        }
        CHECK(native_kv_group_finish(&kv_tx,1,tokens) && native_conv_group_finish(conv_tx,NLC_COUNT,tokens));
        CHECK(kv_tx.committed.position0==position+tokens && kv_tx.committed.old==position+tokens);
        for (unsigned i=0;i<NLC_COUNT;++i) CHECK(conv_tx[i].committed.old==position+tokens);
        const char *names[STAGES]={"attention_raw","attention_residual","moe_input","moe_raw","output"};
        const float *actual=readback.contents;
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(readback.contents,(CC_LONG)readback.length,digest);
        printf("readback_sha256 layer=%u position=%u tokens=%u ",layer,position,tokens);
        for (unsigned i=0;i<sizeof(digest);++i) printf("%02x",digest[i]);
        printf("\n");
        for (unsigned i=0;i<STAGES;++i) passed &= compare(layer,position,names[i],actual+i*n,expected[i],n);
        /* Tail from Metal is token-major half, oracle is head-major float. */
        const _Float16 *half=(const _Float16 *)(actual+STAGES*n);
        float tail[MAX_TOKENS*KV_WIDTH];
        for (unsigned i=0;i<2;++i) {
            for (unsigned hidx=0;hidx<8;++hidx)
                for (unsigned t=0;t<tokens;++t)
                    for (unsigned j=0;j<128;++j)
                        tail[(hidx*tokens+t)*128+j]=(float)half[i*nk+(t*8+hidx)*128+j];
            passed &= compare(layer,position,i?"kv_v":"kv_k",tail,i?new_v:new_k,nk);
        }
        position+=tokens;
    }
    CHECK(fgetc(file)==EOF && !ferror(file));
    fclose(file);
    free(prefix_k); free(prefix_v); free(blocks);
    for (unsigned i=0;i<NLC_COUNT;++i) conv_history_free(&history[i]);
    decoder_linears_free(&linears);
    if (scratch) native_layer_checkpoint_scratch_free(scratch);
    if (w) native_layer_checkpoint_weights_free(w);
    return passed?0:1;
}

int main(int argc, char **argv) {
    if (argc!=4 && (argc!=5 || (strcmp(argv[4],"--cpu-only") && strcmp(argv[4],"--split")))) return 2;
    int split=argc==5 && !strcmp(argv[4],"--split");
    @autoreleasepool {
        initialized_model model={0};
        CHECK(initialized_model_load(&model,argv[1],1));
        id<MTLDevice> d=nil;
        id<MTLCommandQueue> queue=nil;
        NSString *root=@(argv[2]), *directory=@(argv[3]);
        native_layer_checkpoint_pipelines *p=NULL;
        id<MTLLibrary> decoder=nil;
        if (argc==4 || split) {
            d=MTLCreateSystemDefaultDevice();
            if (!d) return 77;
            queue=[d newCommandQueue];
            p=native_layer_checkpoint_pipelines_create(d,library(d,root,@"native_attention_prep_metal.metal"),
                library(d,root,@"native_kv_metal.metal"),library(d,root,@"native_conv_metal.metal"));
            decoder=library(d,root,@"native_decoder_metal.metal");
            CHECK(queue && p && decoder);
        }
        const unsigned layers[]={0,5,6,23};
        int failed=0;
        for (unsigned i=0;i<sizeof(layers)/sizeof(layers[0]);++i) @autoreleasepool {
            int result=visit_layer(&model,layers[i],d,queue,p,decoder,directory,split);
            if (result==2) return 2;
            failed |= result;
        }
        if (p) native_layer_checkpoint_pipelines_free(p);
        initialized_model_free(&model);
        return failed;
    }
}
