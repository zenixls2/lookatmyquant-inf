#import "native_target_checkpoint.h"
#include "native_owned_http_backend.h"
#include <stdlib.h>

@interface OwnedHTTPModel : NSObject {
@public
    native_target_checkpoint *target;
    native_model_checkpoint *decoder;
    id<MTLCommandQueue> queue;
    size_t capacity, chunk;
    BOOL active, invalid;
}
@end
@implementation OwnedHTTPModel
- (void)dealloc {
    native_target_checkpoint_free(target);
    native_model_checkpoint_free(decoder);
}
@end

struct native_api_session {
    native_api_model *model;
    size_t selected;
    native_generation_cancel_fn cancel;
    void *cancel_context;
    int cancelled;
};

static id<MTLLibrary> library(id<MTLDevice> device, NSString *directory, NSString *name) {
    NSError *error=nil;
    id<MTLLibrary> result=[device newLibraryWithURL:
        [NSURL fileURLWithPath:[directory stringByAppendingPathComponent:name]] error:&error];
    if (!result) NSLog(@"%@",error);
    return result;
}

native_api_model *native_owned_http_model_open(const char *directory,
    const char *override_path, const char *shader_directory, size_t capacity, size_t chunk) {
    if (!directory || !shader_directory || !capacity || capacity>UINT32_MAX ||
        !chunk || chunk>8 || chunk>capacity) return NULL;
    @autoreleasepool {
        initialized_model source={0};
        OwnedHTTPModel *model=[OwnedHTTPModel new];
        @try {
            if (!initialized_model_load_with_override(&source,directory,1,override_path)) return NULL;
            id<MTLDevice> device=MTLCreateSystemDefaultDevice();
            NSString *shaders=@(shader_directory);
            model->queue=[device newCommandQueue];
            if (!model->queue) return NULL;
            model->target=native_target_checkpoint_create(device,
                library(device,shaders,@"native_acceptance.metallib"),&source,(uint32_t)chunk,NULL,0);
            model->decoder=native_model_checkpoint_create(device,
                library(device,shaders,@"native_decoder_metal.metallib"),
                library(device,shaders,@"native_attention_prep_metal.metallib"),
                library(device,shaders,@"native_kv_metal.metallib"),
                library(device,shaders,@"native_conv_metal.metallib"),
                &source,(uint32_t)chunk,(uint32_t)capacity,0,1);
            if (!model->target || !model->decoder) return NULL;
            native_model_kv_memory memory;
            if (!native_model_checkpoint_kv_memory(model->decoder,&memory)) return NULL;
            fprintf(stderr,"KV capacity=%zu, SSD slots=%u, recent pages=%u, global=%llu bytes, sliding=%llu bytes\n",
                capacity,memory.ssd_slots,memory.ssd_recent_pages,
                (unsigned long long)memory.global_bytes,(unsigned long long)memory.sliding_bytes);
            model->capacity=capacity;
            model->chunk=chunk;
            return (__bridge_retained void *)model;
        } @catch (NSException *exception) {
            NSLog(@"%@",exception);
            return NULL;
        } @finally {
            initialized_model_free(&source);
        }
    }
}

void native_api_model_close(native_api_model *model) { (void)CFBridgingRelease(model); }

size_t native_api_model_vocabulary(const native_api_model *model) {
    if (!model) return 0;
    OwnedHTTPModel *owner=(__bridge OwnedHTTPModel *)(void *)model;
    return native_target_checkpoint_get_plan(owner->target)->head.vocabulary;
}

native_api_session *native_api_session_open_chunked(native_api_model *model,
    size_t capacity, int shared, size_t chunk) {
    if (!model) return NULL;
    OwnedHTTPModel *owner=(__bridge OwnedHTTPModel *)model;
    if (owner->active || owner->invalid || shared || capacity!=owner->capacity ||
        chunk!=owner->chunk || !native_model_checkpoint_reset(owner->decoder)) return NULL;
    native_api_session *session=calloc(1,sizeof(*session));
    if (session) {
        session->model=(__bridge_retained void *)owner;
        owner->active=YES;
    }
    return session;
}

void native_api_session_close(native_api_session *session) {
    if (!session) return;
    OwnedHTTPModel *owner=(__bridge_transfer OwnedHTTPModel *)session->model;
    if (!native_model_checkpoint_reset(owner->decoder)) owner->invalid=YES;
    owner->active=NO;
    free(session);
}

static int forward_chunk(void *context, const size_t *tokens, size_t count,
    size_t position, float *logits, size_t vocabulary) {
    BOOL prefill=logits==NULL;
    native_api_session *session=context;
    OwnedHTTPModel *owner=(__bridge OwnedHTTPModel *)session->model;
    @autoreleasepool {
        if (owner->invalid || position!=native_model_checkpoint_position(owner->decoder) ||
            !count || count>owner->chunk || position>owner->capacity ||
            count>owner->capacity-position) return 0;
        int32_t *ids=native_target_checkpoint_ids(owner->target).contents;
        for (size_t i=0;i<count;++i) {
            if (tokens[i]>=vocabulary) return 0;
            ids[i]=(int32_t)tokens[i];
        }
        id<MTLCommandBuffer> command=[owner->queue commandBuffer];
        if (!(prefill ?
            native_target_checkpoint_encode_prefill(owner->target,owner->decoder,command,(uint32_t)count) :
            native_target_checkpoint_encode(owner->target,owner->decoder,command,(uint32_t)count,NULL)))
            return 0;
        session->cancelled=session->cancel && session->cancel(session->cancel_context);
        if (session->cancelled) {
            if (!native_target_checkpoint_finish(owner->target,0)) owner->invalid=YES;
            return 0;
        }
        [command commit];
        [command waitUntilCompleted];
        if (command.status!=MTLCommandBufferStatusCompleted) {
            native_target_checkpoint_finish(owner->target,0);
            owner->invalid=YES;
            return 0;
        }
        const int32_t *picks=native_target_checkpoint_picks(owner->target).contents;
        for (size_t i=0;!prefill && i<count;++i) {
            if (picks[i]<0 || (size_t)picks[i]>=vocabulary) {
                if (!native_target_checkpoint_finish(owner->target,0)) owner->invalid=YES;
                return 0;
            }
        }
        session->cancelled=session->cancel && session->cancel(session->cancel_context);
        if (!native_target_checkpoint_finish(owner->target,session->cancelled?0:(uint32_t)count)) {
            owner->invalid=YES;
            return 0;
        }
        if (session->cancelled) return 0;
        if (!prefill) session->selected=(size_t)picks[count-1];
        return 1;
    }
}

static int forward_one(void *context, size_t token, size_t position, float *logits, size_t vocabulary) {
    return forward_chunk(context,&token,1,position,logits,vocabulary);
}

int native_api_session_generate(native_api_session *session,
    const native_generation_options *options, const size_t *prompt, size_t prompt_count,
    uint64_t seed, native_generation_cancel_fn cancel, void *cancel_context,
    native_generation_token_fn emit, void *emit_context, size_t *output,
    size_t output_capacity, native_generation_result *result) {
    (void)seed;
    if (!result) return 0;
    *result=(native_generation_result){.stop=NATIVE_GENERATION_INVALID};
    if (!session || !options) return 0;
    OwnedHTTPModel *owner=(__bridge OwnedHTTPModel *)session->model;
    if (owner->invalid || options->start_position || native_model_checkpoint_position(owner->decoder) ||
        options->vocab_size!=native_api_model_vocabulary(session->model) ||
        options->temperature!=0 || options->top_p!=1 || options->top_k ||
        prompt_count>owner->capacity || (options->max_new_tokens &&
        options->max_new_tokens-1>owner->capacity-prompt_count)) return 0;
    /* The existing scheduler requires a workspace even though a valid
     * device-selected token bypasses sampling and never reads these logits. */
    float *logits=calloc(options->vocab_size,sizeof(float));
    if (!logits) return 0;
    session->selected=SIZE_MAX;
    session->cancel=cancel;
    session->cancel_context=cancel_context;
    session->cancelled=0;
    int ok=native_generation_run_stream_select(options,prompt,prompt_count,
        forward_one,session,NULL,forward_chunk,owner->chunk,cancel,cancel_context,
        emit,emit_context,NULL,logits,options->vocab_size,output,output_capacity,
        result,&session->selected);
    session->cancel=NULL;
    session->cancel_context=NULL;
    free(logits);
    if (session->cancelled && !owner->invalid) {
        result->stop=NATIVE_GENERATION_CANCELLED;
        result->forward_status=0;
        return 1;
    }
    return ok;
}
