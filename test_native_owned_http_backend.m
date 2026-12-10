#import "native_target_checkpoint.h"
#include "native_owned_http_backend.h"
#include <assert.h>
#include <stdlib.h>

static unsigned commands, resets, uploads, rejects, commits, prefills;
static int cancel_on_wait, cancelled;

@interface MockMetal : NSObject
@property(nonatomic) MTLCommandBufferStatus status;
@end
@implementation MockMetal
- (id)newCommandQueue { return self; }
- (id)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
    (void)url; (void)error; return self;
}
- (id)commandBuffer { ++commands; return [MockMetal new]; }
- (void)commit { assert(self.status==MTLCommandBufferStatusNotEnqueued); }
- (void)waitUntilCompleted {
    self.status=MTLCommandBufferStatusCompleted;
    if (cancel_on_wait) cancelled=1;
}
@end

@interface MockBuffer : NSObject {
@public
    int32_t values[8];
}
@end
@implementation MockBuffer
- (void *)contents { return values; }
@end

id<MTLDevice> MTLCreateSystemDefaultDevice(void) { return (id<MTLDevice>)[MockMetal new]; }

struct native_model_checkpoint { uint32_t position, staged; };
struct native_target_checkpoint {
    native_target_checkpoint_plan plan;
    native_model_checkpoint *decoder;
    void *ids, *picks;
};

int initialized_model_load_with_override(initialized_model *m,const char *d,int fast,const char *o) {
#ifdef OWNED_HTTP_MOCK_SERVER
    assert(getenv("NATIVE_METAL_CONV_PROJECT_SIMD") &&
           !strcmp(getenv("NATIVE_METAL_CONV_PROJECT_SIMD"),"2"));
    assert(getenv("NATIVE_METAL_T1_MOE") &&
           !strcmp(getenv("NATIVE_METAL_T1_MOE"),"1"));
#endif
    (void)m; (void)d; (void)o; assert(fast==1); return 1;
}
void initialized_model_free(initialized_model *m) { (void)m; }

native_model_checkpoint *native_model_checkpoint_create(id<MTLDevice> d,id<MTLLibrary> a,
    id<MTLLibrary> b,id<MTLLibrary> c,id<MTLLibrary> e,const initialized_model *m,
    uint32_t rows,uint32_t capacity,int shared,int paired) {
    (void)d; (void)a; (void)b; (void)c; (void)e; (void)m;
    assert(rows==2 && capacity==8 && !shared && paired);
    ++uploads;
    return calloc(1,sizeof(native_model_checkpoint));
}
void native_model_checkpoint_free(native_model_checkpoint *m) { free(m); }
uint32_t native_model_checkpoint_position(const native_model_checkpoint *m) { return m->position; }
int native_model_checkpoint_kv_memory(const native_model_checkpoint *m,native_model_kv_memory *memory) {
    (void)m; *memory=(native_model_kv_memory){0}; return 1;
}
int native_model_checkpoint_reset(native_model_checkpoint *m) {
    assert(!m->staged); m->position=0; ++resets; return 1;
}

native_target_checkpoint *native_target_checkpoint_create(id<MTLDevice> d,id<MTLLibrary> l,
    const initialized_model *m,uint32_t rows,const int32_t *eos,uint32_t count) {
    (void)d; (void)l; (void)m; assert(rows==2 && !eos && !count);
    native_target_checkpoint *t=calloc(1,sizeof(*t));
    t->plan.head.vocabulary=32;
    t->ids=(__bridge_retained void *)[MockBuffer new];
    t->picks=(__bridge_retained void *)[MockBuffer new];
    return t;
}
void native_target_checkpoint_free(native_target_checkpoint *t) {
    if (!t) return;
    (void)CFBridgingRelease(t->ids); (void)CFBridgingRelease(t->picks); free(t);
}
const native_target_checkpoint_plan *native_target_checkpoint_get_plan(const native_target_checkpoint *t) {
    return &t->plan;
}
id<MTLBuffer> native_target_checkpoint_ids(const native_target_checkpoint *t) { return (__bridge id)t->ids; }
id<MTLBuffer> native_target_checkpoint_picks(const native_target_checkpoint *t) { return (__bridge id)t->picks; }
int native_target_checkpoint_encode(native_target_checkpoint *t,native_model_checkpoint *m,
    id<MTLCommandBuffer> command,uint32_t rows,const native_acceptance_config *a) {
    assert(!a && !t->decoder && command.status==MTLCommandBufferStatusNotEnqueued && rows<=2);
    t->decoder=m; m->staged=rows;
    const int32_t *ids=native_target_checkpoint_ids(t).contents;
    int32_t *picks=native_target_checkpoint_picks(t).contents;
    for (uint32_t i=0;i<rows;++i) picks[i]=(ids[i]+1)%32;
    return 1;
}
int native_target_checkpoint_encode_prefill(native_target_checkpoint *t,native_model_checkpoint *m,
    id<MTLCommandBuffer> command,uint32_t rows) {
    assert(!t->decoder && command.status==MTLCommandBufferStatusNotEnqueued && rows<=2);
    t->decoder=m; m->staged=rows; ++prefills;
    int32_t *picks=native_target_checkpoint_picks(t).contents;
    for (uint32_t i=0;i<rows;++i) picks[i]=-1;
    return 1;
}
int native_target_checkpoint_finish(native_target_checkpoint *t,uint32_t accepted) {
    assert(t->decoder && accepted<=t->decoder->staged);
    if (accepted) { ++commits; t->decoder->position+=accepted; }
    else ++rejects;
    t->decoder->staged=0; t->decoder=NULL; return 1;
}

#ifndef OWNED_HTTP_MOCK_SERVER
static int cancel(void *context) { (void)context; return cancelled; }
static int emit(void *context,size_t token) {
    size_t *next=context;
    assert(token==(*next)++);
    return 0;
}

int main(void) {
    @autoreleasepool {
        native_api_model *model=native_owned_http_model_open("mock",NULL,"mock",8,2);
        assert(model && native_api_model_vocabulary(model)==32 && uploads==1);
        native_api_session *session=native_api_session_open_chunked(model,8,0,2);
        assert(session && !native_api_session_open_chunked(model,8,0,2));
        size_t prompt[]={1,2,3}, eos[]={5}, output[6], next=4;
        native_generation_options options={.vocab_size=32,.max_new_tokens=6,.eos_tokens=eos,.eos_count=1,.top_p=1};
        native_generation_result result;
        options.temperature=1;
        assert(!native_api_session_generate(session,&options,prompt,3,0,cancel,NULL,emit,&next,output,6,&result));
        assert(commands==0);
        options.temperature=0;
        assert(native_api_session_generate(session,&options,prompt,3,0,cancel,NULL,emit,&next,output,6,&result));
        assert(result.stop==NATIVE_GENERATION_EOS && result.next_position==4 &&
            result.prompt_forwarded==3 && result.generated==2 && output[0]==4 && output[1]==5);
        assert(commands==3 && commits==3 && prefills==1);
        native_api_session_close(session);
        session=native_api_session_open_chunked(model,8,0,2);
        cancel_on_wait=1; next=4;
        assert(native_api_session_generate(session,&options,prompt,3,0,cancel,NULL,emit,&next,output,6,&result));
        assert(result.stop==NATIVE_GENERATION_CANCELLED && !result.next_position &&
            !result.prompt_forwarded && !result.generated && rejects==1 && commits==3);
        native_api_session_close(session);
        cancel_on_wait=cancelled=0;
        session=native_api_session_open_chunked(model,8,0,2);
        assert(native_api_session_generate(session,&options,prompt,3,0,cancel,NULL,emit,&next,output,6,&result));
        assert(result.stop==NATIVE_GENERATION_EOS && uploads==1 && resets==5);
        native_api_session_close(session);
        native_api_model_close(model);
    }
}
#endif
