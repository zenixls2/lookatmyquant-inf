#import <Metal/Metal.h>
#include "native_qwen4_ple_runtime.h"
#include "native_qwen4_ple_ids.h"

struct native_qwen4_ple_runtime {
    native_qwen4_aux *aux;
    native_qwen4_ple_lookup *lookup;
    native_qwen4_ple_project *project;
    native_qwen4_ple_conv *conv;
    native_qwen4_ple_conv_weights weights;
    native_qwen4_ple_ids history;
    uint32_t ids[16];
    int encoded,bound,invalid;
    __strong id<MTLBuffer> emb,key,value;
};
static int begin(void *ctx,unsigned position,unsigned token) {
    native_qwen4_ple_runtime *s=ctx;
    return s && !s->invalid && !s->encoded &&
        native_qwen4_ple_ids_next(&s->history,position,token,s->ids);
}
static int encode(void *ctx,void *cmd,unsigned position,void *hidden) {
    native_qwen4_ple_runtime *s=ctx;
    if (!s || !s->history.pending || s->encoded || position!=s->history.position) return 0;
    void *emb=(__bridge void *)s->emb,*key=(__bridge void *)s->key,*value=(__bridge void *)s->value;
    s->encoded=native_qwen4_ple_lookup_encode(s->lookup,cmd,s->ids,emb) &&
        native_qwen4_ple_project_encode(s->project,cmd,emb,key,value) &&
        native_qwen4_ple_conv_encode(s->conv,cmd,position,hidden,key,value,&s->weights);
    return s->encoded;
}
static int finish(void *ctx,int accept) {
    native_qwen4_ple_runtime *s=ctx;
    unsigned pos=s->history.position;
    /* A rejected token can fail before layer one. In that case there is
     * only an ID reservation, never a pending convolution write. */
    if ((accept && !s->encoded) ||
        (s->encoded && !native_qwen4_ple_conv_finish(s->conv,pos,1,accept)) ||
        !native_qwen4_ple_ids_finish(&s->history,pos,accept)) s->invalid=1;
    s->encoded=0;
    return !s->invalid;
}
void native_qwen4_ple_runtime_destroy(native_qwen4_ple_runtime *s) {
    if (!s) return;
    native_qwen4_ple_conv_destroy(s->conv);
    native_qwen4_ple_project_destroy(s->project);
    native_qwen4_ple_lookup_destroy(s->lookup);
    native_qwen4_aux_destroy(s->aux);
    s->emb=nil; s->key=nil; s->value=nil;
    free(s);
}
native_qwen4_ple_runtime *native_qwen4_ple_runtime_create(void *device,const char *root,
    size_t budget,const char *lookup,const char *project,const char *conv,
    char *error,size_t error_bytes) {
    if (!device || !root || !lookup || !project || !conv ||
        budget<NATIVE_QWEN4_PLE_RUNTIME_BYTES) return NULL;
    native_qwen4_ple_runtime *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    id<MTLDevice> d=(__bridge id<MTLDevice>)device;
    MTLResourceOptions opts=MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked;
    s->emb=[d newBufferWithLength:4096 options:opts];
    s->key=[d newBufferWithLength:16384 options:opts];
    s->value=[d newBufferWithLength:4096 options:opts];
    if (!s->emb || !s->key || !s->value ||
        !(s->aux=native_qwen4_aux_create(device,root,NATIVE_QWEN4_AUX_BYTES)) ||
        !(s->lookup=native_qwen4_ple_lookup_create(device,root,NATIVE_QWEN4_PLE_LOOKUP_BYTES,
                                                     lookup,error,error_bytes)) ||
        !(s->project=native_qwen4_ple_project_create(device,root,NATIVE_QWEN4_PLE_PROJECT_BYTES,
                                                      project,error,error_bytes)) ||
        !(s->conv=native_qwen4_ple_conv_create(device,conv,error,error_bytes))) {
        native_qwen4_ple_runtime_destroy(s);
        return NULL;
    }
    native_qwen4_ple_ids_init(&s->history);
    return s;
}
int native_qwen4_ple_runtime_bind(native_qwen4_ple_runtime *s,native_qwen4_workspace *w) {
    if (!s || s->bound || !w || w->decode.ple || w->blocks[1].ple ||
        !native_qwen4_aux_bind(s->aux,&w->tail,&s->weights)) return 0;
    w->decode.ple=s; w->decode.begin=begin; w->decode.finish=finish;
    w->blocks[1].ple_context=s; w->blocks[1].ple=encode;
    s->bound=1;
    return 1;
}
