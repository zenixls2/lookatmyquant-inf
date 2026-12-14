#import <Metal/Metal.h>
#include "native_qwen4_shared_linear.h"
#include <string.h>

static unsigned fid(native_qwen4_shared_format format) {
    switch (format) {
        case NATIVE_QWEN4_SHARED_LM6: return 10;
        case NATIVE_QWEN4_SHARED_LM8: return 11;
        case NATIVE_QWEN4_SHARED_RTR3: return 5;
        case NATIVE_QWEN4_SHARED_RTR4: return 6;
        default: return 0;
    }
}

static int encode(const native_qwen4_shared_linear *s,void *command,
    const native_qwen4_shared_projection_view *first,
    const native_qwen4_shared_projection_view *second,int down,void *x) {
    if (!s || !first || !command || !x ||
        !s->pipeline || !s->rotation || !s->raw || !s->rotated ||
        s->raw==s->rotated || s->raw==x || s->rotated==x) return 0;
    const native_qwen4_shared_projection_view *p[]={first,second};
    unsigned count=second?2:1, n=down?512:2048, m=down?2048:512;
    id<MTLBuffer> dims=(__bridge id<MTLBuffer>)s->packed[3];
    if (!dims || dims.storageMode!=MTLStorageModeShared || !dims.contents ||
        dims.length!=count*32) return 0;
    uint32_t shape[16];
    memcpy(shape,dims.contents,count*32);
    for (unsigned i=0;i<12;++i)
        if (!s->packed[i] || s->packed[i]==s->rotated || s->packed[i]==s->raw) return 0;
    for (unsigned i=0;i<count;++i) {
        unsigned id=fid(p[i]->format);
        if (!id || id!=shape[8*i] || m!=shape[8*i+1] || p[i]->n!=n || p[i]->m!=m ||
            !p[i]->s_in || p[i]->s_in==s->rotated || p[i]->s_in==s->raw) return 0;
    }
    for (unsigned i=0;i<count;++i)
        if (!native_qwen4_shared_input_encode(s->rotation,command,n,i,x,p[i]->s_in,s->rotated))
            return 0;
    void *inputs[13]={s->rotated};
    memcpy(inputs+1,s->packed,sizeof(s->packed));
    return native_qwen4_shared_dense_encode(s->pipeline,command,inputs,s->raw);
}

int native_qwen4_shared_linear_encode(const native_qwen4_shared_linear *s,
    void *command,const native_qwen4_shared_view *view,int down,void *x) {
    if (!view || (down!=0 && down!=1)) return 0;
    return encode(s,command,down?&view->down:&view->gate,down?NULL:&view->up,down,x);
}

int native_qwen4_shared_single_encode(const native_qwen4_shared_linear *s,
    void *command,const native_qwen4_shared_projection_view *projection,void *x) {
    return encode(s,command,projection,NULL,0,x);
}
