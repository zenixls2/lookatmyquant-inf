#import <Metal/Metal.h>
#include "native_qwen4_workspace.h"
#include <stdlib.h>
#include <string.h>

enum { Slots=2, Buffers=80 };
typedef struct {
    native_qwen4_workspace w;
    native_qwen4_project_slot slots[2][Slots];
    native_qwen4_project_arena arena[2];
    __strong id<MTLBuffer> buffers[Buffers];
    unsigned count;
    size_t bytes;
} owner;

/* The preflight and allocation passes deliberately use the same layout. */
static void *take(owner *o,id<MTLDevice> dev,size_t n) {
    if (o->count>=Buffers || (dev && n>dev.maxBufferLength)) return NULL;
    o->bytes+=n;
    unsigned i=o->count++;
    if (!dev) return &o->buffers[i];
    o->buffers[i]=[dev newBufferWithLength:n options:MTLResourceStorageModeShared |
                                                MTLResourceHazardTrackingModeTracked];
    return (__bridge void *)o->buffers[i];
}
static int layout(owner *o,id<MTLDevice> dev) {
    native_qwen4_workspace *w=&o->w;
#define GET(field,n) do {if (!((field)=take(o,dev,(n)))) return 0;} while (0)
    native_qwen4_decode_bindings *d=&w->decode;
    d->prefix=&w->prefix; d->batch=&w->batch; d->tail=&w->tail;
    GET(d->logits,1024); GET(d->probs,1024); GET(d->ids,32);
    native_qwen4_moe_batch *m=&w->batch;
    GET(m->x,4096); GET(m->top_w,32); GET(m->shared,4096);
    GET(m->routes,65536); GET(m->output,4096); GET(m->gu_in,32768);
    GET(m->scratch.gu_raw,32768); GET(m->scratch.gu_rot,16384);
    GET(m->scratch.mid,8192); GET(m->scratch.dn_in,8192);
    GET(m->scratch.dn_raw,65536); GET(m->scratch.dn_rot,65536);
    for (unsigned i=0;i<2;i++) {
        for (unsigned j=0;j<Slots;j++)
            for (unsigned k=0;k<5;k++) GET(o->slots[i][j].buffers[k],k==4?16:32);
        if (dev && native_qwen4_project_arena_init(&o->arena[i],o->slots[i],Slots)) return 0;
    }
    m->hot=&o->arena[0]; m->cold=&o->arena[1];
    native_qwen4_prefix *p=&w->prefix;
    p->moe_output=m->output; p->chain=&w->chain;
    GET(p->hidden,16384); GET(p->hyper,16384); GET(p->inj,8);
    GET(p->core,8192); GET(p->delta,4096);
    GET(w->chain.normalized,32768); GET(w->chain.y,16384);
    native_qwen4_tail *t=&w->tail;
    GET(t->norm,16384); GET(t->down,512); GET(t->activation,512);
    GET(t->up,16384); GET(t->mixed,4096);
    GET(t->packed,4*NATIVE_QWEN4_VOCAB_SIZE); GET(t->logits,4*NATIVE_QWEN4_VOCAB_SIZE);
    GET(t->token,4);
    native_qwen4_attn_block b={0};
    GET(b.x,4096); GET(b.rotated,8192); GET(b.raw,32768); GET(b.dx,64); GET(b.z,8192);
    GET(b.attn.norm,16384); GET(b.attn.down,520); GET(b.attn.mix_w,512); GET(b.attn.up,16384);
    GET(w->inject_raw,8);
    b.mlp=b.attn; /* same scratch after attention combine */
    native_qwen4_full_io f={0};
    GET(f.q_gate,16384); GET(f.k,1024); GET(f.v,1024); GET(f.query,8192);
    native_qwen4_gdn_inputs g={0};
    GET(g.qkv,32768); GET(g.z,16384); GET(g.a,128); GET(g.b,128);
    for (unsigned i=0,j=0;i<40;i++) {
        w->blocks[i]=b; w->blocks[i].layer=i;
        if (i%4==3) {
            w->full[i/4]=f;
            w->blocks[i].full=&w->full[i/4];
        } else {
            w->linear[j]=g;
            w->blocks[i].linear=&w->linear[j++];
        }
    }
#undef GET
    return 1;
}
size_t native_qwen4_workspace_bytes(void) {
    owner o={0};
    return layout(&o,nil)?o.bytes:0;
}
native_qwen4_workspace *native_qwen4_workspace_create(void *device,size_t budget) {
    size_t required=native_qwen4_workspace_bytes();
    if (!device || !required || budget<required) return NULL;
    owner *o=calloc(1,sizeof(*o));
    if (!o) return NULL;
    if (!layout(o,(__bridge id<MTLDevice>)device)) {
        native_qwen4_workspace_destroy(&o->w);
        return NULL;
    }
    return &o->w;
}
int native_qwen4_workspace_bind(native_qwen4_workspace *w) {
    if (!w) return 0;
    native_qwen4_prefix_layer tmp[40];
    for (unsigned i=0;i<40;i++)
        if (w->blocks[i].layer!=i ||
            !native_qwen4_attn_block_bind(&tmp[i],&w->blocks[i])) return 0;
    memcpy(w->prefix.layers,tmp,sizeof(tmp));
    return 1;
}
void native_qwen4_workspace_destroy(native_qwen4_workspace *w) {
    if (!w) return;
    owner *o=(owner *)w;
    for (unsigned i=0;i<o->count;i++) o->buffers[i]=nil;
    free(o);
}
