#import <Metal/Metal.h>
#include "native_qwen4_attn_store.h"
#include <errno.h>
#include <stdlib.h>
#include <unistd.h>

struct native_qwen4_attn_store {
    native_qwen4_attn_stats stats;
    native_qwen4_attn_view views[40];
    void *owner; /* retained array of unique buffers */
};

/* Traverse the same bindings for budget preflight and payload transfer. */
typedef struct {
    native_qwen4_attn_store *store;
    __unsafe_unretained id<MTLDevice> device;
    size_t remaining,max_length;
    BOOL seen[NATIVE_QWEN4_SHARED_NVFP4R];
    void *luts[NATIVE_QWEN4_SHARED_NVFP4R];
} Transfer;

static int buffer(Transfer *t,int fd,native_qwen4_part p,void **dst,size_t *category) {
    native_qwen4_attn_stats *s=&t->store->stats;
    if (!p.bytes) return EINVAL;
    if (!t->store->owner) {
        if (p.bytes>t->remaining || p.bytes>t->max_length) return EFBIG;
        t->remaining-=p.bytes;
        ++s->buffers;
        s->buffer_bytes+=p.bytes;
        *category+=p.bytes;
        return 0;
    }
    id<MTLBuffer> b=[t->device newBufferWithLength:p.bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if (!b) return ENOMEM;
    if (b.device!=t->device || b.length!=p.bytes || b.storageMode!=MTLStorageModeShared ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked || !b.contents) return EINVAL;
    uint8_t *base=b.contents;
    for (size_t i=0;i<p.bytes;) {
        ++s->payload_preads;
        ssize_t n=pread(fd,base+i,p.bytes-i,p.offset+i);
        if (n<0 && errno==EINTR) continue;
        if (n<0) return errno;
        if (!n) return EIO;
        i+=n;
        s->payload_bytes+=n;
    }
    [(__bridge NSMutableArray *)t->store->owner addObject:b];
    *dst=(__bridge void *)b;
    return 0;
}

static int projection(Transfer *t,const native_qwen4_attn_layer *l,
    const native_qwen4_attn_projection *p,native_qwen4_attn_projection_view *v) {
    native_qwen4_attn_stats *s=&t->store->stats;
    unsigned f=p->format;
    if (f>=NATIVE_QWEN4_SHARED_NVFP4R) return EINVAL;
    if (!t->store->owner) ++s->projections;
    v->format=p->format; v->m=p->m; v->n=p->n; v->lora_rank=p->lora_rank;
    int rc=buffer(t,l->fd,p->codes,&v->codes,&s->packed_bytes);
    if (!rc) rc=buffer(t,l->fd,p->scales,&v->scales,&s->packed_bytes);
    if (!rc) rc=buffer(t,l->fd,p->s_in,&v->s_in,&s->packed_bytes);
    if (!rc && p->lora_rank) rc=buffer(t,l->steering_fd,p->lora_a,&v->lora_a,&s->steering_bytes);
    if (!rc && p->lora_rank) rc=buffer(t,l->steering_fd,p->lora_b,&v->lora_b,&s->steering_bytes);
    if (!rc && !t->seen[f]) {
        rc=buffer(t,l->luts_fd,p->lut,&t->luts[f],&s->lut_bytes);
        t->seen[f]=YES;
    }
    v->lut=t->luts[f];
    return rc;
}

static int transfer(Transfer *t,const native_qwen4_attn_index *index) {
    native_qwen4_attn_stats *s=&t->store->stats;
    for (unsigned i=0;i<s->layers;++i) @autoreleasepool {
        const native_qwen4_attn_layer *l=native_qwen4_attn_index_layer(index,i);
        native_qwen4_attn_view *v=&t->store->views[i];
        v->full_attention=l->full_attention;
        int rc;
        if (l->full_attention) {
            if (!t->store->owner) s->norm_bytes+=l->q_norm.bytes+l->k_norm.bytes;
            rc=buffer(t,l->steering_fd,l->q_norm,&v->q_norm,&s->steering_bytes);
            if (!rc) rc=buffer(t,l->steering_fd,l->k_norm,&v->k_norm,&s->steering_bytes);
            if (!rc) rc=projection(t,l,&l->q_proj,&v->q_proj);
            if (!rc) rc=projection(t,l,&l->k_proj,&v->k_proj);
            if (!rc) rc=projection(t,l,&l->v_proj,&v->v_proj);
            if (!rc) rc=projection(t,l,&l->o_proj,&v->o_proj);
        } else {
            rc=projection(t,l,&l->in_proj_qkv,&v->in_proj_qkv);
            if (!rc) rc=projection(t,l,&l->in_proj_z,&v->in_proj_z);
            if (!rc) rc=projection(t,l,&l->out_proj,&v->out_proj);
        }
        if (rc) return rc;
    }
    return 0;
}

native_qwen4_attn_store *native_qwen4_attn_store_create(void *device,
    const native_qwen4_attn_index *index,size_t layers,size_t budget) {
    if (!device || !index || !layers || layers>40 ||
        !native_qwen4_attn_index_layer(index,layers-1)) { errno=EINVAL; return NULL; }
    native_qwen4_attn_store *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->stats.layers=layers;
    id<MTLDevice> d=(__bridge id<MTLDevice>)device;
    Transfer plan={.store=s,.remaining=budget,.max_length=d.maxBufferLength};
    int rc=transfer(&plan,index);
    if (!rc) {
        s->owner=(__bridge_retained void *)[[NSMutableArray alloc] initWithCapacity:s->stats.buffers];
        Transfer load={.store=s,.device=d};
        rc=s->owner ? transfer(&load,index) : ENOMEM;
    }
    if (!rc) return s;
    native_qwen4_attn_store_destroy(s);
    errno=rc;
    return NULL;
}

const native_qwen4_attn_view *native_qwen4_attn_store_layer(
    const native_qwen4_attn_store *s,uint32_t layer) {
    return s && layer<s->stats.layers ? &s->views[layer] : NULL;
}

const native_qwen4_attn_stats *native_qwen4_attn_store_stats(const native_qwen4_attn_store *s) {
    return s ? &s->stats : NULL;
}

int native_qwen4_attn_store_bind_norms(const native_qwen4_attn_store *s,
    uint32_t layer,native_qwen4_full_io *io) {
    const native_qwen4_attn_view *v=native_qwen4_attn_store_layer(s,layer);
    if (!io || !v || !v->full_attention) return 0;
    io->q_norm=v->q_norm;
    io->k_norm=v->k_norm;
    return 1;
}

void native_qwen4_attn_store_destroy(native_qwen4_attn_store *s) {
    if (!s) return;
    (void)(__bridge_transfer id)s->owner;
    free(s);
}
