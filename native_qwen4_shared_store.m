#import <Metal/Metal.h>
#include "native_qwen4_shared_store.h"
#include <errno.h>
#include <stdlib.h>
#include <unistd.h>

struct native_qwen4_shared_store {
    native_qwen4_shared_stats stats;
    native_qwen4_shared_view views[40];
    void *owner; /* retained array of unique buffers */
};

// Account and load use the same traversal, including LUT deduplication.
typedef enum { Preflight, Load } Pass;
typedef struct {
    Pass pass;
    native_qwen4_shared_store *store;
    __unsafe_unretained id<MTLDevice> device;
    size_t budget,max_length;
    BOOL seen[NATIVE_QWEN4_SHARED_NVFP4R];
    void *luts[NATIVE_QWEN4_SHARED_NVFP4R];
} Transfer;

static int buffer(Transfer *t,int fd,native_qwen4_part part,void **dst,size_t *category) {
    if (!part.bytes) return 0;
    native_qwen4_shared_stats *s=&t->store->stats;
    if (t->pass==Preflight) {
        if (part.bytes>t->max_length || part.bytes>t->budget) return EFBIG;
        t->budget-=part.bytes;
        ++s->buffers;
        s->buffer_bytes+=part.bytes;
        *category+=part.bytes;
        return 0;
    }
    id<MTLBuffer> b=[t->device newBufferWithLength:part.bytes
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if (!b) return ENOMEM;
    if (b.device!=t->device || b.length!=part.bytes || b.storageMode!=MTLStorageModeShared ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked || !b.contents) return EINVAL;
    uint8_t *base=b.contents;
    for (size_t i=0;i<part.bytes;) {
        ++s->payload_preads;
        ssize_t n=pread(fd,base+i,part.bytes-i,part.offset+i);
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

static int projection(Transfer *t,const native_qwen4_shared_layer *l,
                      const native_qwen4_shared_projection *p,native_qwen4_shared_projection_view *v) {
    native_qwen4_shared_stats *s=&t->store->stats;
    v->format=p->format; v->m=p->m; v->n=p->n; v->lora_rank=p->lora_rank;
    if (t->pass==Preflight) ++s->projections;
    int rc=buffer(t,l->fd,p->codes,&v->codes,&s->packed_bytes);
    if (!rc) rc=buffer(t,l->fd,p->scales,&v->scales,&s->packed_bytes);
    if (!rc) rc=buffer(t,l->fd,p->s_in,&v->s_in,&s->packed_bytes);
    if (!rc) rc=buffer(t,l->fd,p->block_scales,&v->block_scales,&s->packed_bytes);
    if (!rc) rc=buffer(t,l->fd,p->outer,&v->outer,&s->packed_bytes);
    if (!rc) rc=buffer(t,l->fd,p->s_blk,&v->s_blk,&s->packed_bytes);
    if (!rc) rc=buffer(t,l->steering_fd,p->row_scale,&v->row_scale,&s->steering_bytes);
    if (!rc) rc=buffer(t,l->steering_fd,p->lora_a,&v->lora_a,&s->steering_bytes);
    if (!rc) rc=buffer(t,l->steering_fd,p->lora_b,&v->lora_b,&s->steering_bytes);
    if (rc || !p->lut.bytes) return rc;
    unsigned f=p->format;
    if (f>=NATIVE_QWEN4_SHARED_NVFP4R) return EINVAL;
    if (!t->seen[f]) {
        rc=buffer(t,l->luts_fd,p->lut,&t->luts[f],&s->lut_bytes);
        t->seen[f]=YES;
    }
    v->lut=t->luts[f];
    return rc;
}

static int layer(Transfer *t,const native_qwen4_shared_layer *l,native_qwen4_shared_view *v) {
    native_qwen4_shared_stats *s=&t->store->stats;
    if (t->pass==Preflight) s->gate_bytes+=l->shared_gate_w.bytes;
    int rc=buffer(t,l->steering_fd,l->shared_gate_w,&v->shared_gate_w,&s->steering_bytes);
    if (!rc) rc=projection(t,l,&l->gate,&v->gate);
    if (!rc) rc=projection(t,l,&l->up,&v->up);
    if (!rc) rc=projection(t,l,&l->down,&v->down);
    return rc;
}

native_qwen4_shared_store *native_qwen4_shared_store_create(void *device,
    const native_qwen4_shared_index *index,size_t layers,size_t budget) {
    if (!device || !index || !layers || layers>40 ||
        !native_qwen4_shared_index_layer(index,(uint32_t)layers-1)) { errno=EINVAL; return NULL; }
    native_qwen4_shared_store *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->stats.layers=layers;
    id<MTLDevice> d=(__bridge id<MTLDevice>)device;
    for (Pass pass=Preflight;pass<=Load;++pass) {
        if (pass==Load)
            s->owner=(__bridge_retained void *)[[NSMutableArray alloc] initWithCapacity:s->stats.buffers];
        Transfer t={.pass=pass,.store=s,.device=d,.budget=budget,.max_length=d.maxBufferLength};
        for (unsigned i=0;i<layers;++i) @autoreleasepool {
            int rc=layer(&t,native_qwen4_shared_index_layer(index,i),&s->views[i]);
            if (rc) {
                native_qwen4_shared_store_destroy(s);
                errno=rc;
                return NULL;
            }
        }
    }
    return s;
}

void native_qwen4_shared_store_destroy(native_qwen4_shared_store *s) {
    if (!s) return;
    (void)(__bridge_transfer id)s->owner;
    free(s);
}

const native_qwen4_shared_view *native_qwen4_shared_store_layer(
    const native_qwen4_shared_store *s,uint32_t layer) {
    return s && layer<s->stats.layers ? &s->views[layer] : NULL;
}

const native_qwen4_shared_stats *native_qwen4_shared_store_stats(const native_qwen4_shared_store *s) {
    return s ? &s->stats : NULL;
}
