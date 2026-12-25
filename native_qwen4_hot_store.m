#import <Metal/Metal.h>
#include "native_qwen4_hot_store.h"
#include "native_qwen4_project_gather.h"
#include "native_qwen4_rotate.h"
#include <errno.h>
#include <stdlib.h>
#include <unistd.h>

struct native_qwen4_hot_store {
    native_qwen4_hot_stats stats;
    native_qwen4_hot_view views[40];
    native_qwen4_hot_plan *plans[40];
};

void native_qwen4_hot_store_destroy(native_qwen4_hot_store *s) {
    if (!s) return;
    for (size_t i=0;i<s->stats.layers;++i) {
        (void)(__bridge_transfer id)s->views[i].slab;
        (void)(__bridge_transfer id)s->views[i].gu_s_in;
        native_qwen4_hot_plan_destroy(s->plans[i]);
    }
    free(s);
}

static int allocate(id<MTLDevice> device,size_t bytes,void **out) {
    id<MTLBuffer> b=[device newBufferWithLength:bytes
        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
    if (!b) return ENOMEM;
    if (b.device!=device || b.length!=bytes || !b.contents ||
        b.storageMode!=MTLStorageModeShared ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return EINVAL;
    *out=(__bridge_retained void *)b;
    return 0;
}

static int load(native_qwen4_hot_stats *stats,int fd,void *buffer,size_t dst,
                size_t src,size_t bytes) {
    uint8_t *base=[(__bridge id<MTLBuffer>)buffer contents];
    while (bytes) {
        ++stats->payload_preads;
        ssize_t n=pread(fd,base+dst,bytes,(off_t)src);
        if (n<0 && errno==EINTR) continue;
        if (n<0) return errno;
        if (!n) return EIO;
        stats->payload_bytes+=n;
        dst+=n;
        src+=n;
        bytes-=n;
    }
    return 0;
}

native_qwen4_hot_store *native_qwen4_hot_store_create(void *device,
    const native_qwen4_hot_index *index,size_t layers,size_t budget) {
    if (!device || !index || !layers || layers>40) { errno=EINVAL; return NULL; }
    id<MTLDevice> d=(__bridge id<MTLDevice>)device;
    native_qwen4_hot_store *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->stats.layers=layers;
    const int device_mv=q4_device_mv_enabled();
    const size_t extra=device_mv ? 2*Q4_MAP_BYTES+3*Q4_ROTATE_MAP_BYTES :
        (q4_gather_enabled(0) || q4_gather_enabled(1)) ? 2*Q4_MAP_BYTES : 0;
    int rc=0;
    for (unsigned i=0;i<layers;++i) {
        native_qwen4_hot_plan *p=native_qwen4_hot_plan_create(index,i);
        if (!p) { rc=errno; goto fail; }
        s->plans[i]=p;
        if (p->gu_s_in.bytes!=2048) { rc=EINVAL; goto fail; }
        size_t signs=p->gu_s_in.bytes+(p->count?extra:0);
        if (p->slab_bytes>d.maxBufferLength || signs>d.maxBufferLength ||
            p->slab_bytes>budget || signs>budget-p->slab_bytes) {
            rc=EFBIG;
            goto fail;
        }
        budget-=p->slab_bytes+signs;
        s->stats.slab_bytes+=p->slab_bytes;
        s->stats.sign_bytes+=signs;
        s->stats.experts+=p->count;
    }
    for (unsigned i=0;i<layers;++i) @autoreleasepool {
        native_qwen4_hot_plan *p=s->plans[i];
        native_qwen4_hot_view *v=&s->views[i];
        v->count=p->count;
        v->slab_bytes=p->slab_bytes;
        v->gu_disabled=p->gu_disabled;
        v->dn_disabled=p->dn_disabled;
        if (p->slab_bytes) rc=allocate(d,p->slab_bytes,&v->slab);
        if (!rc) rc=allocate(d,p->gu_s_in.bytes+(p->count?extra:0),&v->gu_s_in);
        if (!rc) rc=load(&s->stats,p->fd,v->gu_s_in,0,p->gu_s_in.offset,p->gu_s_in.bytes);
        if (rc) goto fail;
        if (extra && p->count) {
            uint8_t *base=[(__bridge id<MTLBuffer>)v->gu_s_in contents];
            q4_gather_binding *map=(void *)(base+Q4_SIGN_BYTES);
            _Static_assert(NATIVE_QWEN4_HOT_MAX_BYTES<UINT32_MAX-1,"rotation offsets");
            uint32_t *rot=(void *)(base+Q4_SIGN_BYTES+2*Q4_MAP_BYTES);
            for (unsigned e=0;e<256;++e) {
                native_qwen4_binding g=p->experts[e].gu,d=p->experts[e].dn;
                map[e]=(q4_gather_binding){g.format_id,g.code_word,g.scale_half};
                map[256+e]=(q4_gather_binding){d.format_id,d.code_word,d.scale_half};
                if (device_mv) {
                    // Reserve UINT32_MAX for bypass and UINT32_MAX-1 for cold.
                    const uint32_t cold=UINT32_MAX-1;
                    rot[256*NATIVE_QWEN4_GU_OUT+e]=!g.format_id ? cold :
                        (p->gu_disabled & (1u<<g.format_id)) ? UINT32_MAX : (uint32_t)g.s_out_bits.offset;
                    rot[256*NATIVE_QWEN4_DN_IN+e]=!d.format_id ? cold : (uint32_t)d.s_in_bits.offset;
                    rot[256*NATIVE_QWEN4_DN_OUT+e]=!d.format_id ? cold :
                        (p->dn_disabled & (1u<<d.format_id)) ? UINT32_MAX : (uint32_t)d.s_out_bits.offset;
                }
            }
        }
        for (size_t j=0;j<p->copy_count;++j) {
            native_qwen4_hot_copy c=p->copies[j];
            rc=load(&s->stats,p->fd,v->slab,c.slab_offset,c.file_offset,c.bytes);
            if (rc) goto fail;
        }
        p->fd=-1;
    }
    return s;
fail:
    native_qwen4_hot_store_destroy(s);
    errno=rc;
    return NULL;
}

const native_qwen4_hot_stats *native_qwen4_hot_store_stats(const native_qwen4_hot_store *s) {
    return s ? &s->stats : NULL;
}

const native_qwen4_hot_view *native_qwen4_hot_store_layer(
    const native_qwen4_hot_store *s,uint32_t layer) {
    return s && layer<s->stats.layers ? &s->views[layer] : NULL;
}

int native_qwen4_hot_store_job(const native_qwen4_hot_store *s,uint32_t layer,
    uint32_t expert,uint32_t scatter,size_t rows,native_qwen4_route_job *out) {
    if (!native_qwen4_hot_store_layer(s,layer)) return EINVAL;
    return native_qwen4_hot_plan_job(s->plans[layer],expert,scatter,rows,out);
}
