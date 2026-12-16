#include "native_qwen4_hot_plan.h"
#include <errno.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct {
    uint8_t fmt[256];
    uint32_t slot[256];
} routing;

static int read_map(const native_qwen4_hot_layer *l,native_qwen4_part span,
                    void *dst,size_t bytes) {
    if (!bytes || bytes>1024 || span.bytes!=bytes || span.offset<l->data_offset ||
        span.offset>l->file_bytes || bytes>l->file_bytes-span.offset ||
        l->file_bytes>INT64_MAX) return EINVAL;
    for (size_t i=0;i<bytes;) {
        ssize_t n=pread(l->fd,(uint8_t *)dst+i,bytes-i,(off_t)(span.offset+i));
        if (n<0 && errno==EINTR) continue;
        if (n<0) return errno;
        if (!n) return EIO;
        i+=(size_t)n;
    }
    return 0;
}

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

static int maps(const native_qwen4_hot_layer *l,unsigned dn,routing *r) {
    const native_qwen4_hot_side *s=dn ? &l->dn : &l->gu;
    uint8_t words[1024],seen[256]={0};
    int rc=read_map(l,s->fmt,r->fmt,sizeof(r->fmt));
    if (!rc) rc=read_map(l,s->hot_slot,words,sizeof(words));
    if (rc) return rc;
    for (unsigned i=0;i<256;++i) {
        r->slot[i]=le32(words+4*i);
        unsigned id=r->fmt[i];
        // Cold-only formats need not have any hot tensor in this layer.
        if (!id || id>(dn?3u:2u)) return EINVAL;
        if (l->hot[i]) {
            if (r->slot[i]>=s->formats[id-1].count) return EINVAL;
        } else if (r->slot[i]!=UINT32_MAX) return EINVAL;
    }
    size_t total=0;
    for (unsigned k=0;k<3;++k) {
        const native_qwen4_hot_format *f=&s->formats[k];
        if (!f->count) continue;
        if (f->count>256-total || f->codec_id!=k+1 || f->kernel_id!=k+4) return EINVAL;
        rc=read_map(l,f->eids,words,4*f->count);
        if (rc) return rc;
        for (unsigned j=0;j<f->count;++j) {
            uint32_t e=le32(words+4*j);
            if (e>=256 || !l->hot[e] || seen[e] || r->fmt[e]!=f->codec_id ||
                r->slot[e]!=j) return EINVAL;
            seen[e]=1;
        }
        total+=f->count;
    }
    for (unsigned i=0;i<256;++i) if (seen[i]!=l->hot[i]) return EINVAL;
    return total==l->count ? 0 : EINVAL;
}

static int append(native_qwen4_hot_plan *p,const native_qwen4_hot_layer *l,
                  native_qwen4_part src,size_t expected,native_qwen4_part *dst) {
    if (src.offset<l->data_offset || src.offset>l->file_bytes ||
        src.bytes>l->file_bytes-src.offset || src.bytes!=expected ||
        p->copy_count>=NATIVE_QWEN4_HOT_MAX_COPIES ||
        p->slab_bytes%NATIVE_QWEN4_HOT_ALIGNMENT ||
        expected>NATIVE_QWEN4_HOT_MAX_BYTES-p->slab_bytes) return EINVAL;
    *dst=(native_qwen4_part){p->slab_bytes,expected};
    p->copies[p->copy_count++]=(native_qwen4_hot_copy){src.offset,p->slab_bytes,expected};
    p->slab_bytes+=expected;
    return 0;
}

static int bind_side(native_qwen4_hot_plan *p,const native_qwen4_hot_index *index,
                     const native_qwen4_hot_layer *l,unsigned dn,const routing *r,unsigned e) {
    unsigned bits=r->fmt[e]+1;
    native_qwen4_packed_projection w;
    native_qwen4_part eid,codes,scales;
    if (!native_qwen4_hot_index_slot(index,p->layer,dn,bits,r->slot[e],&w,&eid) ||
        w.rtr_bits!=bits) return EINVAL;
    native_qwen4_binding *b=dn ? &p->experts[e].dn : &p->experts[e].gu;
    if (append(p,l,w.codes,bits*(dn?131072:262144),&codes) ||
        append(p,l,w.scales,dn?4096:2048,&scales) ||
        (dn && append(p,l,w.s_in_bits,64,&b->s_in_bits)) ||
        append(p,l,w.s_out_bits,dn?256:128,&b->s_out_bits)) return EINVAL;
    // Even the maximum layer fits in uint32 byte offsets. Contiguous
    // codes/scales satisfy route_project's (code_word+words)*2==scale_half.
    b->format_id=bits+2;
    b->code_word=(uint32_t)(codes.offset/4);
    b->scale_half=(uint32_t)(scales.offset/2);
    return 0;
}

native_qwen4_hot_plan *native_qwen4_hot_plan_create(
    const native_qwen4_hot_index *index,uint32_t layer) {
    const native_qwen4_hot_layer *l=native_qwen4_hot_index_layer(index,layer);
    if (!l || l->count>256) { errno=EINVAL; return NULL; }
    routing gu,dn;
    int rc=maps(l,0,&gu);
    if (!rc) rc=maps(l,1,&dn);
    if (rc) { errno=rc; return NULL; }
    native_qwen4_hot_plan *p=calloc(1,sizeof(*p));
    if (!p) return NULL;
    p->fd=l->fd;
    p->layer=layer;
    p->count=l->count;
    p->gu_disabled=l->gu.disabled;
    p->dn_disabled=l->dn.disabled;
    p->gu_s_in=l->gu_s_in;
    for (unsigned e=0;e<256;++e) {
        if (!l->hot[e]) continue;
        rc=bind_side(p,index,l,0,&gu,e);
        if (!rc) rc=bind_side(p,index,l,1,&dn,e);
        if (rc) { free(p); errno=rc; return NULL; }
    }
    return p;
}

void native_qwen4_hot_plan_destroy(native_qwen4_hot_plan *p) {
    free(p);
}

int native_qwen4_hot_plan_job(const native_qwen4_hot_plan *p,uint32_t expert,
    uint32_t scatter,size_t rows,native_qwen4_route_job *out) {
    if (!p || !out || expert>=256 || !rows || rows>NATIVE_QWEN4_ROWS ||
        scatter>=rows*NATIVE_QWEN4_TOPK) return EINVAL;
    const native_qwen4_hot_binding *b=&p->experts[expert];
    if (!b->gu.format_id) return ENOENT;
    *out=(native_qwen4_route_job){scatter/NATIVE_QWEN4_TOPK,scatter,b->gu,b->dn};
    return 0;
}
