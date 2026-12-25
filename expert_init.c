#include "expert_init.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void side_free(expert_side *s) {
    free(s->fid); free(s->loc); free(s->row_groups);
    *s = (expert_side){0};
}

void expert_init_free(expert_init *m) {
    if (!m) return;
    side_free(&m->gu); side_free(&m->dn);
}

static const tensor *get(const checkpoint_part *p, const char *side,
                         const char *fmt, const char *suffix) {
    char name[64];
    int n = snprintf(name, sizeof(name), "%s_%s%s%s", side, fmt,
                     *fmt ? "_" : "", suffix);
    return n < 0 || (size_t)n >= sizeof(name) ? NULL :
           tensor_store_find(&p->weights, name);
}

/* Validate metadata before allocating from its dimensions. */
static int map_width(const tensor *t, size_t count, size_t *width) {
    const char *d;
    if (!t || !t->data || !memchr(t->dtype, 0, sizeof(t->dtype))) return 0;
    d = t->dtype;
    if (d[0] != '<' && d[0] != '>' && d[0] != '|' && d[0] != '=') return 0;
    if (!strcmp(d+1,"i1")) *width=1;
    else if (!strcmp(d+1,"i2")) *width=2;
    else if (!strcmp(d+1,"i4")) *width=4;
    else return 0;
    return count <= SIZE_MAX / *width && t->bytes == count * *width;
}

static void read_map(const tensor *t, size_t count, size_t width, int32_t *out) {
    const char *d=t->dtype;
    const uint16_t one=1;
    /* NumPy interprets the byte-order-neutral marker on multi-byte integer
     * dtypes as native byte order, just like '='. */
    int big = d[0]=='>' || ((d[0]=='=' || d[0]=='|') &&
                            *(const unsigned char *)&one==0);
    for (size_t i=0; i<count; ++i) {
        uint32_t v=0;
        size_t index=i;
        if (t->fortran_order) {
            size_t groups=t->rank==3 ? t->shape[1] : 1;
            size_t expert=i/(groups*2), group=(i/2)%groups, component=i%2;
            index=expert+t->shape[0]*(group+groups*component);
        }
        for (size_t j=0; j<width; ++j) {
            size_t k=big ? j : width-1-j;
            v=(v<<8) | t->data[index*width+k];
        }
        if (width<4 && (v & (1u << (width*8-1))))
            v |= UINT32_MAX << (width*8);
        /* Preserve the bit pattern without implementation-defined unsigned cast. */
        memcpy(&out[i], &v, sizeof(v));
    }
}

/* At least one byte must exist for each declared leading-dimension location.
 * This is a necessary condition, not full dtype/shape validation. */
static int location_bytes(const tensor *t, size_t locations) {
    return t && t->rank <= TENSOR_MAX_RANK && t->data &&
           t->bytes >= locations && t->bytes % locations == 0;
}

static int load_side(expert_side *s, const checkpoint_part *p,
                     const char *prefix, size_t experts) {
    const tensor *map = get(p,prefix,"","rg_map");
    s->signs_out=get(p,prefix,"","signs_out");
    s->has_row_groups = map != NULL;
    if (!map) map=get(p,prefix,"","map");
    if (!map || map->rank != (s->has_row_groups ? 3u : 2u) ||
        map->shape[0] != experts || map->shape[map->rank-1] != 2) return 0;
    s->experts=experts;
    s->groups=s->has_row_groups ? map->shape[1] : 1;
    if (!s->groups || experts > SIZE_MAX / s->groups ||
        experts*s->groups > SIZE_MAX / (2*sizeof(int32_t)) ||
        experts > SIZE_MAX / sizeof(int32_t)) return 0;
    size_t pairs=experts*s->groups;
    size_t width;
    if (!map_width(map,pairs*2,&width)) return 0;
    int32_t *entries=malloc(pairs*2*sizeof(*entries));
    s->fid=malloc(experts*sizeof(*s->fid));
    s->loc=malloc(experts*sizeof(*s->loc));
    if (!entries || !s->fid || !s->loc) { free(entries); return 0; }
    read_map(map,pairs*2,width,entries);

    for (size_t i=0; i<INKLING_EXPERT_COUNT; ++i) {
        const char *name=inkling_format_get((int)i)->name;
        expert_slab *b=&s->slabs[i];
        b->codes=get(p,prefix,name,"codes");
        if (!b->codes) continue;
        b->scales=get(p,prefix,name,"scales");
        if (i==7) b->outer=get(p,prefix,name,"outer");
        if (!b->codes->rank || b->codes->rank > TENSOR_MAX_RANK ||
            !b->codes->shape[0] ||
            !location_bytes(b->codes,b->codes->shape[0]) ||
            !location_bytes(b->scales,b->codes->shape[0]) ||
            !b->scales->rank ||
            b->scales->shape[0]!=b->codes->shape[0] ||
            (i==7 && (!b->outer || b->outer->rank > TENSOR_MAX_RANK ||
                      !b->outer->data || b->outer->bytes < b->codes->shape[0]))) {
            free(entries); return 0;
        }
        b->locations=b->codes->shape[0];
    }
    for (size_t i=0; i<pairs; ++i) {
        int32_t fid=entries[2*i], loc=entries[2*i+1];
        if (fid<0 || fid>=INKLING_EXPERT_COUNT || loc<0 || !s->slabs[fid].codes ||
            (size_t)loc>=s->slabs[fid].locations) { free(entries); return 0; }
    }
    for (size_t i=0; i<experts; ++i) {
        s->fid[i]=entries[2*i*s->groups];
        s->loc[i]=s->has_row_groups ? 0 : (uint32_t)entries[2*i+1];
    }
    if (s->has_row_groups) s->row_groups=entries;
    else free(entries);
    return 1;
}

int expert_init_load(expert_init *dst, const checkpoint_part *part,
                     size_t expert_count) {
    expert_init tmp={0};
    if (!dst || !part || !expert_count ||
        !load_side(&tmp.gu,part,"gu",expert_count) ||
        !load_side(&tmp.dn,part,"dn",expert_count)) {
        expert_init_free(&tmp); return 0;
    }
    expert_init_free(dst); *dst=tmp; return 1;
}

int expert_fallback_bind(expert_fallback_view *dst, const expert_init *experts,
                         const checkpoint_part *luts) {
    static const expert_format_params params[INKLING_EXPERT_COUNT] = {
        {1, 4, 512, UINT32_C(0x9e3779b1)},
        {2, 4, 512, UINT32_C(0x9e3779b1)},
        {3, 2, 1024, UINT32_C(0x9e3779b1)},
        {1, 1, 4096, 0}, {2, 1, 4096, 0},
        {3, 1, 4096, 0}, {4, 1, 4096, 0}, {0},
        {0, 1, 4096, 0}, {0, 1, 4096, 0}, {0, 1, 4096, 0},
        {0, 1, 4096, 0}, {0, 1, 4096, 0}, {5, 1, 4096, 0}
    };
    if (!dst || !experts || !luts) return 0;
    expert_fallback_view view = {0};
    const expert_side *src[2] = {&experts->gu, &experts->dn};
    expert_fallback_side *out[2] = {&view.gu, &view.dn};
    for (size_t side = 0; side < 2; ++side) {
        if (src[side]->slabs[INKLING_NVFP4].codes) {
            out[side]->e2m1=tensor_store_find(&luts->weights,"nvfp4_e2m1");
            out[side]->e4m3=tensor_store_find(&luts->weights,"nvfp4_e4m3");
        }
        for (unsigned f = 0; f < INKLING_EXPERT_COUNT; ++f) {
            if (f==INKLING_NVFP4) continue;
            const expert_slab *slab = &src[side]->slabs[f];
            if (!slab->codes) continue;
            const tensor *lut = tensor_store_find(&luts->weights, inkling_format_get(f)->name);
            if (!lut) return 0;
            out[side]->slabs[out[side]->count++] =
                (expert_fallback_slab){f, slab, lut, &params[f]};
        }
    }
    *dst = view;
    return 1;
}
