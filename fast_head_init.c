#include "fast_head_init.h"
#include "head_init.h"
#include "tensor_init.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void fast_head_free(initialized_fast_head *h) {
    if (!h) return;
    free(h->bucket_ids);
    free(h->order);
    free(h->inverse);
    dense_stage_free(&h->stage);
    *h = (initialized_fast_head){0};
}

static int number(json_object *o, const char *key, size_t *out) {
    json_object *v;
    if (!json_object_object_get_ex(o,key,&v) || !json_object_is_type(v,json_type_int) ||
        json_object_get_int64(v)<0 || json_object_get_uint64(v)>SIZE_MAX) return 0;
    *out=(size_t)json_object_get_uint64(v);
    return 1;
}
static const char *format(json_object *o) {
    json_object *v;
    if (!json_object_object_get_ex(o,"opt",&v) || !json_object_is_type(v,json_type_string))
        return NULL;
    const char *s=json_object_get_string(v);
    return strlen(s)==(size_t)json_object_get_string_len(v)?s:NULL;
}
static const tensor *bucket(const checkpoint_part *p,size_t id,const char *suffix) {
    char name[96]; int n=snprintf(name,sizeof(name),"b%zu_%s",id,suffix);
    return n<0 || (size_t)n>=sizeof(name)?NULL:tensor_store_find(&p->weights,name);
}
static int count_tensor(const tensor *t,char type,int width,size_t *count,int *little) {
    if (!t || t->fortran_order || t->rank>TENSOR_MAX_RANK ||
        !memchr(t->dtype,0,sizeof(t->dtype)) || strlen(t->dtype)!=3 ||
        t->dtype[1]!=type || t->dtype[2]!='0'+width ||
        !strchr("<>=|",t->dtype[0]) || (t->dtype[0]=='|' && width!=1)) return 0;
    size_t n=1;
    for (size_t i=0;i<t->rank;i++) {
        if (t->shape[i] && n>SIZE_MAX/t->shape[i]) return 0;
        n*=t->shape[i];
    }
    if (n>SIZE_MAX/(size_t)width || t->bytes!=n*(size_t)width || (n && !t->data)) return 0;
    const uint16_t one=1;
    *little=t->dtype[0]=='<' || t->dtype[0]=='|' ||
        (t->dtype[0]=='=' && *(const unsigned char *)&one);
    *count=n;
    return 1;
}
static uint32_t u32(const unsigned char *p,int little) {
    uint32_t x=0;
    for (int i=0;i<4;i++) x|=(uint32_t)p[i]<<(8*(little?i:3-i));
    return x;
}
int fast_head_init(initialized_fast_head *dst,const checkpoint_part *part,
                   double cap,size_t hidden) {
    initialized_fast_head h={0}; dense_stage_item *items=NULL;
    initialized_tensor *level_values=NULL;
    tensor *level_tensors=NULL;
    if (!dst || !part || hidden!=2304 ||
        !json_object_is_type(part->metadata,json_type_array)) return 0;
    h.bucket_count=json_object_array_length(part->metadata);
    if (!h.bucket_count || h.bucket_count>UINT32_MAX ||
        h.bucket_count>SIZE_MAX/sizeof(*items) ||
        h.bucket_count>SIZE_MAX/sizeof(*level_values) ||
        h.bucket_count>SIZE_MAX/sizeof(*level_tensors) ||
        h.bucket_count>SIZE_MAX/sizeof(*h.bucket_ids)) return 0;
    h.hidden_size=hidden; h.cap=cap;
    items=calloc(h.bucket_count,sizeof(*items));
    h.bucket_ids=calloc(h.bucket_count,sizeof(*h.bucket_ids));
    level_values=calloc(h.bucket_count,sizeof(*level_values));
    level_tensors=calloc(h.bucket_count,sizeof(*level_tensors));
    if (!items || !h.bucket_ids || !level_values || !level_tensors) goto fail;
    for (size_t i=0;i<h.bucket_count;i++) {
        json_object *meta=json_object_array_get_idx(part->metadata,i);
        size_t id, rows, c, levels; int little;
        if (!json_object_is_type(meta,json_type_object) || !number(meta,"kb",&id) ||
            !number(meta,"rows",&rows) || !rows || !(items[i].fmt=format(meta))) goto fail;
        for (size_t j=0;j<i;j++) if (h.bucket_ids[j]==id) goto fail;
        h.bucket_ids[i]=id;
        int fid=head_format_id(items[i].fmt), lm=inkling_is_lm(fid);
        size_t words=inkling_words_per_row(fid,hidden);
        json_object *rate=json_object_object_get(meta,"k");
        if (!words || (rate && ((!json_object_is_type(rate,json_type_int) &&
            !json_object_is_type(rate,json_type_double)) ||
            !inkling_rate_matches(fid,json_object_get_double(rate)))) ||
            rows>INT32_MAX-h.vocabulary || rows>SIZE_MAX/(words*4)) goto fail;
        h.vocabulary+=rows;
        items[i].m=rows;
        items[i].codes=bucket(part,id,"codes");
        items[i].scales=bucket(part,id,"scales");
        items[i].signs_in=bucket(part,id,"signs_in");
        if (!items[i].signs_in ||
            !count_tensor(items[i].codes,'u',lm?1:4,&c,&little) ||
            c!=rows*words*(lm?4:1)) goto fail;
        if (lm) {
            const tensor *src=bucket(part,id,"levels");
            tensor_init_dtype dtype;
            if (count_tensor(src,'f',4,&levels,&little)) dtype=TENSOR_INIT_F32;
            else if (count_tensor(src,'f',2,&levels,&little)) dtype=TENSOR_INIT_F16;
            else if (count_tensor(src,'i',1,&levels,&little)) dtype=TENSOR_INIT_I8;
            else if (count_tensor(src,'u',1,&levels,&little)) dtype=TENSOR_INIT_U8;
            else goto fail;
            if (levels!=((size_t)1<<inkling_format_get(fid)->bits) ||
                tensor_init_f32(&level_values[i],src->data,src->bytes,dtype,little)!=0)
                goto fail;
            tensor *converted=&level_tensors[i];
            memcpy(converted->dtype,"=f4",4);
            converted->rank=1;
            converted->shape[0]=levels;
            converted->bytes=levels*sizeof(float);
            converted->data=(unsigned char *)level_values[i].data;
            items[i].levels=converted;
        }
    }
    const tensor *order=tensor_store_find(&part->weights,"order");
    size_t n; int little;
    if (!count_tensor(order,'i',4,&n,&little) || order->rank!=1 || n!=h.vocabulary ||
        n>SIZE_MAX/sizeof(*h.order)) goto fail;
    h.order=malloc(n*sizeof(*h.order));
    h.inverse=malloc(n*sizeof(*h.inverse));
    if (!h.order || !h.inverse) goto fail;
    for (size_t i=0;i<n;i++) h.inverse[i]=-1;
    for (size_t i=0;i<n;i++) {
        uint32_t v=u32(order->data+4*i,little);
        if (v>=n || h.inverse[v]!=-1) goto fail;
        h.order[i]=(int32_t)v;
        h.inverse[v]=(int32_t)i;
    }
    if (!dense_stage_init(&h.stage,items,h.bucket_count,hidden)) goto fail;
    for (size_t i=0;i<h.bucket_count;i++) tensor_init_free(&level_values[i]);
    free(level_values); free(level_tensors);
    free(items);
    fast_head_free(dst); *dst=h; return 1;
fail:
    if (level_values)
        for (size_t i=0;i<h.bucket_count;i++) tensor_init_free(&level_values[i]);
    free(level_values); free(level_tensors);
    free(items); fast_head_free(&h); return 0;
}
