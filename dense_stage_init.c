#include "dense_stage_init.h"
#include "inkling_format.h"
#include "tensor_init.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int add(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX-a) return 0;
    *out=a+b; return 1;
}
static void *alloc(size_t n, size_t w) {
    return n && w <= SIZE_MAX/n ? calloc(n,w) : NULL;
}
void dense_stage_free(dense_stage *p) {
    if (!p) return;
    free(p->codes); free(p->dims); free(p->slices); free(p->fids);
    free(p->scales); free(p->levels); free(p->signs_in);
    if (p->rotations)
        for (size_t i=0; i<p->rotation_count; i++) free(p->rotations[i].signs);
    free(p->rotations); *p=(dense_stage){0};
}
static int decoder_rotation_map(const dense_stage *s, size_t count,
                                const float **out,
                                const dense_stage_rotation **descriptors) {
    if (!s || s->n_mats != count || !s->slices ||
        s->rotation_count > count || (s->rotation_count && !s->rotations))
        return 0;
    uint32_t end = 0;
    for (size_t i=0; i<count; i++) {
        uint32_t lo=s->slices[2*i], hi=s->slices[2*i+1];
        if (lo!=end || hi<=lo) return 0;
        end=hi;
    }
    if (end!=s->total_out) return 0;
    for (size_t r=0; r<s->rotation_count; r++) {
        const dense_stage_rotation *rotation=&s->rotations[r];
        size_t i=0;
        while (i<count && (rotation->lo!=s->slices[2*i] ||
                           rotation->hi!=s->slices[2*i+1])) i++;
        if (i==count || !rotation->signs || out[i]) return 0;
        if (rotation->rank>TENSOR_MAX_RANK) return 0;
        size_t elements=1;
        for (size_t d=0; d<rotation->rank; d++) {
            size_t dim=rotation->shape[d];
            if (dim && elements>SIZE_MAX/dim) return 0;
            elements*=dim;
        }
        if (elements!=(size_t)(rotation->hi-rotation->lo)) return 0;
        out[i]=rotation->signs;
        descriptors[i]=rotation;
    }
    return 1;
}
int decoder_rotation_view_init(decoder_rotation_view *dst,
                               const dense_stage *qkv, const dense_stage *output) {
    decoder_rotation_view v={0};
    if (!dst || !decoder_rotation_map(qkv,5,v.qkv_out_rots,v.qkv_out_rot_descriptors) ||
        !decoder_rotation_map(output,1,&v.o_out_rot,&v.o_out_rot_descriptor)) return 0;
    for (size_t i=0; i<4; i++) if (v.qkv_out_rots[i]) v.has_qkv_out_rot=1;
    *dst=v;
    return 1;
}
/* Strict subset of NumPy's accepted dtypes, with arbitrary C-order shape. */
static int info(const tensor *t, char kind, int width, size_t *count, int *little) {
    if (!t || t->fortran_order || t->rank>TENSOR_MAX_RANK ||
        !memchr(t->dtype,0,sizeof(t->dtype)) || strlen(t->dtype)!=3 ||
        t->dtype[1]!=kind || t->dtype[2]!='0'+width ||
        !strchr("<>=|",t->dtype[0]) || (t->dtype[0]=='|' && width!=1)) return 0;
    size_t n=1;
    for(size_t i=0;i<t->rank;i++) {
        if (t->shape[i] && n>SIZE_MAX/t->shape[i]) return 0;
        n*=t->shape[i];
    }
    if (n>SIZE_MAX/(size_t)width || t->bytes!=n*(size_t)width ||
        (t->bytes && !t->data)) return 0;
    uint16_t one=1;
    *little=t->dtype[0]=='<' || t->dtype[0]=='|' ||
        (t->dtype[0]=='=' && *(unsigned char *)&one);
    *count=n; return 1;
}
static uint32_t word(const unsigned char *p,int little,int width) {
    uint32_t x=0;
    for(int i=0;i<width;i++) x |= (uint32_t)p[i] << (8*(little?i:width-1-i));
    return x;
}
static int code_words(const tensor *t,int id,size_t rows,size_t *words,int *le) {
    if (id==INKLING_LM6 || id==INKLING_LM8) {
        if (!info(t,'u',1,words,le) || *words%4) return 0;
        *words/=4;
        *le=1;
    } else if (!info(t,'u',4,words,le) &&
               !(id==INKLING_LM5 && info(t,'i',4,words,le))) return 0;
    return *words && !(*words%rows);
}
/* Round-to-nearest-even float32 -> IEEE binary16. */
static uint16_t half(float f) {
    uint32_t x; memcpy(&x,&f,4);
    uint32_t sign=(x>>16)&0x8000, e=(x>>23)&255, frac=x&0x7fffff;
    if(e==255) return (uint16_t)(sign|0x7c00|(frac ? ((frac>>13)|0x200) : 0));
    int exp=(int)e-127+15;
    if(exp>=31) return (uint16_t)(sign|0x7c00);
    if(exp<=0) {
        if(exp < -10) return (uint16_t)sign;
        uint32_t v=frac|0x800000, shift=(uint32_t)(14-exp);
        uint32_t q=v>>shift, rem=v&((1u<<shift)-1), mid=1u<<(shift-1);
        return (uint16_t)(sign+q+(rem>mid || (rem==mid && (q&1))));
    }
    uint32_t q=frac>>13, rem=frac&8191;
    return (uint16_t)(sign+(uint32_t)(exp<<10)+q+(rem>4096 || (rem==4096 && (q&1))));
}
static int numeric(const tensor *t, size_t expected, float **out) {
    size_t count; int le, width;
    tensor_init_dtype dtype;
    if(info(t,'f',2,&count,&le)) {width=2; dtype=TENSOR_INIT_F16;}
    else if(info(t,'f',4,&count,&le)) {width=4; dtype=TENSOR_INIT_F32;}
    else if(info(t,'i',1,&count,&le)) {width=1; dtype=TENSOR_INIT_I8;}
    else if(info(t,'u',1,&count,&le)) {width=1; dtype=TENSOR_INIT_U8;}
    else return 0;
    if(count!=expected) return 0;
    initialized_tensor v={0};
    if(tensor_init_f32(&v,t->data,count*(size_t)width,dtype,le)!=0) return 0;
    *out=v.data; return 1;
}
static int numeric_count(const tensor *t,size_t *n) {
    int le; return info(t,'f',2,n,&le) || info(t,'f',4,n,&le) ||
                   info(t,'i',1,n,&le) || info(t,'u',1,n,&le);
}
static int to_half(const tensor *t, size_t n, uint16_t *dst) {
    size_t count; int le;
    if (info(t,'f',2,&count,&le) && count==n) {
        for(size_t i=0;i<n;i++) dst[i]=(uint16_t)word(t->data+2*i,le,2);
        return 1;
    }
    float *v=NULL;
    if (!numeric(t,n,&v)) return 0;
    for(size_t i=0;i<n;i++) dst[i]=half(v[i]);
    free(v); return 1;
}
int dense_stage_init(dense_stage *dst,const dense_stage_item *it,size_t count,size_t n) {
    dense_stage p={0}; size_t cc=0,sc=0,lc=0,sg=0,rc=0;
    unsigned mask=0;
    if(!dst || !it || !count || !n || count>UINT32_MAX || n>UINT32_MAX) return 0;
    for(size_t i=0;i<count;i++) {
        int id=inkling_format_id(it[i].fmt), le; size_t c,s,l=0,si;
        if(id<0 || !it[i].m || it[i].m>UINT32_MAX ||
           !code_words(it[i].codes,id,it[i].m,&c,&le) ||
           !numeric_count(it[i].scales,&s) || s!=it[i].m ||
           (inkling_is_lm(id) && (!numeric_count(it[i].levels,&l) ||
             l!=((size_t)1<<inkling_format_get(id)->bits))) ||
           (it[i].signs_in && (!numeric_count(it[i].signs_in,&si) || si!=n)) ||
           (it[i].out_rot && it[i].signs_out &&
            (!numeric_count(it[i].signs_out,&si) || si!=it[i].m))) goto fail;
        if(c/it[i].m>UINT32_MAX || !add(cc,c,&cc) || !add(sc,s,&sc) ||
           !add(lc,l,&lc) || (it[i].signs_in && !add(sg,n,&sg)) ||
           (it[i].out_rot && it[i].signs_out && !add(rc,1,&rc)) ||
           cc>UINT32_MAX || sc>UINT32_MAX || lc>UINT32_MAX) goto fail;
        mask |= 1u<<id;
    }
    p.n=n; p.n_mats=count; p.total_out=sc; p.scale_count=sc;
    if(!add(cc,4,&p.code_count)) goto fail;
    p.level_count=lc?lc:512; p.signs_count=sg; p.rotation_count=rc;
    for(int i=0;i<INKLING_FORMAT_COUNT;i++) if(mask&(1u<<i)) p.fid_count++;
    if(count>SIZE_MAX/8 || count>SIZE_MAX/2) goto fail;
    p.codes=alloc(p.code_count,4); p.scales=alloc(sc,2);
    p.levels=alloc(p.level_count,2); p.dims=alloc(count*8,4);
    p.slices=alloc(count*2,4); p.fids=alloc(p.fid_count,4);
    p.signs_in=sg?alloc(sg,sizeof(float)):NULL;
    p.rotations=rc?alloc(rc,sizeof(*p.rotations)):NULL;
    if(!p.codes || !p.scales || !p.levels || !p.dims || !p.slices || !p.fids ||
       (sg && !p.signs_in) || (rc && !p.rotations)) goto fail;
    size_t co=0,so=0,lo=0,sio=0,ro=0,fi=0;
    for(int i=0;i<INKLING_FORMAT_COUNT;i++) if(mask&(1u<<i)) p.fids[fi++]=(uint32_t)i;
    for(size_t i=0;i<count;i++) {
        int id=inkling_format_id(it[i].fmt), le=0; size_t c=0,l=0; float *v=NULL;
        if (!code_words(it[i].codes,id,it[i].m,&c,&le)) goto fail;
        uint32_t dim[8]={(uint32_t)id,(uint32_t)it[i].m,(uint32_t)(c/it[i].m),
                         (uint32_t)co,(uint32_t)so,(uint32_t)lo,(uint32_t)so,(uint32_t)i};
        memcpy(p.dims+i*8,dim,sizeof(dim));
        p.slices[2*i]=(uint32_t)so; p.slices[2*i+1]=(uint32_t)(so+it[i].m);
        for(size_t j=0;j<c;j++)
            p.codes[co+j]=word(it[i].codes->data+4*j,le,4);
        if(!to_half(it[i].scales,it[i].m,p.scales+so)) goto fail;
        if(inkling_is_lm(id)) {
            numeric_count(it[i].levels,&l);
            if(l && !to_half(it[i].levels,l,p.levels+lo)) goto fail;
            lo+=l;
        }
        if(it[i].signs_in) {
            if(!numeric(it[i].signs_in,n,&v)) goto fail;
            memcpy(p.signs_in+sio,v,n*sizeof(float)); free(v); v=NULL; sio+=n;
        }
        if(it[i].out_rot && it[i].signs_out) {
            dense_stage_rotation *r=&p.rotations[ro++];
            r->lo=(uint32_t)so; r->hi=(uint32_t)(so+it[i].m);
            if(!numeric(it[i].signs_out,it[i].m,&r->signs)) goto fail;
            r->rank=it[i].signs_out->rank;
            memcpy(r->shape,it[i].signs_out->shape,r->rank*sizeof(*r->shape));
        }
        co+=c; so+=it[i].m;
    }
    dense_stage_free(dst); *dst=p; return 1;
fail: dense_stage_free(&p); return 0;
}
static const char *str(json_object *o,const char *key) {
    json_object *v;
    if(!json_object_object_get_ex(o,key,&v) || !json_object_is_type(v,json_type_string)) return NULL;
    const char *s=json_object_get_string(v);
    return strlen(s)==(size_t)json_object_get_string_len(v)?s:NULL;
}
static const tensor *array(const checkpoint_part *p,const char *safe,const char *suffix) {
    char name[256]; int k=snprintf(name,sizeof(name),"lin_%s_%s",safe,suffix);
    return k<0 || (size_t)k>=sizeof(name)?NULL:tensor_store_find(&p->weights,name);
}
int dense_stage_layer_init(dense_stage *dst,const checkpoint_part *p,int output,size_t n) {
    static const char *keys[]={"self_attn.q_proj.linear","self_attn.k_proj.linear",
        "self_attn.v_proj.linear","self_attn.relative_position_bias.linear",
        "self_attn.o_proj.gate_proj","self_attn.o_proj.linear"};
    json_object *linears; dense_stage_item items[5]={{0}};
    if(!p || (output!=0 && output!=1) || !json_object_is_type(p->metadata,json_type_object) ||
       !json_object_object_get_ex(p->metadata,"linears",&linears) ||
       !json_object_is_type(linears,json_type_object)) return 0;
    size_t count=output?1:5;
    for(size_t i=0;i<count;i++) {
        json_object *m,*v; const char *safe;
        if(!json_object_object_get_ex(linears,keys[output?5:i],&m) ||
           !json_object_is_type(m,json_type_object) ||
           !(items[i].fmt=str(m,"fmt")) || !(safe=str(m,"safe")) || !*safe ||
           !json_object_object_get_ex(m,"m",&v) || !json_object_is_type(v,json_type_int) ||
           json_object_get_int64(v)<=0 || json_object_get_uint64(v)>SIZE_MAX) return 0;
        items[i].m=(size_t)json_object_get_uint64(v);
        items[i].codes=array(p,safe,"codes"); items[i].scales=array(p,safe,"scales");
        items[i].signs_in=array(p,safe,"signs_in"); if(!items[i].signs_in) return 0;
        if(json_object_object_get_ex(m,"out_rot",&v)) {
            if(!json_object_is_type(v,json_type_boolean)) return 0;
            items[i].out_rot=json_object_get_boolean(v);
        }
        if(items[i].out_rot && !(items[i].signs_out=array(p,safe,"signs_out"))) return 0;
        int id=inkling_format_id(items[i].fmt);
        size_t words=inkling_words_per_row(id,n);
        const tensor *codes=items[i].codes;
        if(!words || items[i].m>SIZE_MAX/4/words || !codes ||
           codes->bytes!=items[i].m*words*4 ||
           !json_object_object_get_ex(m,"n",&v) || !json_object_is_type(v,json_type_int) ||
           json_object_get_uint64(v)!=n ||
           !json_object_object_get_ex(m,"k",&v) ||
           !(json_object_is_type(v,json_type_int) || json_object_is_type(v,json_type_double)) ||
           !inkling_rate_matches(id,json_object_get_double(v))) return 0;
        int bytes=id==INKLING_LM6 || id==INKLING_LM8;
        if (!(bytes && codes->rank==1) &&
            (codes->rank!=2 || codes->shape[0]!=items[i].m ||
             codes->shape[1]!=words*(bytes?4:1))) return 0;
        if(inkling_is_lm(id)) items[i].levels=array(p,safe,"levels");
    }
    return dense_stage_init(dst,items,count,n);
}
