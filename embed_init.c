#include "embed_init.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void embed_init_free(embed_init *m) {
    if (!m) return;
    for (size_t i = 0; m->buckets && i < m->bucket_count; ++i) {
        embed_bucket *b = &m->buckets[i];
        tensor_init_free(&b->scales); tensor_init_free(&b->signs);
        tensor_init_free(&b->levels); tensor_init_free(&b->lut);
    }
    free(m->buckets); free(m->inv_order); tensor_init_free(&m->norm);
    free(m->fast_scales); free(m->fast_levels); free(m->fast_rtr_luts);
    free(m->fast_codes); free(m->fast_b_hi); free(m->fast_b_dims); free(m->fast_signs_all);
    *m = (embed_init){0};
}
static int number(json_object *o, const char *key, size_t *out) {
    json_object *v;
    if (!json_object_object_get_ex(o, key, &v) || !json_object_is_type(v, json_type_int)) return 0;
    int64_t n = json_object_get_int64(v);
    if (n < 0 || (uint64_t)n > SIZE_MAX) return 0;
    *out = (size_t)n; return 1;
}
static int fmt_id(const char *s) {
    /* Private embedding ABI. Keep legacy LM IDs 10/11. For 12/13 k is
     * the bit count of a complete two-column period. */
    if (!strcmp(s,"rtr1p5")) return 12;
    if (!strcmp(s,"rtr2p5")) return 13;
    const char *names[] = {"ht1", "ht2", "ht3", "rtr1", "rtr2", "rtr3", "rtr4", "nvfp4", "lm6", "lm8"};
    const int ids[] = {0,1,2,3,4,5,6,7,10,11};
    for (size_t i=0; i<sizeof(ids)/sizeof(ids[0]); ++i) if (!strcmp(s,names[i])) return ids[i];
    return -1;
}
static const tensor *find(const checkpoint_part *p, size_t id, const char *suffix) {
    char name[96];
    if (!p || snprintf(name,sizeof(name),"b%zu_%s",id,suffix) >= (int)sizeof(name)) return NULL;
    return tensor_store_find(&p->weights,name);
}
/* Supported source subset matches the actual checkpoint; preserve source shape. */
static int convert(initialized_tensor *out, const tensor *t) {
    if (!t || t->fortran_order || (t->bytes && !t->data)) return 0;
    tensor_init_dtype dtype;
    if (!strcmp(t->dtype,"BF16")) dtype=TENSOR_INIT_BF16;
    else if (!strcmp(t->dtype,"F16") || !strcmp(t->dtype+1,"f2")) dtype=TENSOR_INIT_F16;
    else if (!strcmp(t->dtype,"F32") || !strcmp(t->dtype+1,"f4")) dtype=TENSOR_INIT_F32;
    else if (!strcmp(t->dtype,"I8") || !strcmp(t->dtype+1,"i1")) dtype=TENSOR_INIT_I8;
    else if (!strcmp(t->dtype,"U8") || !strcmp(t->dtype+1,"u1")) dtype=TENSOR_INIT_U8;
    else return 0;
    int little = t->dtype[0] != '>';
    return !tensor_init_f32_shaped(out,t->data,t->bytes,dtype,little,t->rank,t->shape);
}
static int vector(const tensor *t, size_t n) { return t && t->rank==1 && t->shape[0]==n; }
static uint32_t get32(const unsigned char *p, int big) {
    if (big) return (uint32_t)p[3] | (uint32_t)p[2]<<8 | (uint32_t)p[1]<<16 | (uint32_t)p[0]<<24;
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}
static int host_little_endian(void) {
#ifdef EMBED_INIT_TEST_FORCE_BIG_ENDIAN
    /* Test-only build exercises the unsupported-host rejection path. */
    return 0;
#else
    const uint16_t one=1;
    return *(const unsigned char *)&one == 1;
#endif
}
/* IEEE float32 to binary16, nearest-even (including subnormals). */
static uint16_t half(float value) {
    uint32_t f;
    memcpy(&f, &value, sizeof(f));
    uint16_t sign=(uint16_t)((f>>16)&0x8000u);
    unsigned exp=(f>>23)&255u;
    uint32_t mant=f&0x7fffffu;
    if (exp==255) {
        if (!mant) return (uint16_t)(sign|0x7c00u);
        return (uint16_t)(sign|0x7e00u|(mant>>13));
    }
    if (exp>142) return (uint16_t)(sign|0x7c00u);
    if (exp<102) return sign;
    if (exp<=112) {
        unsigned shift=126-exp;
        uint32_t sig=mant|0x800000u, q=sig>>shift;
        uint32_t rem=sig&((1u<<shift)-1), mid=1u<<(shift-1);
        q+=(rem>mid || (rem==mid && (q&1)));
        return (uint16_t)(sign|q);
    }
    uint32_t q=((exp-112)<<10)|(mant>>13), rem=mant&0x1fffu;
    q+=(rem>0x1000u || (rem==0x1000u && (q&1)));
    return (uint16_t)(sign|q);
}
/* Preserve binary16 bits on same-dtype copies; conversion from float32
 * deterministically quiets NaNs. NumPy versions may differ on NaN payloads. */
static void to_half(uint16_t *dst, const initialized_tensor *src, const tensor *t) {
    if (!strcmp(t->dtype,"F16") || !strcmp(t->dtype+1,"f2")) {
        const uint16_t one=1;
        int big=t->dtype[0]=='>' || (t->dtype[0]=='=' && !*(const unsigned char *)&one);
        for (size_t i=0;i<src->count;++i) {
            const unsigned char *p=t->data+2*i;
            dst[i]=big ? (uint16_t)((uint16_t)p[0]<<8|p[1]) :
                         (uint16_t)((uint16_t)p[1]<<8|p[0]);
        }
    } else {
        for (size_t i=0;i<src->count;++i) dst[i]=half(src->data[i]);
    }
}
static int fast_derived(embed_init *m, const checkpoint_part *part, const checkpoint_part *luts,
                        size_t codes, size_t scales, size_t levels) {
    static const char *names[]={"rtr1","rtr2","rtr3","rtr4"};
    if (codes>SIZE_MAX/sizeof(uint32_t)-4 || scales>SIZE_MAX/sizeof(uint16_t) ||
        levels>SIZE_MAX/sizeof(uint16_t) || m->bucket_count>SIZE_MAX/(2304*sizeof(float)) ||
        m->bucket_count>SIZE_MAX/(6*sizeof(uint32_t))) return 0;
    m->fast_codes_count=codes+4;
    m->fast_scales_count=scales;
    m->fast_levels_count=levels ? levels : 4;
    m->fast_codes=calloc(m->fast_codes_count,sizeof(uint32_t));
    m->fast_scales=calloc(scales,sizeof(uint16_t));
    m->fast_levels=calloc(m->fast_levels_count,sizeof(uint16_t));
    m->fast_rtr_luts=calloc(4*4096,sizeof(uint16_t));
    m->fast_signs_all=calloc(m->bucket_count*2304,sizeof(float));
    m->fast_b_hi=calloc(m->bucket_count,sizeof(uint32_t));
    m->fast_b_dims=calloc(m->bucket_count*6,sizeof(uint32_t));
    if (!m->fast_codes || (scales && !m->fast_scales) || !m->fast_levels ||
        !m->fast_rtr_luts || !m->fast_signs_all || !m->fast_b_hi || !m->fast_b_dims) return 0;
    for (size_t i=0;i<m->bucket_count;++i) {
        embed_bucket *b=&m->buckets[i];
        for (size_t j=0;j<b->codes->bytes/4;++j)
            m->fast_codes[b->code_offset+j]=get32(b->codes->data+4*j,0);
        memcpy(m->fast_signs_all+i*2304,b->signs.data,2304*sizeof(float));
        const tensor *signs=find(part,b->kb,"signs_in");
        if (!strcmp(signs->dtype,"F16") || !strcmp(signs->dtype+1,"f2")) {
            /* Deterministically quiet float16 signaling NaNs on conversion,
             * preserving sign/payload without changing the shared decoder.
             * NumPy versions and MLX can differ on NaN bit patterns. */
            for (size_t j=0;j<2304;++j) {
                float *value=m->fast_signs_all+i*2304+j;
                uint32_t bits;
                memcpy(&bits,value,sizeof(bits));
                if ((bits&0x7f800000u)==0x7f800000u && (bits&0x007fffffu)) {
                    bits|=0x00400000u;
                    memcpy(value,&bits,sizeof(bits));
                }
            }
        }
        m->fast_b_hi[i]=(uint32_t)b->hi;
        uint32_t *d=m->fast_b_dims+i*6;
        d[0]=(uint32_t)b->fid; d[1]=(uint32_t)b->k; d[2]=(uint32_t)b->words_per_row;
        d[3]=(uint32_t)b->code_offset; d[4]=(uint32_t)b->scale_offset;
        d[5]=(uint32_t)b->level_offset;
        to_half(m->fast_scales+b->scale_offset,&b->scales,find(part,b->kb,"scales"));
        if (b->fid==12 || b->fid==13)
            to_half(m->fast_levels+b->level_offset,&b->levels,
                    tensor_store_find(&luts->weights,b->format));
        else if (b->levels.count)
            to_half(m->fast_levels+b->level_offset,&b->levels,find(part,b->kb,"levels"));
    }
    for (size_t i=0;i<4;++i) {
        const tensor *t=luts ? tensor_store_find(&luts->weights,names[i]) : NULL;
        if (t) {
            initialized_tensor v={0};
            if (!convert(&v,t) || v.count!=4096) { tensor_init_free(&v); return 0; }
            to_half(m->fast_rtr_luts+i*4096,&v,t);
            tensor_init_free(&v);
        }
    }
    return 1;
}
int embed_init_load(embed_init *dst, const checkpoint_part *part,
                    const checkpoint_part *luts, const tensor *norm, double eps) {
    embed_init m = {0};
    if (!host_little_endian() || !dst || !part || !norm || norm->rank!=1 || !norm->shape[0] ||
        !json_object_is_type(part->metadata,json_type_array) || !convert(&m.norm,norm)) goto fail;
    m.hidden_size=norm->shape[0]; m.fast=m.hidden_size==2304; m.eps=eps;
    m.bucket_count=json_object_array_length(part->metadata);
    if (!m.bucket_count || m.bucket_count>SIZE_MAX/sizeof(*m.buckets)) goto fail;
    m.buckets=calloc(m.bucket_count,sizeof(*m.buckets));
    if (!m.buckets) { m.bucket_count=0; goto fail; }
    const tensor *order=tensor_store_find(&part->weights,"order");
    if (!order || order->rank!=1 || strcmp(order->dtype+1,"i4") || order->fortran_order ||
        order->shape[0]>INT32_MAX || order->shape[0]>SIZE_MAX/4 ||
        order->bytes!=order->shape[0]*4 || (order->bytes && !order->data)) goto fail;
    m.vocab_size=order->shape[0];
    if (!m.vocab_size) goto fail;
    m.inv_order=malloc(m.vocab_size*sizeof(*m.inv_order));
    if (!m.inv_order) goto fail;
    for (size_t i=0;i<m.vocab_size;++i) m.inv_order[i]=UINT32_MAX;
    for (size_t i=0;i<m.vocab_size;++i) {
        uint32_t v=get32(order->data+4*i,order->dtype[0]=='>');
        if (v>=m.vocab_size || m.inv_order[v]!=UINT32_MAX) goto fail;
        m.inv_order[v]=(uint32_t)i;
    }
    size_t lo=0, co=0, so=0, lev=0;
    for (size_t i=0;i<m.bucket_count;++i) {
        embed_bucket *b=&m.buckets[i]; json_object *e=json_object_array_get_idx(part->metadata,i), *opt;
        size_t rows;
        if (!json_object_is_type(e,json_type_object) || !number(e,"kb",&b->kb) ||
            !number(e,"rows",&rows) || !rows ||
            !json_object_object_get_ex(e,"opt",&opt) || !json_object_is_type(opt,json_type_string)) goto fail;
        const char *s=json_object_get_string(opt);
        if (strlen(s)>=sizeof(b->format) ||
            strlen(s)!=(size_t)json_object_get_string_len(opt)) goto fail;
        strcpy(b->format,s); b->fid=fmt_id(s);
        int periodic=b->fid==12 || b->fid==13;
        if (periodic) {
            json_object *rate=json_object_object_get(e,"k");
            b->k=b->fid==12 ? 3 : 5;
            if (!m.fast || !json_object_is_type(rate,json_type_double) ||
                json_object_get_double(rate)!=b->k*0.5) goto fail;
            const tensor *lut=luts ? tensor_store_find(&luts->weights,s) : NULL;
            if (!lut || !convert(&b->levels,lut) || b->levels.count!=4096) goto fail;
        } else if (!number(e,"k",&b->k) || !b->k) goto fail;
        if (m.fast && b->fid<0) goto fail;
        for (size_t j=0;j<i;++j) if (m.buckets[j].kb==b->kb) goto fail;
        if (rows>m.vocab_size-lo) goto fail;
        b->lo=lo; b->hi=lo+rows; lo=b->hi;
        b->codes=find(part,b->kb,"codes");
        const tensor *scales=find(part,b->kb,"scales"), *signs=find(part,b->kb,"signs_in");
        if (!b->codes || b->codes->fortran_order || !b->codes->bytes || !b->codes->data ||
            !vector(scales,rows) || !vector(signs,m.hidden_size) ||
            !convert(&b->scales,scales) || !convert(&b->signs,signs)) goto fail;
        int lm=!strncmp(s,"lm",2);
        if (lm) {
            const tensor *levels=find(part,b->kb,"levels");
            if (!levels || !convert(&b->levels,levels)) goto fail;
        } else if (!m.fast) {
            const tensor *lut=luts ? tensor_store_find(&luts->weights,s) : NULL;
            if (!lut || !convert(&b->lut,lut)) goto fail;
        }
        if (m.fast) {
            int lmcode=!strcmp(s,"lm6") || !strcmp(s,"lm8");
            /* The upstream fast lookup implements only RTR and LM decoding.
             * Other FMT_IDs would index outside its four-table RTR stack. */
            size_t expected_k = periodic ? b->k : b->fid>=3 && b->fid<=6 ? (size_t)b->fid-2 :
                                b->fid==10 ? 6 : b->fid==11 ? 8 : 0;
            if (!expected_k || b->k!=expected_k ||
                (lmcode && b->levels.count < ((size_t)1 << expected_k))) goto fail;
            if (strcmp(b->codes->dtype+1,lmcode ? "u1" : "u4") ||
                (b->codes->dtype[0]=='>' && !lmcode) || b->codes->bytes%4 ||
                b->codes->bytes/4%rows) goto fail;
            b->words_per_row=b->codes->bytes/4/rows;
            /* With hidden_size 2304, each supported k yields whole words.
             * Padding is harmless; truncation makes the lookup cross rows. */
            if (b->words_per_row < (periodic?1152:2304) * expected_k / 32) goto fail;
            b->code_offset=co; b->scale_offset=so; b->level_offset=lev;
            if (b->codes->bytes/4>SIZE_MAX-co || rows>SIZE_MAX-so || b->levels.count>SIZE_MAX-lev) goto fail;
            co+=b->codes->bytes/4; so+=rows; lev+=b->levels.count;
            if (co>UINT32_MAX || so>UINT32_MAX || lev>UINT32_MAX || b->hi>UINT32_MAX || b->k>UINT32_MAX || b->words_per_row>UINT32_MAX) goto fail;
        }
    }
    if (lo!=m.vocab_size) goto fail;
    if (m.fast && !fast_derived(&m,part,luts,co,so,lev)) goto fail;
    embed_init_free(dst); *dst=m; return 1;
fail:
    embed_init_free(&m); return 0;
}
