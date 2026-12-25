#include "lut_init.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void lut_init_free(lut_init *m) {
    if (!m) return;
    for (size_t i=0; i<LUT_COUNT; ++i) free(m->table[i].data);
    *m=(lut_init){0};
}

/* IEEE float32 -> float16, round to nearest, ties to even. */
static uint16_t half(uint32_t f) {
    uint16_t sign=(uint16_t)((f>>16)&0x8000u);
    unsigned exp=(f>>23)&255u;
    uint32_t mant=f&0x7fffffu;
    if (exp==255) {
        if (!mant) return (uint16_t)(sign|0x7c00u);
        uint16_t payload=(uint16_t)(mant>>13);
        return (uint16_t)(sign|0x7c00u|(payload ? payload : 1));
    }
    if (exp>142) return (uint16_t)(sign|0x7c00u);
    if (exp<102) return sign;
    if (exp<=112) {
        unsigned shift=126-exp;
        uint32_t sig=mant|0x800000u;
        uint32_t q=sig>>shift;
        uint32_t rem=sig&((1u<<shift)-1);
        uint32_t mid=1u<<(shift-1);
        q+=(rem>mid || (rem==mid && (q&1)));
        return (uint16_t)(sign|q);
    }
    uint32_t q=((exp-112)<<10)|(mant>>13);
    uint32_t rem=mant&0x1fffu;
    q+=(rem>0x1000u || (rem==0x1000u && (q&1)));
    return (uint16_t)(sign|q);
}

static int alloc(lut_buffer *b, size_t count) {
    if (count>SIZE_MAX/sizeof(*b->data)) return 0;
    b->data=count ? calloc(count,sizeof(*b->data)) : NULL;
    if (count && !b->data) return 0;
    b->count=count;
    return 1;
}

static int from_tensor(lut_buffer *b, const tensor *t) {
    if (!t || t->rank>TENSOR_MAX_RANK || t->fortran_order) return 0;
    const char *d=t->dtype;
    if (d[0]!='<' && d[0]!='>' && d[0]!='=' && d[0]!='|') return 0;
    size_t width;
    if (!strcmp(d+1,"f2")) width=2;
    else if (!strcmp(d+1,"f4")) width=4;
    else return 0;
    size_t count=1;
    for (size_t i=0; i<t->rank; ++i) {
        if (t->shape[i] && count>SIZE_MAX/t->shape[i]) return 0;
        count*=t->shape[i];
    }
    if (count>SIZE_MAX/width || t->bytes!=count*width || (count && !t->data)) return 0;
    if (!alloc(b,count)) return 0;
    const uint16_t one=1;
    int big=d[0]=='>' || (d[0]=='=' && *(const unsigned char *)&one==0);
    for (size_t i=0; i<count; ++i) {
        uint32_t v=0;
        for (size_t j=0; j<width; ++j)
            v=(v<<8)|t->data[i*width+(big ? j : width-1-j)];
        b->data[i]=width==2 ? (uint16_t)v : half(v);
    }
    return 1;
}

static uint16_t float_bits(float f) {
    uint32_t bits;
    memcpy(&bits,&f,sizeof(bits));
    return half(bits);
}

static int nv_default(lut_buffer *b, int e4) {
    static const float e2[8]={0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
    if (!alloc(b,e4 ? 256 : 16)) return 0;
    for (size_t i=0; i<b->count; ++i) {
        float v;
        if (!e4) v=(i&8) ? -e2[i&7] : e2[i&7];
        else {
            int exp=(int)((i>>3)&15), mant=(int)(i&7);
            if (exp==15 && mant==7) v=0.0f;
            else {
                v=exp ? ldexpf(1.0f+mant/8.0f,exp-7) : ldexpf(mant/8.0f,-6);
                if (i&128) v=-v;
            }
        }
        b->data[i]=float_bits(v);
    }
    return 1;
}

static int multitable(lut_buffer *out, const lut_buffer *base, unsigned k, unsigned g) {
    size_t rows=(size_t)1 << (12+(g-1)*k);
    size_t slots=g==2 ? 2 : 4;
    if (base->count!=4096 || !alloc(out,rows*slots)) return 0;
    for (size_t i=0; i<rows; ++i)
        for (unsigned t=0; t<g; ++t)
            out->data[i*slots+t]=base->data[(i>>((g-1-t)*k))&4095];
    return 1;
}

int lut_init_load(lut_init *dst, const checkpoint_part *part) {
    static const char *names[]={"rtr1","rtr2","rtr3","ht1","ht2","ht3","rtr4"};
    static const char *nv[]={"nvfp4_e2m1","nvfp4_e4m3"};
    lut_init tmp={0};
    const char *quad=getenv("NATIVE_MOE_RTR1_QUAD");
    int use_quad=quad && !strcmp(quad,"1");
    const char *compact=getenv("NATIVE_MOE_RTR1_COMPACT_LUT");
    int use_compact=!use_quad && compact && !strcmp(compact,"1");
    if (!dst || !part) return 0;
    lut_buffer *stack=&tmp.table[LUT_RTR_STACK];
    if (!alloc(stack,INKLING_RTR_COUNT*INKLING_RTR_ENTRIES)) goto fail;
    for (int fid=0;fid<INKLING_EXPERT_COUNT;++fid) {
        const inkling_format *fmt=inkling_format_get(fid);
        if (fmt->rtr_slot<0) continue;
        const tensor *t=tensor_store_find(&part->weights,fmt->name);
        if (!t) continue;
        lut_buffer values={0};
        if (t->rank!=1 || t->shape[0]!=INKLING_RTR_ENTRIES ||
            !from_tensor(&values,t)) goto fail;
        memcpy(stack->data+fmt->rtr_slot*INKLING_RTR_ENTRIES,values.data,
               INKLING_RTR_ENTRIES*sizeof(uint16_t));
        free(values.data);
        tmp.rtr_mask|=1u<<fid;
    }
    for (size_t i=0; i<7; ++i) {
        const tensor *t=tensor_store_find(&part->weights,names[i]);
        if (t ? !from_tensor(&tmp.table[i],t) : !alloc(&tmp.table[i],512)) goto fail;
        if (i<3) {
            if (!t) {
                size_t first=i==0 ? LUT_RTR1_G2 : i==1 ? LUT_RTR2_G2 : LUT_RTR3_G2;
                if (!alloc(&tmp.table[first],512) ||
                    (i==0 && (!alloc(&tmp.table[LUT_RTR1_G3],512) ||
                              !alloc(&tmp.table[LUT_RTR1_G4],512)))) goto fail;
            } else if (i==0) {
                if (!multitable(&tmp.table[LUT_RTR1_G2],&tmp.table[i],1,2) ||
                    !multitable(&tmp.table[LUT_RTR1_G3],&tmp.table[i],1,3) ||
                    !(use_quad ? multitable(&tmp.table[LUT_RTR1_G4],&tmp.table[i],1,4) :
                                alloc(&tmp.table[LUT_RTR1_G4],512))) goto fail;
            } else if (!multitable(&tmp.table[i==1 ? LUT_RTR2_G2 : LUT_RTR3_G2],
                                   &tmp.table[i],(unsigned)i+1,2)) goto fail;
        }
    }
    for (size_t i=0; i<2; ++i) {
        const tensor *t=tensor_store_find(&part->weights,nv[i]);
        lut_buffer *b=&tmp.table[LUT_NVFP4_E2M1+i];
        if (t ? !from_tensor(b,t) : !nv_default(b,(int)i)) goto fail;
    }
    const lut_buffer *triple=&tmp.table[LUT_RTR1_G3];
    if (use_compact && triple->count==65536) {
        /* Reuse the mutually exclusive experimental quad-table slot. */
        lut_buffer *packed=&tmp.table[LUT_RTR1_G4];
        free(packed->data);
        *packed=(lut_buffer){0};
        if (!alloc(packed,16384*3)) goto fail;
        for (size_t i=0;i<16384;++i)
            memcpy(packed->data+i*3,triple->data+i*4,3*sizeof(uint16_t));
    }
    lut_init_free(dst); *dst=tmp; return 1;
fail:
    lut_init_free(&tmp); return 0;
}
