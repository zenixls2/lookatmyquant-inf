#include <arm_neon.h>
#include <math.h>
// The verified row and LUT use the same layout as qwen4_embed_row.
// No access to the model's mutable Metal scratch or command queue.
static int q4_expand_embedding(const q4_row *r,const unsigned char *tables,float *out){
    const unsigned offsets[]={0,448,448,448,448,448,448,64,50624,50624,34240,17856};
    if(!r || !tables || !out || r->bucket>=sizeof(offsets)/sizeof(offsets[0]))return 0;
    unsigned bits=q4_slices[r->bucket].bits;
    if(!bits){
        for(unsigned i=0;i<2048;i++){
            uint16_t u;
            memcpy(&u,(i<1024?r->codes:r->extra)+2*(i&1023),2);
            uint32_t v=(uint32_t)u<<16;
            memcpy(out+i,&v,4);
        }
    }else{
        __fp16 scale;
        memcpy(&scale,&r->scale,2);
        const unsigned char *lut=tables+520+offsets[r->bucket];
        // Zero-extend the final trellis history, never read the next row.
        uint32_t words[513]={0};
        memcpy(words,r->codes,bits*256);
        for(unsigned i=0;i<2048;i++){
            unsigned ix=r->codes[i];
            if(bits!=8){
                unsigned bit=(bits==5?i:2047-i)*bits;
                uint64_t z=(uint64_t)words[bit/32+1]<<32|words[bit/32];
                ix=(z>>(bit%32))&(bits==5?31u:4095u);
            }
            float value;
            memcpy(&value,lut+4*ix,4);
            out[i]=value*(float)scale;
        }
        for(unsigned i=0;i<2048;i+=4){
            float a=out[i],b=out[i+1],c=out[i+2],d=out[i+3];
            out[i]=(a+b)+(c+d);
            out[i+1]=(a-b)+(c-d);
            out[i+2]=(a+b)-(c+d);
            out[i+3]=(a-b)-(c-d);
        }
        for(unsigned h=4;h<2048;h*=2)
            for(unsigned i=0;i<2048;i+=2*h)
                for(unsigned j=i;j<i+h;j+=4){
                    float32x4_t a=vld1q_f32(out+j),b=vld1q_f32(out+j+h);
                    vst1q_f32(out+j,vaddq_f32(a,b));
                    vst1q_f32(out+j+h,vsubq_f32(a,b));
                }
        for(unsigned i=0;i<2048;i++){
            float v=(out[i]*0x1.6a09e6p-6f)*(float)(int8_t)r->extra[i];
            uint32_t u;
            memcpy(&u,&v,4);
            u=(u+0x7fffu+((u>>16)&1u))&0xffff0000u;
            memcpy(out+i,&u,4);
        }
    }
    for(unsigned i=0;i<2048;i++)if(!isfinite(out[i]))return 0;
    return 1;
}
int q4_embed_neon(native_qwen4_embed *s,uint32_t token,float *out){
    q4_row row={0};
    if(!s || !s->archive || token>=Q4Vocab || s->luts.length!=LutBytes ||
       q4_fetch(s->archive,token,&row))return 0;
    return q4_expand_embedding(&row,s->luts.contents,out);
}
