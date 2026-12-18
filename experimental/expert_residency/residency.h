#ifndef LAMQ_EXPERT_RESIDENCY_H
#define LAMQ_EXPERT_RESIDENCY_H
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

// Model adapters supply the actual archive key to layer map and slot strides.
// A static slot is filled on first use. Dynamic slots serve every other key.
typedef struct {
    uint32_t *offset;  // layer -> first slot, plus end sentinel
    uint32_t *fixed;   // layer -> number of protected leading slots
    uint32_t *slot;    // key -> absolute slot, UINT32_MAX for dynamic
    size_t bytes;
} lamq_residency;

static inline void lamq_residency_free(lamq_residency *p) {
    free(p->offset); free(p->fixed); free(p->slot);
    memset(p,0,sizeof(*p));
}

// Parse bounded decimal fields without scanf integer wraparound.
static inline int lamq_read_u32(FILE *f,uint32_t *out) {
    char word[32];
    if(fscanf(f,"%31s",word)!=1 || strlen(word)>10)return 0;
    uint64_t v=0;
    for(const char *s=word;*s;s++){
        if(*s<'0'||*s>'9')return 0;
        v=v*10+(*s-'0');
    }
    if(v>UINT32_MAX)return 0;
    *out=(uint32_t)v;
    return 1;
}

static inline int lamq_residency_load(lamq_residency *out,const char *path,
    const char *identity,uint32_t layers,uint32_t keys,const uint32_t *layer,
    const size_t *stride,uint32_t reserve,size_t budget) {
    if(!out || !path || !identity || !layers || !keys || !layer || !stride ||
       !reserve || (uint64_t)layers*reserve+keys>UINT32_MAX)return 0;
    FILE *f=fopen(path,"rb");
    if(!f)return 0;
    lamq_residency p={NULL,NULL,NULL,0};
    char magic[32],id[65],extra;
    uint32_t l,k,n,r;
    int ok=0;
    if(fscanf(f,"%31s %64s",magic,id)!=2 || strcmp(magic,"LAMQ-PINS-1") ||
       strcmp(id,identity) || !lamq_read_u32(f,&l) || l!=layers ||
       !lamq_read_u32(f,&k) || k!=keys || !lamq_read_u32(f,&r) || r!=reserve ||
       !lamq_read_u32(f,&n) || n>keys)goto done;
    p.offset=(uint32_t*)calloc((size_t)layers+1,sizeof(uint32_t));
    p.fixed=(uint32_t*)calloc(layers,sizeof(uint32_t));
    p.slot=(uint32_t*)calloc(keys,sizeof(uint32_t));
    if(!p.offset || !p.fixed || !p.slot)goto done;
    for(uint32_t i=0;i<keys;i++)p.slot[i]=UINT32_MAX;
    for(uint32_t i=0;i<n;i++){
        uint32_t key;
        if(!lamq_read_u32(f,&key) || key>=keys || layer[key]>=layers ||
           p.slot[key]!=UINT32_MAX)goto done;
        p.slot[key]=p.fixed[layer[key]]++;
    }
    if(fscanf(f," %c",&extra)!=EOF || ferror(f))goto done;
    for(uint32_t i=0;i<layers;i++){
        uint32_t count=reserve+p.fixed[i];
        if(!stride[i] || count>(budget-p.bytes)/stride[i])goto done;
        p.bytes+=count*stride[i];
        p.offset[i+1]=p.offset[i]+count;
    }
    for(uint32_t i=0;i<keys;i++)if(p.slot[i]!=UINT32_MAX)p.slot[i]+=p.offset[layer[i]];
    *out=p; ok=1;
done:
    if(!ok)lamq_residency_free(&p);
    fclose(f);
    return ok;
}
#endif
