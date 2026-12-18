// Adapter for the Qwen4 native split archive. Keep family geometry here,
// outside the portable compiler and plan loader.
#include "residency.h"
#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <inttypes.h>

static int q4_profile(const int *fds,size_t files,const native_qwen4_cold_record *records,
        size_t n,size_t banks[41],lamq_residency *p,FILE **trace){
    const char *path=getenv("LAMQ_EXPERT_PLAN");
    const char *capture=getenv("LAMQ_EXPERT_TRACE");
    if(!path && !capture)return 1;
    if((path && capture) || files!=80 || n!=10240)return 0;
    size_t stride[40];
    uint32_t layer[10240];
    for(unsigned i=0;i<40;i++)stride[i]=(banks[i+1]-banks[i])/Q4_VERIFY_SLOTS;
    // Local archive identity. Replacing or touching a file invalidates plans
    // even if dimensions are unchanged. This is not a content signature.
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    for(size_t i=0;i<files;i++){
        struct stat st;
        if(fstat(fds[i],&st))return 0;
        uint64_t meta[]={st.st_dev,st.st_ino,st.st_size,st.st_mtimespec.tv_sec,st.st_mtimespec.tv_nsec,
                         st.st_ctimespec.tv_sec,st.st_ctimespec.tv_nsec};
        CC_SHA256_Update(&ctx,meta,sizeof(meta));
    }
    for(unsigned i=0;i<n;i++){
        const native_qwen4_cold_record *r=records+i;
        layer[i]=r->file%40;
        uint64_t desc[]={r->file,r->offset,r->bytes};
        CC_SHA256_Update(&ctx,desc,sizeof(desc));
        CC_SHA256_Update(&ctx,r->part_offset,sizeof(r->part_offset));
        CC_SHA256_Update(&ctx,r->part_bytes,sizeof(r->part_bytes));
    }
    unsigned char digest[32]; char id[65];
    CC_SHA256_Final(digest,&ctx);
    for(unsigned i=0;i<32;i++)snprintf(id+2*i,3,"%02x",digest[i]);
    if(capture){
        if(!trace)return 1;
        FILE *f=fopen(capture,"wx");
        if(!f)return 0;
        fprintf(f,"LAMQ-ROUTES-1 %s 40 %zu %u\n",id,n,Q4_VERIFY_SLOTS);
        for(unsigned i=0;i<n;i++)fprintf(f,"%u %zu %zu\n",layer[i],records[i].bytes,stride[layer[i]]);
        *trace=f;
        return !ferror(f);
    }
    if(!lamq_residency_load(p,path,id,40,(uint32_t)n,layer,stride,Q4_VERIFY_SLOTS,Q4_PROFILE_LIMIT))return 0;
    for(unsigned l=0;l<40;l++)banks[l+1]=banks[l]+stride[l]*(p->offset[l+1]-p->offset[l]);
    return 1;
}
