#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include "native_qwen4_aux.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct native_qwen4_aux { __strong id<MTLBuffer> data[7]; };
static const struct { off_t off; unsigned bytes; const char *sha; } parts[]={
    {118952,16384,"f90b5e282032249564d8cc3da9da4636336facef7b6503bb6a834c7c8293bbf4"},
    {135336,4194304,"f44ff7b7a0e7790ec4c6faa4db0dc2e823b09f3aa3247e46e5e7a2b8a7e34392"},
    {4329640,4194304,"0a9cb5d8e85a890f9b17913ea251b03308cc68ae30d624745686face0887b949"},
    {11613096,65536,"340bc9713a0a7b8e2f59faffe7ef807b99eb292f1b1f87278bf0fe36c41a6d4c"},
    {11678632,16384,"6fccfede0e3d163e26c30b0a2ba1b8ca087c1e5d0a19cfec029183f02b1028b5"},
    {11695016,16384,"2bcb60914d0172bc82a6a18a6c8a0fea76dd779c9995e5fc1f27deb47645b6dc"},
    {11711400,16384,"bf659ae5676a5787b31ff5800c1e610b2816e15dff339aff115be85b5e7af213"}
};
static int load(int fd,void *dst,unsigned size,off_t off,const char *sha) {
    if (!dst) return 0;
    for (unsigned i=0;i<size;) {
        ssize_t got=pread(fd,(char *)dst+i,size-i,off+i);
        if (got<0 && errno==EINTR) continue;
        if (got<=0) return 0;
        i+=(unsigned)got;
    }
    unsigned char digest[32];
    const char *hex="0123456789abcdef";
    CC_SHA256(dst,size,digest);
    for (unsigned i=0;i<32;i++)
        if (hex[digest[i]>>4]!=sha[2*i] || hex[digest[i]&15]!=sha[2*i+1]) return 0;
    return 1;
}
native_qwen4_aux *native_qwen4_aux_create(void *device,const char *root,size_t budget) {
    @autoreleasepool {
        id<MTLDevice> d=(__bridge id<MTLDevice>)device;
        if (!d || !root || !*root || budget<NATIVE_QWEN4_AUX_BYTES || d.maxBufferLength<4194304)
            return NULL;
        NSString *path=[[NSString stringWithUTF8String:root] stringByAppendingPathComponent:@"steering.safetensors"];
        if (!path) return NULL;
        int fd=open(path.fileSystemRepresentation,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        if (fd<0) return NULL;
        struct stat st;
        uint64_t n=0;
        NSMutableData *h=[NSMutableData dataWithLength:118664];
        int ok=!fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size==205792680 &&
               pread(fd,&n,sizeof(n),0)==sizeof(n) && n==h.length &&
               load(fd,h.mutableBytes,118664,8,"95d35844ddfa282cdc4c5d65913ff25317ccdca66117ec733f8f53ebb22f28cc");
        native_qwen4_aux *s=ok?calloc(1,sizeof(*s)):NULL;
        for (unsigned i=0;s && i<7;i++) {
            s->data[i]=[d newBufferWithLength:parts[i].bytes
                options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
            if (!load(fd,s->data[i].contents,parts[i].bytes,parts[i].off,parts[i].sha)) {
                native_qwen4_aux_destroy(s);
                s=NULL;
            }
        }
        close(fd);
        return s;
    }
}
int native_qwen4_aux_bind(const native_qwen4_aux *s,native_qwen4_tail *t,
                          native_qwen4_ple_conv_weights *p) {
    if (!s || !t || !p) return 0;
    t->norm_weight=(__bridge void *)s->data[0];
    t->down_weight=(__bridge void *)s->data[1];
    t->up_weight=(__bridge void *)s->data[2];
    p->conv1d=(__bridge void *)s->data[3];
    p->norm_conv=(__bridge void *)s->data[4];
    p->norm_key=(__bridge void *)s->data[5];
    p->norm_query=(__bridge void *)s->data[6];
    return 1;
}
void native_qwen4_aux_destroy(native_qwen4_aux *s) {
    if (!s) return;
    for (unsigned i=0;i<7;i++) s->data[i]=nil;
    free(s);
}
