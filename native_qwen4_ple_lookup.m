#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include "native_qwen4_ple_lookup.h"

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

enum { Rows=160003584, Block=4096, Buckets=21, LutBytes=67528,
       IndexBytes=Rows+((Rows+Block-1)/Block)*Buckets*4 };
static const off_t tableBytes=6712925184LL;
// Pinned ple_ngram_meta.json order. Signs are stored in lexical key order.
static const struct { uint32_t count,bits,sign; } buckets[Buckets]={
    {256,4,0},{256,3,1},{512,4,12},{1024,4,14},{2048,3,15},
    {4096,6,16},{8192,6,17},{16384,6,18},{32768,2,19},{65536,2,20},
    {131072,2,2},{262144,3,3},{524288,3,4},{1048576,3,5},{2097152,3,6},
    {4194304,2,7},{8388608,3,8},{16777216,2,9},{33554432,2,10},
    {67108864,3,11},{25785856,2,13}
};
typedef struct {
    uint32_t codes[24];
    uint16_t scale,bits;
    uint32_t sign;
} PackedRow;
_Static_assert(sizeof(PackedRow)==104,"Metal row layout");

struct native_qwen4_ple_lookup {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLBuffer> tables;
    int index,table;
    off_t offsets[Buckets];
};

static int open_exact(int dir,const char *name,off_t bytes) {
    int fd=openat(dir,name,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if (fd<0) return -1;
    struct stat st;
    int rc=fstat(fd,&st) ? errno : 0;
    if (!rc && S_ISREG(st.st_mode) && st.st_size==bytes) return fd;
    close(fd);
    errno=rc ?: EINVAL;
    return -1;
}

static int read_at(int fd,void *dst,size_t bytes,off_t offset) {
    while (bytes) {
        ssize_t n=pread(fd,dst,bytes,offset);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return n ? errno : EIO;
        dst=(uint8_t *)dst+n;
        offset+=n;
        bytes-=n;
    }
    return 0;
}

static int verified(int dir,const char *name,void *dst,size_t n,const char *sha) {
    int fd=open_exact(dir,name,n);
    if (fd<0) return errno;
    int rc=read_at(fd,dst,n,0);
    close(fd);
    if (rc) return rc;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(dst,(CC_LONG)n,digest);
    char hex[2*sizeof(digest)+1];
    for (unsigned i=0;i<sizeof(digest);i++) snprintf(hex+2*i,3,"%02x",digest[i]);
    return strcmp(hex,sha) ? EINVAL : 0;
}

static int load(native_qwen4_ple_lookup *s,int dir) {
    char meta[2918];
    int rc=verified(dir,"ple_ngram_meta.json",meta,sizeof(meta),
        "f3589c978831835eae6fadf2e23faa8baf90b4dc701be06f36b492d454fb69b5");
    if (rc) return rc;
    off_t offset=0;
    for (unsigned i=0;i<Buckets;i++) {
        s->offsets[i]=offset;
        offset+=(off_t)buckets[i].count*(16*buckets[i].bits+2);
    }
    if (offset!=tableBytes) return EINVAL;
    s->index=open_exact(dir,"ple_ngram_index.bin",IndexBytes);
    if (s->index<0) return errno;
    s->table=open_exact(dir,"ple_ngram.bin",tableBytes);
    if (s->table<0) return errno;
    id<MTLDevice> dev=s->pipeline.device;
    s->tables=[dev newBufferWithLength:NATIVE_QWEN4_PLE_LOOKUP_BYTES
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    uint8_t *dst=s->tables.contents;
    if (!dst || s->tables.device!=dev || s->tables.length!=NATIVE_QWEN4_PLE_LOOKUP_BYTES ||
        s->tables.storageMode!=MTLStorageModeShared ||
        s->tables.hazardTrackingMode!=MTLHazardTrackingModeTracked) return ENOMEM;
    rc=verified(dir,"luts.safetensors",dst,LutBytes,
        "5b8d2e822e8591983aa987b8727449f2824f452ccec63f72b72d153bc77996e1");
    if (rc) return rc;
    return verified(dir,"ple_ngram_meta.safetensors",dst+LutBytes,4080,
        "f23be2bee90eb5490794b77211a2e32f61300c9cb151b52c98a74975af04b926");
}

void native_qwen4_ple_lookup_destroy(native_qwen4_ple_lookup *s) {
    if (!s) return;
    if (s->index>=0) close(s->index);
    if (s->table>=0) close(s->table);
    s->tables=nil;
    s->pipeline=nil;
    free(s);
}

native_qwen4_ple_lookup *native_qwen4_ple_lookup_create(void *device,const char *root,
    size_t budget,const char *source,char *error,size_t error_bytes) {
    @autoreleasepool {
        if (!device || !root || !*root || !source || !*source) { errno=EINVAL; return NULL; }
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        if (budget<NATIVE_QWEN4_PLE_LOOKUP_BYTES || dev.maxBufferLength<NATIVE_QWEN4_PLE_LOOKUP_BYTES) {
            errno=EFBIG;
            return NULL;
        }
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length) { errno=EINVAL; return NULL; }
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
        else { errno=ENOTSUP; return NULL; }
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *failure=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&failure];
        id<MTLFunction> fn=[lib newFunctionWithName:@"qwen4_ple_lookup"];
        id<MTLComputePipelineState> pipeline=fn ?
            [dev newComputePipelineStateWithFunction:fn error:&failure] : nil;
        if (pipeline.device!=dev || pipeline.maxTotalThreadsPerThreadgroup<64) {
            if (error && error_bytes) snprintf(error,error_bytes,"%s",
                failure.localizedDescription.UTF8String ?: "unsupported PLE pipeline");
            errno=ENOTSUP;
            return NULL;
        }
        native_qwen4_ple_lookup *s=calloc(1,sizeof(*s));
        if (!s) return NULL;
        s->pipeline=pipeline;
        s->index=s->table=-1;
        int dir=open(root,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
        int rc=dir<0 ? errno : load(s,dir);
        if (dir>=0) close(dir);
        if (!rc) return s;
        if (error && error_bytes) snprintf(error,error_bytes,"Qwen4 PLE: %s",strerror(rc));
        native_qwen4_ple_lookup_destroy(s);
        errno=rc;
        return NULL;
    }
}

static int stage(native_qwen4_ple_lookup *s,uint32_t row,PackedRow *dst) {
    if (row>=Rows) return EINVAL;
    uint8_t labels[Block];
    uint32_t block=row/Block,pos=row%Block;
    int rc=read_at(s->index,labels,pos+1,block*Block);
    if (rc) return rc;
    uint32_t b=labels[pos],prefix;
    if (b>=Buckets) return EINVAL;
    rc=read_at(s->index,&prefix,4,Rows+4*(block*Buckets+b));
    if (rc) return rc;
    uint32_t rank=0;
    for (unsigned j=0;j<pos;j++) rank+=labels[j]==b;
    if (prefix>=buckets[b].count || rank>=buckets[b].count-prefix) return EINVAL;
    uint32_t bytes=16*buckets[b].bits;
    off_t offset=s->offsets[b]+(off_t)(prefix+rank)*(bytes+2);
    uint8_t raw[98];
    rc=read_at(s->table,raw,bytes+2,offset);
    if (rc) return rc;
    memcpy(dst->codes,raw,bytes);
    memcpy(&dst->scale,raw+bytes,2);
    dst->bits=buckets[b].bits;
    dst->sign=buckets[b].sign;
    return 0;
}

int native_qwen4_ple_lookup_encode(native_qwen4_ple_lookup *s,void *command,
    const uint32_t ids[16],void *output) {
    if (!s || !command || !ids || !output) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLBuffer> out=(__bridge id<MTLBuffer>)output;
    id<MTLDevice> dev=s->pipeline.device;
    if (cb.device!=dev || cb.status!=MTLCommandBufferStatusNotEnqueued ||
        out.device!=dev || out.length<NATIVE_QWEN4_PLE_LOOKUP_OUTPUT_BYTES ||
        out.hazardTrackingMode!=MTLHazardTrackingModeTracked || out==s->tables ||
        (out.storageMode!=MTLStorageModePrivate &&
         (out.storageMode!=MTLStorageModeShared || !out.contents))) return 0;
    PackedRow rows[16]={0};
    for (unsigned i=0;i<16;i++) {
        int rc=stage(s,ids[i],&rows[i]);
        if (rc) { errno=rc; return 0; }
    }
    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:s->pipeline];
    [e setBytes:rows length:sizeof(rows) atIndex:0];
    [e setBuffer:s->tables offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [e endEncoding];
    return 1;
}
