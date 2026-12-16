#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_router_store.h"
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_router_store.m with -fobjc-arc"
#endif

enum { Layers=40, MaxEntries=4096 };
struct native_qwen4_router_store {
    __strong id<MTLBuffer> gates[Layers];
};

static int read_exact(int fd,void *dst,size_t size,off_t offset) {
    while (size) {
        ssize_t n=pread(fd,dst,size,offset);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return n ? errno : EIO;
        offset+=n;
        dst=(uint8_t *)dst+n;
        size-=(size_t)n;
    }
    return 0;
}

static BOOL integer(id v,size_t limit,size_t *out) {
    if (![v isKindOfClass:NSNumber.class] ||
        CFGetTypeID((__bridge CFTypeRef)v)!=CFNumberGetTypeID() ||
        CFNumberIsFloatType((__bridge CFNumberRef)v)) return NO;
    uint64_t n=[v unsignedLongLongValue];
    if (n>limit || ![v isEqualToNumber:@(n)]) return NO;
    *out=n;
    return YES;
}

typedef struct { size_t start,end; } span;
static int by_start(const void *a,const void *b) {
    size_t x=((const span *)a)->start,y=((const span *)b)->start;
    return (x>y)-(x<y);
}

static BOOL directory(NSData *data,size_t bytes,const char *mode,off_t offsets[Layers]) {
    NSString *prefix=[NSString stringWithFormat:@"split.routers.%s.",mode];
    // Like hot_index, reject duplicate keys before trusting decoded offsets.
    const uint8_t *p=data.bytes;
    if (*p!='{') return NO;
    size_t members=0;
    BOOL quoted=NO;
    for (size_t i=0;i<data.length;++i) {
        if (!p[i]) return NO;
        if (quoted && p[i]=='\\') ++i;
        else if (p[i]=='"') quoted=!quoted;
        else if (!quoted && p[i]==':') ++members;
    }
    NSDictionary *h=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    if (![h isKindOfClass:NSDictionary.class] || h.count>MaxEntries) return NO;
    NSDictionary *widths=@{@"BF16":@2,@"F16":@2,@"I64":@8,@"U8":@1,@"F32":@4};
    size_t count=0,selected=0,decoded=h.count;
    span spans[MaxEntries];
    for (NSString *name in h) {
        NSDictionary *t=h[name];
        if (![t isKindOfClass:NSDictionary.class]) return NO;
        decoded+=t.count;
        if ([name isEqual:@"__metadata__"]) {
            for (id key in t) if (![t[key] isKindOfClass:NSString.class]) return NO;
            continue;
        }
        NSArray *shape=t[@"shape"],*range=t[@"data_offsets"];
        NSString *dtype=t[@"dtype"];
        if (t.count!=3 || ![dtype isKindOfClass:NSString.class] ||
            ![shape isKindOfClass:NSArray.class] || shape.count>8 ||
            ![range isKindOfClass:NSArray.class] || range.count!=2) return NO;
        size_t width=[widths[dtype] unsignedIntegerValue],start,end;
        if (!width || !integer(range[0],bytes,&start) || !integer(range[1],bytes,&end) ||
            start>=end || start%width) return NO;
        size_t size=width;
        for (id dim in shape) {
            size_t d;
            if (!integer(dim,bytes/size,&d) || !d) return NO;
            size*=d;
        }
        if (size!=end-start) return NO;
        spans[count++]=(span){start,end};
        if ([name hasPrefix:prefix]) {
            if (![dtype isEqual:@"BF16"] || ![shape isEqual:@[@256,@2048]]) return NO;
            ++selected;
        }
    }
    if (members!=decoded || selected!=Layers) return NO;
    qsort(spans,count,sizeof(span),by_start);
    size_t cursor=0;
    for (size_t i=0;i<count;++i) {
        if (spans[i].start!=cursor) return NO;
        cursor=spans[i].end;
    }
    if (cursor!=bytes) return NO;
    for (unsigned i=0;i<Layers;++i) {
        NSString *name=[NSString stringWithFormat:@"%@layer_%02u",prefix,i];
        NSArray *range=h[name][@"data_offsets"];
        if (!range) return NO;
        // Both endpoints already bounded by st_size - header - 8.
        offsets[i]=(off_t)(8+data.length+[range[0] unsignedIntegerValue]);
    }
    return YES;
}

static int header(int fd,const char *mode,off_t offsets[Layers]) {
    struct stat st;
    if (fstat(fd,&st)) return errno;
    if (!S_ISREG(st.st_mode) || st.st_size<8) return EINVAL;
    uint64_t length;
    int rc=read_exact(fd,&length,8,0);
    if (rc) return rc;
    if (!length || length>(16u<<20) || length>(uint64_t)st.st_size-8) return EINVAL;
    NSMutableData *data=[NSMutableData dataWithLength:length];
    rc=read_exact(fd,data.mutableBytes,length,8);
    if (rc) return rc;
    return directory(data,st.st_size-8-length,mode,offsets) ? 0 : EINVAL;
}

static int load(const char *root,const char *mode,native_qwen4_router_store *s,id<MTLDevice> dev,uint64_t mask) {
    if (!root || !*root || !native_qwen4_router_mode_valid(mode)) return EINVAL;
    int dir=open(root,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (dir<0) return errno;
    int fd=openat(dir,"steering.safetensors",O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
    int rc=fd<0 ? errno : 0;
    close(dir);
    if (rc) return rc;
    off_t offsets[Layers];
    rc=header(fd,mode,offsets);
    for (unsigned i=0;!rc && i<Layers;++i) {
        if (!(mask & (UINT64_C(1)<<i))) continue;
        id<MTLBuffer> b=[dev newBufferWithLength:NATIVE_QWEN4_GATE_BYTES
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!b) { rc=ENOMEM; break; }
        if (b.device!=dev || b.length!=NATIVE_QWEN4_GATE_BYTES || !b.contents ||
            b.storageMode!=MTLStorageModeShared ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) { rc=EINVAL; break; }
        s->gates[i]=b;
        rc=read_exact(fd,b.contents,NATIVE_QWEN4_GATE_BYTES,offsets[i]);
    }
    close(fd);
    return rc;
}

int native_qwen4_router_store_check(const char *root) {
    return native_qwen4_router_store_check_mode(root,"stock");
}

int native_qwen4_router_store_check_mode(const char *root,const char *mode) {
    int rc;
    @autoreleasepool { rc=load(root,mode,NULL,nil,0); }
    if (rc) errno=rc;
    return !rc;
}

void native_qwen4_router_store_destroy(native_qwen4_router_store *s) {
    if (!s) return;
    for (unsigned i=0;i<Layers;++i) s->gates[i]=nil;
    free(s);
}

native_qwen4_router_store *native_qwen4_router_store_create(void *device,
    const char *root,uint64_t mask,size_t budget) {
    return native_qwen4_router_store_create_mode(device,root,"stock",mask,budget);
}

native_qwen4_router_store *native_qwen4_router_store_create_mode(void *device,
    const char *root,const char *mode,uint64_t mask,size_t budget) {
    if (!device || !mask || mask>>Layers || !native_qwen4_router_mode_valid(mode)) { errno=EINVAL; return NULL; }
    id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
    if ((size_t)__builtin_popcountll(mask)>budget/NATIVE_QWEN4_GATE_BYTES ||
        dev.maxBufferLength<NATIVE_QWEN4_GATE_BYTES) { errno=EFBIG; return NULL; }
    native_qwen4_router_store *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    int rc;
    @autoreleasepool { rc=load(root,mode,s,dev,mask); }
    if (rc) {
        native_qwen4_router_store_destroy(s);
        errno=rc;
        return NULL;
    }
    return s;
}

void *native_qwen4_router_store_layer(const native_qwen4_router_store *s,uint32_t layer) {
    return s && layer<Layers ? (__bridge void *)s->gates[layer] : NULL;
}
