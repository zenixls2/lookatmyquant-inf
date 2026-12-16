#import <Foundation/Foundation.h>
#include "native_qwen4_gdn_index.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct native_qwen4_gdn_index {
    int fd;
    native_qwen4_gdn_layer layers[40];
};

static BOOL read_at(int fd,uint8_t *p,size_t n,off_t offset) {
    while (n) {
        ssize_t got=pread(fd,p,n,offset);
        if (got<0 && errno==EINTR) continue;
        if (got<=0) return NO;
        n-=got; offset+=got; p+=got;
    }
    return YES;
}

static NSDictionary *header(int fd,size_t *base,size_t *bytes) {
    struct stat st;
    uint64_t le;
    if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<8 ||
        !read_at(fd,(uint8_t *)&le,8,0)) return nil;
    uint64_t n=CFSwapInt64LittleToHost(le);
    if (!n || n%8 || n>8*1024*1024 || n>(uint64_t)st.st_size-8) return nil;
    *base=8+n;
    *bytes=st.st_size-*base;
    NSMutableData *data=[NSMutableData dataWithLength:n];
    uint8_t *p=data.mutableBytes;
    if (!read_at(fd,p,n,8) || *p!='{') return nil;
    // Foundation collapses duplicate keys. Valid entries have exactly one
    // dictionary level beneath the root, including optional string metadata.
    size_t members=0;
    BOOL quoted=NO;
    for (size_t i=0;i<n;++i) {
        if (!p[i]) return nil;
        if (quoted && p[i]=='\\') ++i;
        else if (p[i]=='"') quoted=!quoted;
        else if (!quoted && p[i]==':') ++members;
    }
    NSDictionary *d=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    if (![d isKindOfClass:NSDictionary.class] || d.count>4096) return nil;
    size_t expected=d.count;
    for (NSDictionary *t in d.objectEnumerator) {
        if (![t isKindOfClass:NSDictionary.class]) return nil;
        expected+=t.count;
    }
    return members==expected ? d : nil;
}

static BOOL integer(id v,size_t max,size_t *out) {
    if (![v isKindOfClass:NSNumber.class] ||
        CFGetTypeID((__bridge CFTypeRef)v)!=CFNumberGetTypeID() ||
        CFNumberIsFloatType((__bridge CFNumberRef)v)) return NO;
    uint64_t n=[v unsignedLongLongValue];
    if (n>max || ![v isEqualToNumber:@(n)]) return NO;
    *out=n;
    return YES;
}

static int compare(const void *a,const void *b) {
    size_t x=((const native_qwen4_part *)a)->offset,y=((const native_qwen4_part *)b)->offset;
    return (x>y)-(x<y);
}

// Require complete, non-overlapping coverage, including unrelated weights.
static BOOL validate(NSDictionary *d,size_t bytes) {
    NSDictionary *widths=@{@"BF16":@2,@"F16":@2,@"I64":@8,@"U8":@1,@"F32":@4};
    native_qwen4_part spans[4096];
    size_t count=0,gdn=0;
    for (NSString *key in d) {
        NSDictionary *t=d[key];
        if ([key isEqual:@"__metadata__"]) {
            for (id value in t.objectEnumerator)
                if (![value isKindOfClass:NSString.class]) return NO;
            continue;
        }
        if ([key hasPrefix:@"model.language_model.layers."] &&
            [key containsString:@".linear_attn."]) ++gdn;
        NSArray *shape=t[@"shape"],*range=t[@"data_offsets"];
        if (t.count!=3 || ![t[@"dtype"] isKindOfClass:NSString.class] ||
            ![shape isKindOfClass:NSArray.class] || shape.count>8 ||
            ![range isKindOfClass:NSArray.class] || range.count!=2) return NO;
        size_t width=[widths[t[@"dtype"]] unsignedIntegerValue],start,end;
        if (!width || !integer(range[0],bytes,&start) || !integer(range[1],bytes,&end) ||
            start>=end || start%width) return NO;
        size_t length=width;
        for (id dim in shape) {
            size_t v;
            if (!integer(dim,bytes/length,&v) || !v) return NO;
            length*=v;
        }
        if (end-start!=length) return NO;
        spans[count++]=(native_qwen4_part){start,length};
    }
    if (gdn!=30*6) return NO;
    qsort(spans,count,sizeof(*spans),compare);
    size_t cursor=0;
    for (size_t i=0;i<count;++i) {
        if (spans[i].offset!=cursor) return NO;
        cursor+=spans[i].bytes;
    }
    return cursor==bytes;
}

static BOOL part(NSDictionary *d,size_t base,NSString *prefix,NSString *name,
                 NSArray *shape,native_qwen4_part *out) {
    NSDictionary *t=d[[prefix stringByAppendingString:name]];
    if (![t[@"dtype"] isEqual:@"BF16"] || ![t[@"shape"] isEqual:shape]) return NO;
    NSArray *range=t[@"data_offsets"];
    size_t start=[range[0] unsignedLongLongValue];
    *out=(native_qwen4_part){base+start,[range[1] unsignedLongLongValue]-start};
    return YES;
}

static BOOL populate(native_qwen4_gdn_index *index) {
    size_t base,bytes;
    NSDictionary *d=header(index->fd,&base,&bytes);
    if (!d || !validate(d,bytes)) return NO;
    // runtime_mlx/qwen4/model.py @ 0abf32d8, steering lookups only.
    for (unsigned i=0;i<40;++i) {
        if (i%4==3) continue;
        native_qwen4_gdn_layer *l=&index->layers[i];
        l->steering_fd=index->fd;
        NSString *p=[NSString stringWithFormat:@"model.language_model.layers.%u.linear_attn.",i];
        if (!part(d,base,p,@"in_proj_a.weight",@[@32,@2048],&l->in_proj_a) ||
            !part(d,base,p,@"in_proj_b.weight",@[@32,@2048],&l->in_proj_b) ||
            !part(d,base,p,@"conv1d.weight",@[@8192,@1,@4],&l->conv1d) ||
            !part(d,base,p,@"A_log",@[@32],&l->A_log) ||
            !part(d,base,p,@"dt_bias",@[@32],&l->dt_bias) ||
            !part(d,base,p,@"norm.weight",@[@128],&l->gdn_norm_w)) return NO;
    }
    return YES;
}

native_qwen4_gdn_index *native_qwen4_gdn_index_open(const char *root) {
    if (!root) return NULL;
    int dir=open(root,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (dir<0) return NULL;
    int fd=openat(dir,"steering.safetensors",O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
    close(dir);
    if (fd<0) return NULL;
    native_qwen4_gdn_index *index=calloc(1,sizeof(*index));
    if (!index) { close(fd); return NULL; }
    index->fd=fd;
    @autoreleasepool {
        if (populate(index)) return index;
    }
    native_qwen4_gdn_index_destroy(index);
    return NULL;
}

const native_qwen4_gdn_layer *native_qwen4_gdn_index_layer(
    const native_qwen4_gdn_index *index,uint32_t layer) {
    return index && layer<40 && layer%4!=3 ? &index->layers[layer] : NULL;
}

void native_qwen4_gdn_index_destroy(native_qwen4_gdn_index *index) {
    if (!index) return;
    close(index->fd);
    free(index);
}
