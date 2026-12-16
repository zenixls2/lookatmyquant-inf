#import <Foundation/Foundation.h>
#include "native_qwen4_hot_index.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct native_qwen4_hot_index {
    size_t count;
    native_qwen4_hot_layer layers[40];
};

static BOOL read_at(int fd,void *dst,size_t bytes,off_t offset) {
    for (size_t i=0;i<bytes;) {
        ssize_t n=pread(fd,(uint8_t *)dst+i,bytes-i,offset+i);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return NO;
        i+=(size_t)n;
    }
    return YES;
}

static size_t members(id obj) {
    size_t n=0;
    if ([obj isKindOfClass:NSDictionary.class]) {
        for (id key in obj) n+=1+members(obj[key]);
    } else if ([obj isKindOfClass:NSArray.class]) {
        for (id child in obj) n+=members(child);
    }
    return n;
}

static NSDictionary *json(int fd,size_t offset,size_t length) {
    if (!length || length>8*1024*1024) return nil;
    NSMutableData *data=[NSMutableData dataWithLength:length];
    uint8_t *p=data.mutableBytes;
    if (!read_at(fd,p,length,offset) || (offset && *p!='{')) return nil;
    // Count unquoted colons before Foundation collapses duplicate keys.
    size_t count=0;
    BOOL quoted=NO;
    for (size_t i=0;i<length;++i) {
        if (!p[i]) return nil;
        if (quoted && p[i]=='\\') ++i;
        else if (p[i]=='"') quoted=!quoted;
        else if (!quoted && p[i]==':') ++count;
    }
    id root=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    return [root isKindOfClass:NSDictionary.class] && count==members(root) ? root : nil;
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

static int compare(const void *a,const void *b) {
    size_t x=((const native_qwen4_part *)a)->offset,y=((const native_qwen4_part *)b)->offset;
    return (x>y)-(x<y);
}

// Validate the whole directory, including tensors outside the expert set:
// no overlaps, holes, trailing bytes or wrapped dimension products.
static BOOL directory(NSDictionary *h,size_t bytes) {
    if (!h.count || h.count>4096) return NO;
    native_qwen4_part spans[4096];
    size_t n=0;
    for (NSString *name in h) {
        NSDictionary *t=h[name];
        if (![t isKindOfClass:NSDictionary.class]) return NO;
        if ([name isEqual:@"__metadata__"]) {
            for (id key in t) if (![t[key] isKindOfClass:NSString.class]) return NO;
            continue;
        }
        NSArray *shape=t[@"shape"], *range=t[@"data_offsets"];
        id dtype=t[@"dtype"];
        size_t width=([dtype isEqual:@"U8"] || [dtype isEqual:@"I8"]) ? 1 :
            [dtype isEqual:@"F16"] ? 2 :
            ([dtype isEqual:@"I32"] || [dtype isEqual:@"F32"]) ? 4 : 0;
        size_t start,end;
        if (t.count!=3 || !width || ![shape isKindOfClass:NSArray.class] || shape.count>8 ||
            ![range isKindOfClass:NSArray.class] || range.count!=2 ||
            !integer(range[0],bytes,&start) || !integer(range[1],bytes,&end) ||
            start>=end || start%width) return NO;
        size_t size=width;
        for (id dim in shape) {
            size_t d;
            if (!integer(dim,bytes/size,&d) || !d) return NO;
            size*=d;
        }
        if (size!=end-start) return NO;
        spans[n++]=(native_qwen4_part){start,size};
    }
    qsort(spans,n,sizeof(*spans),compare);
    size_t cursor=0;
    for (size_t i=0;i<n;++i) {
        if (spans[i].offset!=cursor) return NO;
        cursor+=spans[i].bytes;
    }
    return cursor==bytes;
}

static BOOL take(NSMutableDictionary *h,size_t base,NSString *name,NSString *dtype,
                 NSArray *shape,native_qwen4_part *out) {
    NSDictionary *t=h[name];
    if (![t[@"dtype"] isEqual:dtype] || ![t[@"shape"] isEqual:shape]) return NO;
    NSArray *r=t[@"data_offsets"];
    size_t start=[r[0] unsignedLongLongValue];
    *out=(native_qwen4_part){base+start,[r[1] unsignedLongLongValue]-start};
    [h removeObjectForKey:name];
    return YES;
}

static BOOL side(NSMutableDictionary *h,NSDictionary *formats,native_qwen4_hot_layer *l,
                 BOOL dn) {
    if (![formats isKindOfClass:NSDictionary.class]) return NO;
    native_qwen4_hot_side *s=dn ? &l->dn : &l->gu;
    NSString *prefix=dn ? @"exp.dn." : @"exp.gu.";
    size_t base=l->data_offset,rows=dn ? 2048 : 1024,total=0,found=0;
    if (!take(h,base,[prefix stringByAppendingString:@"fmt"],@"U8",@[@256],&s->fmt) ||
        !take(h,base,[prefix stringByAppendingString:@"hot_slot"],@"I32",@[@256],&s->hot_slot))
        return NO;
    for (unsigned bits=2;bits<=(dn?4u:3u);++bits) {
        NSString *fmt=[NSString stringWithFormat:@"rtr%u",bits];
        NSDictionary *info=formats[fmt];
        if (!info) continue;
        size_t count;
        if (![info isKindOfClass:NSDictionary.class] ||
            !integer(info[@"count"],l->count-total,&count) || !count) return NO;
        ++found;
        total+=count;
        native_qwen4_hot_format *f=&s->formats[bits-2];
        f->count=(uint32_t)count;
        f->codec_id=bits-1;
        f->kernel_id=bits+2;
        native_qwen4_packed_projection *w=&f->weights;
        w->rtr_bits=bits;
        NSString *p=[NSString stringWithFormat:@"%@%@.",prefix,fmt];
        if (!take(h,base,[p stringByAppendingString:@"eids"],@"I32",@[@(count)],&f->eids) ||
            !take(h,base,[p stringByAppendingString:@"codes"],@"I32",
                  @[@(count),@(rows),@(bits*(dn?16:64))],&w->codes) ||
            !take(h,base,[p stringByAppendingString:@"scales"],@"F16",
                  @[@(count),@(rows)],&w->scales) ||
            !take(h,base,[p stringByAppendingString:@"s_out_bits"],@"U8",
                  @[@(count),@(rows/8)],&w->s_out_bits) ||
            (dn && !take(h,base,[p stringByAppendingString:@"s_in_bits"],@"U8",
                         @[@(count),@64],&w->s_in_bits))) return NO;
    }
    return found==formats.count && total==l->count;
}

static int open_file(int dir,NSString *name,size_t *bytes) {
    int fd=openat(dir,name.UTF8String,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if (fd<0) return -1;
    struct stat st;
    if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<=0) {
        close(fd);
        return -1;
    }
    *bytes=(size_t)st.st_size;
    return fd;
}

static BOOL load(int dir,unsigned layer,const native_qwen4_index *cold,native_qwen4_hot_layer *l) {
    size_t size;
    int fd=open_file(dir,[NSString stringWithFormat:@"layer_%02u_meta.json",layer],&size);
    if (fd<0) return NO;
    NSDictionary *e=json(fd,0,size)[@"experts"];
    close(fd);
    if (![e isKindOfClass:NSDictionary.class] ||
        !native_qwen4_index_rotation_masks(cold,layer,&l->gu.disabled,&l->dn.disabled)) return NO;
    for (unsigned i=0;i<256;++i) {
        native_qwen4_expert entry;
        l->hot[i]=!native_qwen4_index_lookup(cold,layer,i,&entry);
        l->count+=l->hot[i];
    }
    if (![e[@"hot_count"] isEqual:@(l->count)]) return NO;
    l->fd=open_file(dir,[NSString stringWithFormat:@"layer_%02u_packed.safetensors",layer],
                    &l->file_bytes);
    uint64_t le;
    if (l->fd<0 || l->file_bytes<8 || !read_at(l->fd,&le,8,0)) return NO;
    uint64_t length=CFSwapInt64LittleToHost(le);
    if (length%8 || length>l->file_bytes-8) return NO;
    l->data_offset=8+length;
    NSMutableDictionary *h=[json(l->fd,8,length) mutableCopy];
    if (!directory(h,l->file_bytes-l->data_offset) ||
        !take(h,l->data_offset,@"exp.gu.s_in",@"I8",@[@2048],&l->gu_s_in) ||
        !side(h,e[@"gu_formats"],l,NO) || !side(h,e[@"dn_formats"],l,YES)) return NO;
    for (NSString *key in h) if ([key hasPrefix:@"exp."]) return NO;
    return YES;
}

native_qwen4_hot_index *native_qwen4_hot_index_open(const char *root,size_t layers) {
    // Existing index validates the complete cold partition via JSON + fstat only.
    native_qwen4_index *cold=native_qwen4_index_open(root,layers);
    if (!cold) return NULL;
    int dir=open(root,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    native_qwen4_hot_index *s=dir<0 ? NULL : calloc(1,sizeof(*s));
    if (s) {
        for (unsigned i=0;i<layers;++i) @autoreleasepool {
            s->layers[i].fd=-1;
            ++s->count;
            if (!load(dir,i,cold,&s->layers[i])) {
                native_qwen4_hot_index_destroy(s);
                s=NULL;
                break;
            }
        }
    }
    if (dir>=0) close(dir);
    native_qwen4_index_destroy(cold);
    return s;
}

const native_qwen4_hot_layer *native_qwen4_hot_index_layer(
    const native_qwen4_hot_index *s,uint32_t layer) {
    return s && layer<s->count ? &s->layers[layer] : NULL;
}

static native_qwen4_part slice(native_qwen4_part p,size_t count,size_t slot) {
    p.bytes/=count;
    p.offset+=slot*p.bytes;
    return p;
}

int native_qwen4_hot_index_slot(const native_qwen4_hot_index *s,uint32_t layer,
    unsigned dn,unsigned bits,uint32_t slot,native_qwen4_packed_projection *weights,
    native_qwen4_part *eid) {
    const native_qwen4_hot_layer *l=native_qwen4_hot_index_layer(s,layer);
    if (!l || dn>1 || bits<2 || bits>4 || !weights || !eid) return 0;
    const native_qwen4_hot_format *f=&(dn ? &l->dn : &l->gu)->formats[bits-2];
    if (slot>=f->count) return 0;
    native_qwen4_packed_projection w=f->weights;
    w.codes=slice(w.codes,f->count,slot);
    w.scales=slice(w.scales,f->count,slot);
    w.s_in_bits=slice(w.s_in_bits,f->count,slot);
    w.s_out_bits=slice(w.s_out_bits,f->count,slot);
    *weights=w;
    *eid=slice(f->eids,f->count,slot);
    return 1;
}

void native_qwen4_hot_index_destroy(native_qwen4_hot_index *s) {
    if (!s) return;
    for (size_t i=0;i<s->count;++i) if (s->layers[i].fd>=0) close(s->layers[i].fd);
    free(s);
}
