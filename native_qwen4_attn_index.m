#import <Foundation/Foundation.h>
#include "native_qwen4_attn_index.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct native_qwen4_attn_index {
    int steering,luts;
    size_t count;
    native_qwen4_attn_layer layers[40];
};

// runtime_mlx/qwen4/model.py @ 0abf32d8: QKV,Z,out or Q,K,V,O.
enum { L5=NATIVE_QWEN4_SHARED_LM5, L6=NATIVE_QWEN4_SHARED_LM6, L8=NATIVE_QWEN4_SHARED_LM8,
       R3=NATIVE_QWEN4_SHARED_RTR3, R4=NATIVE_QWEN4_SHARED_RTR4 };
static const uint8_t layout[40][4]={
    {R3,R3,L6},{L5,R4,L6},{L5,R4,L6},{R4,L8,L8,L5},
    {L5,R4,L6},{L5,R4,L6},{L5,R4,L6},{R4,L8,L8,L6},
    {L5,R4,L6},{L5,R4,L6},{L5,L5,L6},{L5,L8,L8,L8},
    {L5,L6,L6},{L5,L5,L6},{L6,L6,L8},{L5,L8,L8,L6},
    {L8,L6,L6},{L8,L6,L6},{L8,L6,L6},{L6,L8,L8,L8},
    {L8,L6,L8},{L8,L5,L6},{L8,L6,L8},{L6,L8,L8,L8},
    {L8,L5,L8},{L8,L6,L8},{L5,L5,L8},{R4,L6,L8,L5},
    {R4,L5,L6},{L5,L6,L6},{R4,R4,R4},{R4,L8,L8,L6},
    {R4,R4,R4},{L5,L5,L6},{L5,R4,R4},{R4,L8,L8,R4},
    {L5,R4,R4},{L5,L6,L6},{L5,R4,L6},{R4,L8,L8,L6}
};
static NSString *const names[]={@"lm5",@"lm6",@"lm8",@"rtr3",@"rtr4"};
static const unsigned bits[]={5,6,8,3,4};

static BOOL read_at(int fd,uint8_t *p,size_t n,size_t offset) {
    while (n) {
        ssize_t got=pread(fd,p,n,offset);
        if (got<0 && errno==EINTR) continue;
        if (got<=0) return NO;
        n-=got; offset+=got; p+=got;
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
    // Detect duplicate keys before relying on Foundation's dictionary.
    size_t count=0;
    BOOL quoted=NO;
    for (size_t i=0;i<length;++i) {
        if (!p[i]) return nil;
        if (quoted && p[i]=='\\') ++i;
        else if (p[i]=='"') quoted=!quoted;
        else if (!quoted && p[i]==':') ++count;
    }
    id d=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    return [d isKindOfClass:NSDictionary.class] && count==members(d) ? d : nil;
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

static int open_file(int dir,NSString *name,size_t *bytes) {
    int fd=openat(dir,name.UTF8String,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if (fd<0) return -1;
    struct stat st;
    if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<=0) {
        close(fd);
        return -1;
    }
    *bytes=st.st_size;
    return fd;
}

typedef struct {
    NSDictionary *tensors;
    size_t base;
} Directory;

static int compare(const void *a,const void *b) {
    size_t x=((const native_qwen4_part *)a)->offset,y=((const native_qwen4_part *)b)->offset;
    return (x>y)-(x<y);
}

// Validate even unrelated spans so attention cannot alias another weight.
static BOOL directory(int dir,NSString *file,int *fd,Directory *d) {
    size_t size;
    *fd=open_file(dir,file,&size);
    uint64_t le;
    if (*fd<0 || size<8 || !read_at(*fd,(uint8_t *)&le,8,0)) return NO;
    size_t length=CFSwapInt64LittleToHost(le);
    if (length%8 || length>size-8) return NO;
    d->base=length+8;
    d->tensors=json(*fd,8,length);
    if (!d->tensors.count || d->tensors.count>4096) return NO;
    NSDictionary *widths=@{@"I8":@1,@"U8":@1,@"BF16":@2,@"F16":@2,@"I32":@4,@"F32":@4,@"I64":@8};
    native_qwen4_part spans[4096];
    size_t n=0,bytes=size-d->base;
    for (NSString *key in d->tensors) {
        NSDictionary *t=d->tensors[key];
        if (![t isKindOfClass:NSDictionary.class]) return NO;
        if ([key isEqual:@"__metadata__"]) {
            for (id k in t) if (![t[k] isKindOfClass:NSString.class]) return NO;
            continue;
        }
        NSArray *shape=t[@"shape"],*range=t[@"data_offsets"];
        if (t.count!=3 || ![t[@"dtype"] isKindOfClass:NSString.class] ||
            ![shape isKindOfClass:NSArray.class] || shape.count>8 ||
            ![range isKindOfClass:NSArray.class] || range.count!=2) return NO;
        size_t width=[widths[t[@"dtype"]] unsignedIntegerValue],start,end;
        if (!width || !integer(range[0],bytes,&start) || !integer(range[1],bytes,&end) ||
            start>=end || start%width) return NO;
        for (id dim in shape) {
            size_t v;
            if (!integer(dim,bytes/width,&v) || !v) return NO;
            width*=v;
        }
        if (end-start!=width) return NO;
        spans[n++]=(native_qwen4_part){start,width};
    }
    qsort(spans,n,sizeof(*spans),compare);
    size_t cursor=0;
    for (size_t i=0;i<n;++i) {
        if (spans[i].offset!=cursor) return NO;
        cursor+=spans[i].bytes;
    }
    return cursor==bytes;
}

static BOOL part(const Directory *d,NSString *key,NSString *type,NSArray *shape,native_qwen4_part *p) {
    NSDictionary *t=d->tensors[key];
    if (![t[@"dtype"] isEqual:type] || ![t[@"shape"] isEqual:shape]) return NO;
    NSArray *r=t[@"data_offsets"];
    size_t start=[r[0] unsignedLongLongValue];
    *p=(native_qwen4_part){d->base+start,[r[1] unsignedLongLongValue]-start};
    return YES;
}

static BOOL projection(unsigned i,unsigned j,NSDictionary *info,NSString *sub,
                       const Directory *packed,const Directory *steering,const Directory *luts,
                       native_qwen4_attn_projection *p) {
    BOOL full=i%4==3,output=j==(full?3:2),lora=full || j!=0;
    unsigned f=layout[i][j],m=output?2048:!j?8192:full?512:4096,n=output?4096:2048;
    NSArray *shape=info[@"shape"];
    size_t rows,cols,rank;
    if (info.count!=(lora?4:3) || ![info[@"fmt"] isEqual:names[f]] ||
        ![shape isKindOfClass:NSArray.class] || shape.count!=2 ||
        !integer(shape[0],m,&rows) || rows!=m || !integer(shape[1],n,&cols) || cols!=n ||
        info[@"out_rot"]!=(__bridge id)kCFBooleanFalse) return NO;
    p->format=f; p->m=m; p->n=n;
    if (lora) {
        NSString *key=[NSString stringWithFormat:@"lora.%u.%@.",i,sub];
        if (!integer(info[@"lora_rank"],16,&rank) || rank!=16 ||
            !part(steering,[key stringByAppendingString:@"A"],@"F16",@[@16,@(n)],&p->lora_a) ||
            !part(steering,[key stringByAppendingString:@"B"],@"F16",@[@(m),@16],&p->lora_b)) return NO;
        p->lora_rank=rank;
    }
    NSString *prefix=[NSString stringWithFormat:@"lin.%@.",sub];
    BOOL words=f==L5 || f==R3 || f==R4;
    if (!part(packed,[prefix stringByAppendingString:@"codes"],words?@"I32":@"U8",
              @[@(m),@(n*bits[f]/(words?32:8))],&p->codes)) return NO;
    return part(packed,[prefix stringByAppendingString:@"scales"],@"F16",@[@(m)],&p->scales) &&
           part(packed,[prefix stringByAppendingString:@"s_in"],@"I8",@[@(n)],&p->s_in) &&
           part(luts,names[f],@"F32",@[@((f==R3 || f==R4)?4096:1u<<bits[f])],&p->lut);
}

static BOOL load(int dir,unsigned i,const Directory *steering,const Directory *luts,
                  native_qwen4_attn_layer *l) {
    size_t size,idx;
    int fd=open_file(dir,[NSString stringWithFormat:@"layer_%02u_meta.json",i],&size);
    if (fd<0) return NO;
    NSDictionary *meta=json(fd,0,size);
    close(fd);
    NSDictionary *linears=meta[@"linears"];
    if (!integer(meta[@"layer_idx"],39,&idx) || idx!=i || meta[@"is_split"]!=(__bridge id)kCFBooleanTrue ||
        ![linears isKindOfClass:NSDictionary.class]) return NO;
    Directory packed={0};
    if (!directory(dir,[NSString stringWithFormat:@"layer_%02u_packed.safetensors",i],&l->fd,&packed))
        return NO;
    l->full_attention=i%4==3;
    native_qwen4_attn_projection *linear[]={&l->in_proj_qkv,&l->in_proj_z,&l->out_proj};
    native_qwen4_attn_projection *full[]={&l->q_proj,&l->k_proj,&l->v_proj,&l->o_proj};
    native_qwen4_attn_projection **out=l->full_attention?full:linear;
    NSArray *subs=l->full_attention?
        @[@"self_attn.q_proj",@"self_attn.k_proj",@"self_attn.v_proj",@"self_attn.o_proj"]:
        @[@"linear_attn.in_proj_qkv",@"linear_attn.in_proj_z",@"linear_attn.out_proj"];
    for (unsigned j=0;j<subs.count;++j) {
        NSDictionary *info=linears[subs[j]];
        if (![info isKindOfClass:NSDictionary.class] ||
            !projection(i,j,info,subs[j],&packed,steering,luts,out[j])) return NO;
    }
    // Reject extra projection tensors, including overrides and output signs.
    unsigned tensors=0,aux=0;
    for (NSString *k in linears)
        if (([k hasPrefix:@"linear_attn."] || [k hasPrefix:@"self_attn."]) && ![subs containsObject:k]) return NO;
    for (NSString *k in packed.tensors)
        tensors+=[k hasPrefix:@"lin.linear_attn."] || [k hasPrefix:@"lin.self_attn."];
    NSString *a=[NSString stringWithFormat:@".%u.linear_attn.",i];
    NSString *b=[NSString stringWithFormat:@".%u.self_attn.",i];
    for (NSString *k in steering->tensors)
        if (![k hasPrefix:@"model.language_model.layers."]) aux+=[k containsString:a] || [k containsString:b];
    if (tensors!=3*subs.count || aux!=(l->full_attention?8:4)) return NO;
    if (!l->full_attention) return YES;
    NSString *p=[@"model.language_model.layers" stringByAppendingString:b];
    return part(steering,[p stringByAppendingString:@"q_norm.weight"],@"BF16",@[@256],&l->q_norm) &&
           part(steering,[p stringByAppendingString:@"k_norm.weight"],@"BF16",@[@256],&l->k_norm) &&
           part(steering,[p stringByAppendingString:@"indexer.index_qk_proj.weight"],@"BF16",@[@640,@2048],&l->idx_qk_w) &&
           part(steering,[p stringByAppendingString:@"indexer.q_layernorm.weight"],@"BF16",@[@128],&l->idx_q_norm) &&
           part(steering,[p stringByAppendingString:@"indexer.k_layernorm.weight"],@"BF16",@[@128],&l->idx_k_norm);
}

native_qwen4_attn_index *native_qwen4_attn_index_open(const char *root,size_t layers) {
    if (!root || !layers || layers>40) return NULL;
    int dir=open(root,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    if (dir<0) return NULL;
    native_qwen4_attn_index *s=calloc(1,sizeof(*s));
    if (s) @autoreleasepool {
        s->steering=s->luts=-1;
        Directory steering={0},luts={0};
        BOOL ok=directory(dir,@"steering.safetensors",&s->steering,&steering) &&
                directory(dir,@"luts.safetensors",&s->luts,&luts);
        for (unsigned i=0;ok && i<layers;++i) @autoreleasepool {
            native_qwen4_attn_layer *l=&s->layers[s->count++];
            l->fd=-1; l->steering_fd=s->steering; l->luts_fd=s->luts;
            ok=load(dir,i,&steering,&luts,l);
        }
        if (!ok) {
            native_qwen4_attn_index_destroy(s);
            s=NULL;
        }
    }
    close(dir);
    return s;
}

const native_qwen4_attn_layer *native_qwen4_attn_index_layer(
    const native_qwen4_attn_index *s,uint32_t layer) {
    return s && layer<s->count ? &s->layers[layer] : NULL;
}

void native_qwen4_attn_index_destroy(native_qwen4_attn_index *s) {
    if (!s) return;
    for (size_t i=0;i<s->count;++i) if (s->layers[i].fd>=0) close(s->layers[i].fd);
    if (s->steering>=0) close(s->steering);
    if (s->luts>=0) close(s->luts);
    free(s);
}
