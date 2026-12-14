#import <Metal/Metal.h>
#include "native_qwen4_hc_project.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if !__has_feature(objc_arc)
#error "Compile with -fobjc-arc"
#endif

struct native_qwen4_hc_project {
    id<MTLComputePipelineState> rotate,dot;
};
typedef struct {
    unsigned fmt;
    id<MTLBuffer> codes,scales,signs,table,post;
} Matrix;
struct native_qwen4_hc_project_weights {
    native_qwen4_hc_project pipes;
    unsigned layer;
    Matrix down,up;
    id<MTLBuffer> norm,inject,rot;
};

native_qwen4_hc_project *native_qwen4_hc_project_create(void *device,
    const char *source,char *error,size_t error_bytes) {
    @autoreleasepool {
        if (!device || !source) return NULL;
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        NSString *text=[NSString stringWithUTF8String:source];
        if (!text.length || dev.maxThreadgroupMemoryLength<32768) return NULL;
        MTLCompileOptions *opts=[MTLCompileOptions new];
        if (@available(macOS 14.0,*)) opts.languageVersion=MTLLanguageVersion3_1;
        else return NULL;
        if (@available(macOS 15.0,*)) opts.mathMode=MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled=NO;
#pragma clang diagnostic pop
        }
        NSError *err=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:text options:opts error:&err];
        id<MTLComputePipelineState> pipes[2];
        for (unsigned i=0;i<2;i++) {
            id<MTLFunction> f=[lib newFunctionWithName:i ? @"qwen4_hc_project_dot" :
                                                          @"qwen4_hc_project_rotate"];
            id<MTLComputePipelineState> s=f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
            if (s.device!=dev || s.threadExecutionWidth!=32 ||
                s.maxTotalThreadsPerThreadgroup<(i ? 32 : 256)) {
                if (error && error_bytes) snprintf(error,error_bytes,"%s",
                    err.localizedDescription.UTF8String ?: "unsupported HC projection pipeline");
                return NULL;
            }
            pipes[i]=s;
        }
        native_qwen4_hc_project *p=calloc(1,sizeof(*p));
        if (p) { p->rotate=pipes[0]; p->dot=pipes[1]; }
        return p;
    }
}

void native_qwen4_hc_project_destroy(native_qwen4_hc_project *p) {
    if (p) { p->rotate=nil; p->dot=nil; free(p); }
}

void native_qwen4_hc_project_close(native_qwen4_hc_project_weights *w) {
    if (!w) return;
    *w=(native_qwen4_hc_project_weights){0};
    free(w);
}

// Only read the headers and selected packed ranges from the immutable files.
typedef struct {
    int fd;
    size_t base;
    NSDictionary *header;
} File;

static BOOL read_at(int fd,void *dst,size_t n,size_t off) {
    uint8_t *p=dst;
    while (n) {
        ssize_t k=pread(fd,p,n,off);
        if (k<0 && errno==EINTR) continue;
        if (k<=0) return NO;
        p+=k; off+=k; n-=k;
    }
    return YES;
}

static size_t keys(id x) {
    size_t n=0;
    if ([x isKindOfClass:NSDictionary.class]) {
        for (id k in x) n+=1+keys(x[k]);
    } else if ([x isKindOfClass:NSArray.class]) {
        for (id v in x) n+=keys(v);
    }
    return n;
}

static BOOL integer(id x,size_t max) {
    return [x isKindOfClass:NSNumber.class] &&
        CFGetTypeID((__bridge CFTypeRef)x)==CFNumberGetTypeID() &&
        !CFNumberIsFloatType((__bridge CFNumberRef)x) && [x unsignedLongLongValue]<=max;
}

static BOOL load(File *f,int dir,NSString *name,BOOL meta) {
    f->fd=openat(dir,name.UTF8String,O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_NOFOLLOW);
    struct stat st;
    if (f->fd<0 || fstat(f->fd,&st) || !S_ISREG(st.st_mode) || st.st_size<8) return NO;
    uint64_t len=st.st_size;
    if (!meta && (!read_at(f->fd,&len,8,0) || len%8 || len>(size_t)st.st_size-8)) return NO;
    if (!len || len>8*1024*1024) return NO;
    NSMutableData *data=[NSMutableData dataWithLength:len];
    uint8_t *p=data.mutableBytes;
    if (!read_at(f->fd,p,len,meta ? 0 : 8)) return NO;
    size_t count=0;
    BOOL quoted=NO;
    for (size_t i=0;i<len;i++) {
        if (!p[i]) return NO;
        if (quoted && p[i]=='\\') i++;
        else if (p[i]=='"') quoted=!quoted;
        else if (!quoted && p[i]==':') count++;
    }
    id h=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    if (![h isKindOfClass:NSDictionary.class] || keys(h)!=count) return NO;
    f->header=h;
    if (meta) return YES;
    f->base=len+8;
    size_t bytes=st.st_size-f->base;
    // Require a complete, non-overlapping partition of the payload.
    NSMutableDictionary *ends=[NSMutableDictionary dictionary];
    for (NSString *key in f->header) {
        if ([key isEqual:@"__metadata__"]) continue;
        id t=h[key];
        if (![t isKindOfClass:NSDictionary.class]) return NO;
        NSArray *a=t[@"data_offsets"];
        if (![a isKindOfClass:NSArray.class] || a.count!=2 || !integer(a[0],bytes) ||
            !integer(a[1],bytes) || [a[0] compare:a[1]]!=NSOrderedAscending || ends[a[0]]) return NO;
        ends[a[0]]=a[1];
    }
    NSNumber *pos=@0;
    for (size_t i=0;i<ends.count;i++) {
        pos=ends[pos];
        if (!pos) return NO;
    }
    return pos.unsignedLongLongValue==bytes;
}

static BOOL shape_ok(NSArray *shape,NSArray *want) {
    if (![shape isEqual:want]) return NO;
    for (id dim in shape) if (!integer(dim,8192)) return NO;
    return YES;
}

static id<MTLBuffer> tensor(id<MTLDevice> dev,const File *f,NSString *key,
                            NSString *type,NSArray *shape) {
    NSDictionary *t=f->header[key];
    if (![t[@"dtype"] isEqual:type] || !shape_ok(t[@"shape"],shape)) return nil;
    size_t n=[@{@"I8":@1,@"U8":@1,@"F16":@2,@"BF16":@2,@"I32":@4,@"F32":@4}[type] unsignedIntValue];
    for (NSNumber *d in shape) n*=d.unsignedIntValue;
    NSArray *a=t[@"data_offsets"];
    size_t off=[a[0] unsignedLongLongValue];
    if ([a[1] unsignedLongLongValue]-off!=n) return nil;
    id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b.contents || !read_at(f->fd,b.contents,n,f->base+off)) return nil;
    if ([type isEqual:@"I8"]) {
        const int8_t *s=b.contents;
        for (size_t i=0;i<n;i++) if (s[i]!=1 && s[i]!=-1) return nil;
    }
    return b;
}

static NSString *side_name(unsigned mlp) {
    return mlp ? @"mlp_hyper_connection" : @"attn_hyper_connection";
}

static size_t matrix_bytes(const File *meta,NSString *sub,BOOL up,unsigned *format) {
    unsigned n=up ? 256 : 8192,m=up ? 8192 : 256;
    id lines=meta->header[@"linears"];
    if (![lines isKindOfClass:NSDictionary.class]) return NO;
    id info=lines[sub];
    if (![info isKindOfClass:NSDictionary.class] || !shape_ok(info[@"shape"],@[@(m),@(n)]) ||
        ![info[@"out_rot"] isEqual:@NO]) return NO;
    NSString *fmt=info[@"fmt"];
    if (![fmt isKindOfClass:NSString.class]) return NO;
    NSNumber *tag=@{@"lm4":@4,@"lm5":@5,@"lm6":@6,@"lm8":@8,@"rtr4":@12,@"nvfp4r":@0}[fmt];
    if (!tag) return NO;
    *format=tag.unsignedIntValue;
    if (!*format) {
        if (!up || ![info[@"has_row_scale"] isEqual:@YES]) return 0;
        return m*n/2+16+m*n/16+4+2*m;
    }
    if (info[@"has_row_scale"] && ![info[@"has_row_scale"] isEqual:@NO]) return 0;
    unsigned bits=*format==12 ? 4 : *format;
    return m*n*bits/8+n+2*m+4*(1u<<*format);
}

static size_t pair_bytes(const File *meta,NSString *side) {
    unsigned fmt;
    size_t down=matrix_bytes(meta,[side stringByAppendingString:@".input_mix_weight_down"],NO,&fmt);
    size_t up=matrix_bytes(meta,[side stringByAppendingString:@".input_mix_weight_up"],YES,&fmt);
    return down && up ? down+up+8192*(2+4*2+sizeof(float)) : 0;
}

int native_qwen4_hc_project_layer_bytes(const char *root,unsigned layer,size_t bytes[2]) {
    @autoreleasepool {
        if (!root || layer>=40 || !bytes) return 0;
        int dir=open(root,O_DIRECTORY|O_RDONLY|O_CLOEXEC);
        if (dir<0) return 0;
        File meta={.fd=-1};
        BOOL ok=load(&meta,dir,[NSString stringWithFormat:@"layer_%02u_meta.json",layer],YES);
        if (meta.fd>=0) close(meta.fd);
        close(dir);
        if (!ok) return 0;
        size_t attn=pair_bytes(&meta,side_name(0)),mlp=pair_bytes(&meta,side_name(1));
        if (!attn || !mlp) return 0;
        bytes[0]=attn; bytes[1]=mlp;
        return 1;
    }
}

static BOOL matrix(id<MTLDevice> dev,Matrix *a,unsigned layer,NSString *sub,
                   BOOL up,const File *packed,const File *meta,const File *steer,const File *lut) {
    unsigned n=up ? 256 : 8192,m=up ? 8192 : 256;
    if (!matrix_bytes(meta,sub,up,&a->fmt)) return NO;
    NSString *fmt=meta->header[@"linears"][sub][@"fmt"];
    NSString *prefix=[NSString stringWithFormat:@"lin.%@.",sub];
    NSString *row=[NSString stringWithFormat:@"stage4_row_scale.%u.%@",layer,sub];
    NSUInteger count=0;
    for (NSString *key in packed->header) if ([key hasPrefix:prefix]) count++;
    if (count!=(a->fmt ? 3 : 4) ||
        steer->header[[NSString stringWithFormat:@"lora.%u.%@.A",layer,sub]] ||
        steer->header[[NSString stringWithFormat:@"lora.%u.%@.B",layer,sub]]) return NO;
    if (a->fmt) {
        if (steer->header[row]) return NO;
        BOOL words=a->fmt==12 || a->fmt==5;
        unsigned bits=a->fmt==12 ? 4 : a->fmt;
        a->codes=tensor(dev,packed,[prefix stringByAppendingString:@"codes"],words ? @"I32" : @"U8",
                        @[@(m),@(n*bits/(words ? 32 : 8))]);
        a->signs=tensor(dev,packed,[prefix stringByAppendingString:@"s_in"],@"I8",@[@(n)]);
        a->scales=tensor(dev,packed,[prefix stringByAppendingString:@"scales"],@"F16",@[@(m)]);
        a->table=tensor(dev,lut,fmt,@"F32",@[@(1u<<a->fmt)]);
        a->post=a->scales; // unused binding
    } else {
        a->codes=tensor(dev,packed,[prefix stringByAppendingString:@"codes"],@"U8",@[@8192,@128]);
        a->signs=tensor(dev,packed,[prefix stringByAppendingString:@"s_blk"],@"I8",@[@16]);
        a->scales=tensor(dev,packed,[prefix stringByAppendingString:@"block_scales"],@"U8",@[@8192,@16]);
        a->table=tensor(dev,packed,[prefix stringByAppendingString:@"outer"],@"F32",@[@1]);
        a->post=tensor(dev,steer,row,@"F16",@[@8192]);
    }
    return a->codes && a->signs && a->scales && a->table && a->post;
}

static native_qwen4_hc_project_weights *open_pair(
    const native_qwen4_hc_project *p,const char *root,unsigned layer,unsigned mlp,size_t bytes) {
    @autoreleasepool {
        if (!p || !root || layer>=40 || mlp>1) return NULL;
        int dir=open(root,O_DIRECTORY|O_RDONLY|O_CLOEXEC);
        if (dir<0) return NULL;
        id<MTLDevice> dev=p->rotate.device;
        File packed={.fd=-1},meta={.fd=-1},lut={.fd=-1},steer={.fd=-1};
        native_qwen4_hc_project_weights *w=calloc(1,sizeof(*w));
        NSString *side=side_name(mlp);
        NSString *base=[NSString stringWithFormat:@"model.language_model.layers.%u.%@.",layer,side];
        BOOL ok=w &&
            load(&packed,dir,[NSString stringWithFormat:@"layer_%02u_packed.safetensors",layer],NO) &&
            load(&meta,dir,[NSString stringWithFormat:@"layer_%02u_meta.json",layer],YES) &&
            (!bytes || pair_bytes(&meta,side)==bytes) &&
            load(&lut,dir,@"luts.safetensors",NO) && load(&steer,dir,@"steering.safetensors",NO) &&
            matrix(dev,&w->down,layer,[side stringByAppendingString:@".input_mix_weight_down"],
                   NO,&packed,&meta,&steer,&lut) &&
            matrix(dev,&w->up,layer,[side stringByAppendingString:@".input_mix_weight_up"],
                   YES,&packed,&meta,&steer,&lut);
        if (ok) {
            w->pipes=*p;
            w->layer=layer;
            w->norm=tensor(dev,&steer,[base stringByAppendingString:@"hc_norm.weight"],@"BF16",@[@8192]);
            w->inject=tensor(dev,&steer,[base stringByAppendingString:@"block_inject_weight.weight"],
                             @"BF16",@[@4,@8192]);
            w->rot=[dev newBufferWithLength:8192*sizeof(float) options:MTLResourceStorageModePrivate];
            ok=w->norm && w->inject && w->rot;
        }
        int fds[]={packed.fd,meta.fd,lut.fd,steer.fd};
        for (unsigned i=0;i<4;i++) if (fds[i]>=0) close(fds[i]);
        close(dir);
        if (!ok) { native_qwen4_hc_project_close(w); return NULL; }
        return w;
    }
}

native_qwen4_hc_project_weights *native_qwen4_hc_project_open(
    const native_qwen4_hc_project *p,const char *root,unsigned layer,unsigned mlp) {
    return open_pair(p,root,layer,mlp,0);
}

native_qwen4_hc_project_weights *native_qwen4_hc_project_open_exact(
    const native_qwen4_hc_project *p,const char *root,unsigned layer,unsigned mlp,size_t bytes) {
    return bytes ? open_pair(p,root,layer,mlp,bytes) : NULL;
}

static BOOL valid(id<MTLBuffer> b,id<MTLDevice> dev,unsigned elements) {
    return b.device==dev && b.length>=elements*2 &&
        b.hazardTrackingMode==MTLHazardTrackingModeTracked &&
        (b.storageMode==MTLStorageModePrivate ||
         (b.storageMode==MTLStorageModeShared && b.contents));
}

static BOOL overlap(uint64_t a,uint64_t b,size_t n,size_t m) {
    return a && b && (a<b ? b-a<n : a-b<m);
}

static int project(native_qwen4_hc_project_weights *w,void *command,unsigned layer,
                   void *input,void *output,unsigned rows,BOOL up) {
    unsigned n=up ? 256 : 8192;
    if (!w || layer!=w->layer || rows!=(up ? 8192 : 256) || input==output) return 0;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)command;
    id<MTLDevice> dev=w->pipes.rotate.device;
    id<MTLBuffer> x=(__bridge id<MTLBuffer>)input,y=(__bridge id<MTLBuffer>)output;
    if (cb.device!=dev || !valid(x,dev,n) || !valid(y,dev,rows) ||
        x==w->norm || x==w->inject || y==w->norm || y==w->inject) return 0;
    if (@available(macOS 13.0,*))
        if (overlap(x.gpuAddress,y.gpuAddress,x.length,y.length)) return 0;
    if (x.storageMode==MTLStorageModeShared && y.storageMode==MTLStorageModeShared &&
        overlap((uintptr_t)x.contents,(uintptr_t)y.contents,x.length,y.length)) return 0;
    Matrix *a=up ? &w->up : &w->down;
    unsigned config[]={n,a->fmt};
    id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:w->pipes.rotate];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:a->signs offset:0 atIndex:1];
    [enc setBuffer:w->rot offset:0 atIndex:2];
    [enc setBytes:config length:sizeof(config) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];
    enc=[cb computeCommandEncoder];
    if (!enc) return 0;
    [enc setComputePipelineState:w->pipes.dot];
    id<MTLBuffer> args[]={w->rot,a->codes,a->scales,a->table,a->post,y};
    for (unsigned i=0;i<6;i++) [enc setBuffer:args[i] offset:0 atIndex:i];
    [enc setBytes:config length:sizeof(config) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    return 1;
}

int native_qwen4_hc_project_down(void *context,void *command,unsigned layer,
    void *input,void *output,unsigned rows) {
    return project(context,command,layer,input,output,rows,NO);
}
int native_qwen4_hc_project_up(void *context,void *command,unsigned layer,
    void *input,void *output,unsigned rows) {
    return project(context,command,layer,input,output,rows,YES);
}

int native_qwen4_hc_project_bind(native_qwen4_hc_project_weights *w,native_qwen4_hc_block *b) {
    if (!w || !b) return 0;
    b->project_context=w;
    b->down_project=native_qwen4_hc_project_down;
    b->up_project=native_qwen4_hc_project_up;
    b->down_rows=256;
    b->weight=(__bridge void *)w->norm;
    b->inject_weight=(__bridge void *)w->inject;
    return 1;
}
