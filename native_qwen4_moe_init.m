#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_moe_init.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { Layers=40, Levels=4096 };
struct native_qwen4_moe_init {
    native_qwen4_workspace *workspace;
    native_qwen4_index *index;
    native_qwen4_hot_store *hot;
    native_qwen4_router_store *gates;
    native_qwen4_router *router;
    native_qwen4_routed_moe *moe;
    native_qwen4_cold_chain chain;
    native_qwen4_gu_input *input;
    native_qwen4_reduce *reduce;
    __strong id<MTLBuffer> tables[7];
};

static NSData *small_file(int dir,const char *name) {
    int fd=openat(dir,name,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if (fd<0) return nil;
    struct stat st;
    NSMutableData *data=nil;
    if (!fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size>0 && st.st_size<=1<<20) {
        data=[NSMutableData dataWithLength:st.st_size];
        size_t pos=0;
        while (pos<data.length) {
            ssize_t got=read(fd,(char *)data.mutableBytes+pos,data.length-pos);
            if (got<0 && errno==EINTR) continue;
            if (got<=0) { data=nil; break; }
            pos+=got;
        }
    }
    close(fd);
    return data;
}

// The stock split has a single contiguous F32 dictionary. hot_index rejects
// additional exp.* tensors, including local overrides. Validate the complete
// layout before using offsets, then build the non-staged T1 multitable ABI.
static int load_tables(native_qwen4_moe_init *s,id<MTLDevice> dev,NSData *file) {
    if (file.length<8) return 0;
    uint64_t length;
    memcpy(&length,file.bytes,8);
    length=CFSwapInt64LittleToHost(length);
    if (!length || length%8 || length>file.length-8) return 0;
    NSData *header=[file subdataWithRange:NSMakeRange(8,length)];
    NSDictionary *h=[NSJSONSerialization JSONObjectWithData:header options:0 error:NULL];
    NSArray *names=@[@"lm4",@"lm5",@"lm6",@"lm8",@"rtr1",@"rtr2",@"rtr3",@"rtr4"];
    if (![h isKindOfClass:NSDictionary.class] || h.count!=names.count) return 0;
    const unsigned counts[]={16,32,64,256,Levels,Levels,Levels,Levels};
    size_t offsets[8],end=0;
    for (unsigned i=0;i<8;i++) {
        offsets[i]=end;
        end+=counts[i]*sizeof(float);
        NSDictionary *expected=@{@"dtype":@"F32",@"shape":@[@(counts[i])],
                                 @"data_offsets":@[@(offsets[i]),@(end)]};
        if (![h[names[i]] isEqual:expected]) return 0;
    }
    if (file.length-8-length!=end) return 0;
    const size_t sizes[]={1024,1024,1024,131072,65536,131072,8192};
    for (unsigned i=0;i<7;i++) {
        id<MTLBuffer> b=[dev newBufferWithLength:sizes[i]
            options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
        if (!b.contents || b.length!=sizes[i] || b.device!=dev ||
            b.storageMode!=MTLStorageModeShared ||
            b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return 0;
        s->tables[i]=b;
        s->chain.gu_luts[i]=s->chain.dn_luts[i]=(__bridge void *)b;
        if (i<4) { memset(b.contents,0,sizes[i]); continue; } // unused HT and RTR1
        const float *src=(const float *)((const char *)file.bytes+8+length+offsets[i+1]);
        _Float16 values[Levels],*dst=b.contents;
        for (unsigned j=0;j<Levels;j++) {
            values[j]=(_Float16)src[j];
            if (!isfinite((float)values[j])) return 0;
        }
        unsigned bits=i-2;
        if (bits==4) memcpy(dst,values,sizeof(values));
        else for (unsigned j=0;j<((unsigned)Levels<<bits);j++) {
            dst[2*j]=values[j>>bits]; // older state first
            dst[2*j+1]=values[j & (Levels-1)];
        }
    }
    return 1;
}

static int pipelines(native_qwen4_moe_init *s,void *dev,int dir,char *err,size_t n) {
    const char *files[]={"project_gu.metal","project_dn.metal","qwen4_rotate.metal",
        "qwen4_swiglu.metal","qwen4_scatter.metal","qwen4_gu_input.metal",
        "qwen4_reduce.metal","qwen4_router.metal"};
    for (unsigned i=0;i<sizeof(files)/sizeof(*files);i++) @autoreleasepool {
        NSData *data=small_file(dir,files[i]);
        if (err && n) snprintf(err,n,"invalid or missing %s",files[i]);
        if (!data.length || memchr(data.bytes,0,data.length)) return 0;
        NSString *text=[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
        const char *src=text.UTF8String;
        if (!src || (!i && ![text hasPrefix:@"// qwen4_project_v1 2048 48\n"]) ||
            (i==1 && ![text hasPrefix:@"// qwen4_project_v1 512 112\n"])) return 0;
        if (err && n) snprintf(err,n,"failed to compile %s",files[i]);
        void *p=NULL;
        switch (i) {
            case 0: p=s->chain.gu=native_qwen4_project_create(dev,src,err,n); break;
            case 1: p=s->chain.dn=native_qwen4_project_create(dev,src,err,n); break;
            case 2: p=s->chain.rotate=native_qwen4_rotate_create(dev,src,err,n); break;
            case 3: p=s->chain.swiglu=native_qwen4_swiglu_create(dev,src,err,n); break;
            case 4: p=s->chain.scatter=native_qwen4_scatter_create(dev,src,err,n); break;
            case 5: p=s->input=native_qwen4_gu_input_create(dev,src,err,n); break;
            case 6: p=s->reduce=native_qwen4_reduce_create(dev,src,err,n); break;
            case 7: p=s->router=native_qwen4_router_create(dev,src,err,n); break;
        }
        if (!p) return 0;
    }
    s->chain.groups=160;
    return 1;
}

int native_qwen4_moe_init_destroy(native_qwen4_moe_init *s) {
    if (!s) return 1;
    if (s->moe && !native_qwen4_routed_moe_destroy(s->moe)) return 0;
    native_qwen4_workspace *w=s->workspace;
    if (w) {
        w->decode.moe=NULL;
        w->decode.router=NULL;
        w->batch.chain=NULL;
        w->batch.gu_input=NULL;
        w->batch.reduce=NULL;
    }
    native_qwen4_router_store_destroy(s->gates);
    native_qwen4_hot_store_destroy(s->hot);
    native_qwen4_index_destroy(s->index);
    native_qwen4_router_destroy(s->router);
    native_qwen4_project_destroy(s->chain.gu);
    native_qwen4_project_destroy(s->chain.dn);
    native_qwen4_rotate_destroy(s->chain.rotate);
    native_qwen4_swiglu_destroy(s->chain.swiglu);
    native_qwen4_scatter_destroy(s->chain.scatter);
    native_qwen4_gu_input_destroy(s->input);
    native_qwen4_reduce_destroy(s->reduce);
    for (unsigned i=0;i<7;i++) s->tables[i]=nil;
    free(s);
    return 1;
}

native_qwen4_moe_init *native_qwen4_moe_init_create(void *device,void *queue,
    const char *root,const char *shaders,native_qwen4_workspace *w,char *err,size_t n) {
    return native_qwen4_moe_init_create_mode(device,queue,root,shaders,"stock",w,err,n);
}

native_qwen4_moe_init *native_qwen4_moe_init_create_mode(void *device,void *queue,
    const char *root,const char *shaders,const char *mode,native_qwen4_workspace *w,char *err,size_t n) {
    @autoreleasepool {
        if (err && n) snprintf(err,n,"invalid MoE arguments or occupied workspace");
        id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
        if (!native_qwen4_router_mode_valid(mode) || !dev || !queue || !root || !shaders || !w || !w->batch.hot || !w->batch.cold ||
            w->decode.moe || w->decode.router || w->batch.chain || w->batch.gu_input ||
            w->batch.reduce || (w->decode.queue && w->decode.queue!=queue) ||
            ((__bridge id<MTLCommandQueue>)queue).device!=dev) {
            errno=EINVAL;
            return NULL;
        }
        native_qwen4_moe_init *s=calloc(1,sizeof(*s));
        if (!s) {
            if (err && n) snprintf(err,n,"MoE allocation failed");
            return NULL;
        }
        const char *failure="cannot open MoE shader directory";
        int dir=open(shaders,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
        if (dir<0) goto fail;
        int ok=pipelines(s,device,dir,err,n);
        close(dir);
        if (!ok) { failure=NULL; goto fail; }
        failure="cannot load stock luts.safetensors";
        dir=open(root,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
        if (dir<0) goto fail;
        ok=load_tables(s,dev,small_file(dir,"luts.safetensors"));
        close(dir);
        if (!ok) goto fail;
        failure="invalid cold expert index";
        if (!(s->index=native_qwen4_index_open(root,Layers))) goto fail;
        failure="invalid hot expert index";
        native_qwen4_hot_index *hot=native_qwen4_hot_index_open(root,Layers);
        if (!hot) goto fail;
        failure="cannot load hot experts";
        s->hot=native_qwen4_hot_store_create(device,hot,Layers,(size_t)2<<30);
        native_qwen4_hot_index_destroy(hot);
        if (!s->hot) goto fail;
        failure="cannot load router gates";
        s->gates=native_qwen4_router_store_create_mode(device,root,mode,(UINT64_C(1)<<Layers)-1,
                                                  Layers*NATIVE_QWEN4_GATE_BYTES);
        if (!s->gates) goto fail;
        failure="cannot create routed MoE cold stage";
        s->moe=native_qwen4_routed_moe_create(queue,s->router,s->index,s->hot,256u<<20,4);
        if (!s->moe) goto fail;
        s->workspace=w;
        w->decode.queue=queue;
        w->decode.moe=s->moe;
        w->decode.router=s->gates;
        w->batch.chain=&s->chain;
        w->batch.gu_input=s->input;
        w->batch.reduce=s->reduce;
        if (err && n) *err=0;
        return s;
fail:
        if (failure && err && n) snprintf(err,n,"%s",failure);
        native_qwen4_moe_init_destroy(s);
        return NULL;
    }
}
