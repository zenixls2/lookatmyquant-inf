#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "parity_native_qwen4_moe.h"
#include "native_qwen4_routed_moe.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct moe_fixture {
    native_qwen4_index *index;
    native_qwen4_hot_store *store;
    native_qwen4_moe_submitter *submit;
    native_qwen4_routed_moe *routed;
    native_qwen4_router *router;
    void *gate,*logits,*probs,*ids;
    native_qwen4_cold_chain chain;
    native_qwen4_project_slot slots[2][8];
    native_qwen4_project_arena arena[2];
    native_qwen4_moe_batch batch;
    __strong NSMutableArray<id<MTLBuffer>> *buffers;
};

// The supervising parent continuously checks AC, lane, footprint and pressure.
static int guarded(void) {
    pid_t parent=getppid();
    const char *pid=getenv("QWEN4_MEMORY_GUARD_PID"),*fd=getenv("QWEN4_LOCK_FD");
    char expected[32],*end;
    snprintf(expected,sizeof(expected),"%d",parent);
    if (parent<=1 || !pid || strcmp(pid,expected) || getsid(0)!=getpid() ||
        !fd || !*fd || strspn(fd,"0123456789")!=strlen(fd)) return 0;
    long n=strtol(fd,&end,10);
    struct stat a,b;
    NSString *lock=[NSHomeDirectory() stringByAppendingPathComponent:@".qwen4-gpu.lock"];
    return !*end && n<=INT_MAX && !fstat((int)n,&a) && S_ISREG(a.st_mode) &&
        !stat(lock.fileSystemRepresentation,&b) && a.st_dev==b.st_dev && a.st_ino==b.st_ino;
}

static void *allocate(moe_fixture *f,id<MTLDevice> d,size_t n,const void *src) {
    id<MTLBuffer> b=[d newBufferWithLength:n
        options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if (!b.contents || b.length!=n || b.device!=d || b.storageMode!=MTLStorageModeShared ||
        b.hazardTrackingMode!=MTLHazardTrackingModeTracked) return NULL;
    if (src) memcpy(b.contents,src,n);
    [f->buffers addObject:b];
    return (__bridge void *)b;
}

static int setup(moe_fixture *f,const char *root,const char *const *src,
                 const void *const *tables,const size_t *sizes,const uint16_t *gate) {
    id<MTLDevice> d=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q=[d newCommandQueue];
    if (!q || q.device!=d) return ENODEV;
    f->buffers=[NSMutableArray new];
    if (!f->buffers) return ENOMEM;
    void *dev=(__bridge void *)d;
    native_qwen4_cold_chain *c=&f->chain;
    native_qwen4_moe_batch *b=&f->batch;
    b->chain=c;
    c->groups=160;
    char err[2048]={0};
    if (!(c->gu=native_qwen4_project_create(dev,src[0],err,sizeof(err))) ||
        !(c->dn=native_qwen4_project_create(dev,src[1],err,sizeof(err))) ||
        !(c->rotate=native_qwen4_rotate_create(dev,src[2],err,sizeof(err))) ||
        !(c->swiglu=native_qwen4_swiglu_create(dev,src[3],err,sizeof(err))) ||
        !(c->scatter=native_qwen4_scatter_create(dev,src[4],err,sizeof(err))) ||
        !(b->gu_input=native_qwen4_gu_input_create(dev,src[5],err,sizeof(err))) ||
        !(b->reduce=native_qwen4_reduce_create(dev,src[6],err,sizeof(err))) ||
        (gate && !(f->router=native_qwen4_router_create(dev,src[7],err,sizeof(err))))) {
        fprintf(stderr,"MoE pipeline creation failed: %s\n",err);
        return EIO;
    }
    if (gate && (!(f->gate=allocate(f,d,256*2048*2,gate)) ||
                 !(f->logits=allocate(f,d,1024,NULL)) ||
                 !(f->probs=allocate(f,d,1024,NULL)) ||
                 !(f->ids=allocate(f,d,32,NULL)))) return ENOMEM;
    for (unsigned i=0;i<14;i++) {
        void *p=allocate(f,d,sizes[i],tables[i]);
        if (!p) return ENOMEM;
        (i<7?c->gu_luts:c->dn_luts)[i%7]=p;
    }
    for (unsigned a=0;a<2;a++) {
        for (unsigned j=0;j<8;j++) for (unsigned k=0;k<5;k++) {
            void *p=allocate(f,d,32,NULL);
            if (!p) return ENOMEM;
            f->slots[a][j].buffers[k]=p;
        }
        int rc=native_qwen4_project_arena_init(&f->arena[a],f->slots[a],8);
        if (rc) return rc;
    }
    b->hot=&f->arena[0];
    b->cold=&f->arena[1];
    native_qwen4_cold_scratch *s=&b->scratch;
    struct { void **dst; size_t bytes; } plan[]={
        {&b->gu_in,32768},{&s->gu_raw,32768},{&s->gu_rot,16384},{&s->mid,8192},
        {&s->dn_in,8192},{&s->dn_raw,65536},{&s->dn_rot,65536},
        {&b->x,16384},{&b->top_w,128},{&b->shared,16384},
        {&b->routes,262144},{&b->output,16384}};
    for (size_t i=0;i<sizeof(plan)/sizeof(*plan);i++)
        if (!(*plan[i].dst=allocate(f,d,plan[i].bytes,NULL))) return ENOMEM;
    if (!guarded()) return EPERM;
    f->index=native_qwen4_index_open(root,1);
    if (!f->index) return EINVAL;
    native_qwen4_hot_index *hot=native_qwen4_hot_index_open(root,1);
    if (!hot) return EINVAL;
    f->store=native_qwen4_hot_store_create(dev,hot,1,128u<<20);
    int error=errno;
    native_qwen4_hot_index_destroy(hot);
    if (!f->store) return error ?: EIO;
    if (gate) {
        f->routed=native_qwen4_routed_moe_create((__bridge void *)q,f->router,
            f->index,f->store,16u<<20,4);
        return f->routed ? 0 : (errno ?: EIO);
    }
    f->submit=native_qwen4_moe_submit_create((__bridge void *)q,f->index,f->store,16u<<20,4);
    return f->submit ? 0 : (errno ?: EIO);
}

int moe_fixture_destroy(moe_fixture *f) {
    @autoreleasepool {
        if (!f) return 1;
        if (f->routed && !native_qwen4_routed_moe_destroy(f->routed)) return 0;
        if (f->submit && !native_qwen4_moe_submit_destroy(f->submit)) return 0;
        native_qwen4_router_destroy(f->router);
        native_qwen4_hot_store_destroy(f->store);
        native_qwen4_index_destroy(f->index);
        native_qwen4_project_destroy(f->chain.gu);
        native_qwen4_project_destroy(f->chain.dn);
        native_qwen4_rotate_destroy(f->chain.rotate);
        native_qwen4_swiglu_destroy(f->chain.swiglu);
        native_qwen4_scatter_destroy(f->chain.scatter);
        native_qwen4_gu_input_destroy(f->batch.gu_input);
        native_qwen4_reduce_destroy(f->batch.reduce);
        f->buffers=nil;
        free(f);
        return 1;
    }
}

static moe_fixture *create_fixture(const char *root,const char *const *src,
    const void *const tables[14],const size_t sizes[14],int routed,
    const uint16_t *gate,size_t gate_bytes) {
    @autoreleasepool {
        if (!guarded()) { errno=EPERM; return NULL; }
        errno=EINVAL;
        if (!root || *root!='/' || !src || !tables || !sizes) return NULL;
        if (routed && (!gate || gate_bytes!=256*2048*2)) return NULL;
        for (unsigned i=0;i<(routed?8u:7u);i++)
            if (!src[i] || !*src[i] || strnlen(src[i],1u<<20)==(1u<<20)) return NULL;
        const size_t bytes[]={1024,1024,1024,131072,65536,131072,8192};
        for (unsigned i=0;i<14;i++)
            if (!tables[i] || sizes[i]!=bytes[i%7]) return NULL;
        for (unsigned i=0;i<2;i++) {
            unsigned cols,mask;
            char end;
            if (sscanf(src[i],"// qwen4_project_v1 %4u %6u%c",&cols,&mask,&end)!=3 ||
                end!='\n' || cols!=(i?512:2048) || !mask || (mask & ~112u)) return NULL;
        }
        moe_fixture *f=calloc(1,sizeof(*f));
        if (!f) return NULL;
        int rc=setup(f,root,src,tables,sizes,gate);
        if (!rc) return f;
        moe_fixture_destroy(f); // No commands submitted during setup.
        errno=rc;
        return NULL;
    }
}

moe_fixture *moe_fixture_create(const char *root,const char *const src[7],
    const void *const tables[14],const size_t sizes[14]) {
    return create_fixture(root,src,tables,sizes,0,NULL,0);
}

moe_fixture *moe_fixture_create_routed(const char *root,const char *const src[8],
    const void *const tables[14],const size_t sizes[14],const uint16_t *gate,size_t bytes) {
    return create_fixture(root,src,tables,sizes,1,gate,bytes);
}

int moe_fixture_stats(const moe_fixture *f,native_qwen4_hot_stats *hot,
                      native_qwen4_cold_stats *cold) {
    if (!f || !hot || !cold) { errno=EINVAL; return 0; }
    if (!(f->routed ? native_qwen4_routed_moe_stats(f->routed,cold)
                    : native_qwen4_moe_submit_stats(f->submit,cold))) return 0;
    *hot=*native_qwen4_hot_store_stats(f->store);
    return 1;
}

static void *contents(void *buffer) {
    return [(__bridge id<MTLBuffer>)buffer contents];
}

static int drain(moe_fixture *f) {
    return f->routed ? native_qwen4_routed_moe_drain(f->routed)
                     : native_qwen4_moe_submit_drain(f->submit);
}

static int run_fixture(moe_fixture *f,size_t rows,const uint16_t *x,const uint32_t *ids,
    const float *weights,const uint16_t *shared,float *routes,uint16_t *output,
    const size_t sizes[6],uint32_t *out_ids,float *out_weights) {
    @autoreleasepool {
        if (!guarded()) { errno=EPERM; return 0; }
        errno=EINVAL;
        if (!f || !rows || rows>4 || !sizes) return 0;
        if (f->routed ? (rows!=1 || ids || weights) : (out_ids || out_weights)) return 0;
        const size_t stride[]={4096,32,32,4096,65536,4096};
        const void *p[]={x,f->routed?out_ids:ids,f->routed?out_weights:weights,shared,routes,output};
        for (unsigned i=0;i<6;i++) {
            uintptr_t a=(uintptr_t)p[i];
            if (!a || sizes[i]!=rows*stride[i] || a>UINTPTR_MAX-sizes[i]) return 0;
            for (unsigned j=0;j<i;j++) {
                uintptr_t b=(uintptr_t)p[j];
                if (a<b+sizes[j] && b<a+sizes[i]) return 0;
            }
        }
        if ((uintptr_t)ids%4) return 0;
        for (size_t i=0;ids && i<8*rows;i++) {
            if (ids[i]>=256) return 0;
            for (size_t j=i-i%8;j<i;j++) if (ids[i]==ids[j]) return 0;
        }
        // Fence before CPU writes as well as before any release, even on retry.
        if (!drain(f)) return 0;
        native_qwen4_moe_batch *b=&f->batch;
        memcpy(contents(b->x),x,sizes[0]);
        if (weights) memcpy(contents(b->top_w),weights,sizes[2]);
        memcpy(contents(b->shared),shared,sizes[3]);
        memset(contents(b->routes),0xff,sizes[4]);
        memset(contents(b->output),0xff,sizes[5]);
        int ok=f->routed ? native_qwen4_routed_moe_run(f->routed,0,b,f->gate,
                                                        f->logits,f->probs,f->ids)
                         : native_qwen4_moe_submit_run(f->submit,0,ids,8*rows,rows,b);
        if (!ok) {
            int error=errno;
            if (drain(f)) errno=error;
            return 0;
        }
        if (!guarded()) { errno=EPERM; return 0; }
        if (f->routed) {
            memcpy(out_ids,contents(f->ids),sizes[1]);
            memcpy(out_weights,contents(b->top_w),sizes[2]);
        }
        memcpy(routes,contents(b->routes),sizes[4]);
        memcpy(output,contents(b->output),sizes[5]);
        return 1;
    }
}

int moe_fixture_run(moe_fixture *f,size_t rows,const uint16_t *x,const uint32_t *ids,
    const float *weights,const uint16_t *shared,float *routes,uint16_t *output,
    const size_t sizes[6]) {
    return run_fixture(f,rows,x,ids,weights,shared,routes,output,sizes,NULL,NULL);
}

int moe_fixture_run_routed(moe_fixture *f,const uint16_t *x,uint32_t *ids,
    float *weights,const uint16_t *shared,float *routes,uint16_t *output,
    const size_t sizes[6]) {
    return run_fixture(f,1,x,NULL,NULL,shared,routes,output,sizes,ids,weights);
}
