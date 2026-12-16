#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "native_qwen4_stage.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

#if !__has_feature(objc_arc)
#error "Compile native_qwen4_stage.m with -fobjc-arc"
#endif

enum { max_batch = 8 };

struct native_qwen4_stage {
    void *buffer;
    uintptr_t base;
    size_t length;
    native_qwen4_cold *store;
    size_t pending;
};

native_qwen4_stage *native_qwen4_stage_create(void *device,
    const int *fds,size_t files,const native_qwen4_cold_record *records,
    size_t count,size_t budget,unsigned workers) {
    if (!device || !fds || !files || files>UINT32_MAX || !records || !count ||
        count>UINT32_MAX || count>SIZE_MAX/sizeof(*records) ||
        files>SIZE_MAX/sizeof(*fds) || !budget || !workers || workers>32) {
        errno=EINVAL; return NULL;
    }
    size_t maximum=0;
    for (size_t i=0;i<count;++i) {
        native_qwen4_cold_record r=records[i];
        if (!r.bytes || r.file>=files || r.offset>INT64_MAX ||
            r.bytes>(uint64_t)INT64_MAX-r.offset) { errno=EINVAL; return NULL; }
        if (r.bytes>maximum) maximum=r.bytes;
    }
    if (maximum>SIZE_MAX-4095) { errno=EOVERFLOW; return NULL; }
    size_t stride=(maximum+4095)&~(size_t)4095, slots=budget/stride;
    if (slots>count) slots=count;
    if (!slots) { errno=ENOSPC; return NULL; }
    id<MTLDevice> dev=(__bridge id<MTLDevice>)device;
    size_t length=slots*stride; /* bounded by budget via integer division */
    if (length>dev.maxBufferLength) { errno=ENOSPC; return NULL; }
    id<MTLBuffer> buffer=[dev newBufferWithLength:length
        options:MTLResourceStorageModeShared];
    void *contents=buffer.contents;
    if (!contents || buffer.length<length) { errno=ENOMEM; return NULL; }
    native_qwen4_stage *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->store=native_qwen4_cold_create_inplace(fds,files,records,count,
        contents,length,workers);
    if (!s->store) { free(s); return NULL; }
    s->buffer=(__bridge_retained void *)buffer;
    s->base=(uintptr_t)contents;
    s->length=length;
    return s;
}

void native_qwen4_stage_destroy(native_qwen4_stage *s) {
    if (!s) return;
    native_qwen4_cold_destroy(s->store);
    id buffer=CFBridgingRelease(s->buffer);
    (void)buffer;
    free(s);
}

int native_qwen4_stage_submit(native_qwen4_stage *s,const uint32_t *keys,size_t count) {
    if (!s || !count || count>max_batch) { errno=EINVAL; return 0; }
    if (!native_qwen4_cold_submit(s->store,keys,count)) return 0;
    s->pending=count;
    return 1;
}

int native_qwen4_stage_wait(native_qwen4_stage *s,
    native_qwen4_stage_range *ranges,size_t count) {
    if (!s || !ranges || !count || count!=s->pending) { errno=EINVAL; return 0; }
    native_qwen4_cold_view views[max_batch];
    int ok=native_qwen4_cold_wait(s->store,views,count);
    s->pending=0;
    if (!ok) return 0;
    native_qwen4_stage_range result[max_batch];
    for (size_t i=0;i<count;++i) {
        uintptr_t address=(uintptr_t)views[i].data;
        if (address<s->base || views[i].bytes>s->length ||
            address-s->base>s->length-views[i].bytes) { errno=EIO; return 0; }
        result[i]=(native_qwen4_stage_range){address-s->base,views[i].bytes};
    }
    memcpy(ranges,result,count*sizeof(*ranges));
    return 1;
}

void *native_qwen4_stage_buffer(native_qwen4_stage *s) {
    return s?s->buffer:NULL;
}

int native_qwen4_stage_stats(native_qwen4_stage *s,native_qwen4_cold_stats *stats) {
    if (!s) { errno=EINVAL; return 0; }
    return native_qwen4_cold_get_stats(s->store,stats);
}
