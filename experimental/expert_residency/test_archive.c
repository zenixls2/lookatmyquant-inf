// Run against the patched Apple reader, from an empty temporary directory.
#define _DARWIN_C_SOURCE 1
#include "native_qwen4_cold.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>

static native_qwen4_cold_record records[10240];
static int fds[80];
static void *slab;
static size_t base;
static void load_model(FILE *fp,unsigned variant) {
    for(unsigned i=0;i<80;i++)fds[i]=fileno(fp);
    for(unsigned i=0;i<10240;i++){
        records[i].file=i/256+(i%2)*40;
        records[i].offset=4*i;
        records[i].bytes=4;
        unsigned value=i+variant;
        assert(fwrite(&value,4,1,fp)==1);
    }
    assert(fflush(fp)==0);
}

static void batch(native_qwen4_cold *s,unsigned start,unsigned variant) {
    uint32_t keys[32];
    native_qwen4_cold_view views[32];
    for(unsigned i=0;i<32;i++)keys[i]=start+i;
    assert(native_qwen4_cold_submit(s,keys,32));
    assert(native_qwen4_cold_wait(s,views,32));
    for(unsigned i=0;i<32;i++){
        uint32_t v=variant+keys[i];
        assert(views[i].bytes==4 && !memcmp(&v,views[i].data,4));
    }
}

#ifdef TEST_DEMAND
static const void *candidate(native_qwen4_cold *s,unsigned value,int hit) {
    uint32_t keys[8]={0};
    native_qwen4_cold_view views[8];
    native_qwen4_cold_stats before,after;
    assert(native_qwen4_cold_get_stats(s,&before));
    assert(native_qwen4_cold_submit(s,keys,8));
    assert(native_qwen4_cold_wait(s,views,8));
    assert(native_qwen4_cold_get_stats(s,&after));
    assert(after.misses-before.misses==(unsigned)!hit);
    for(int i=0;i<8;i++)assert(views[i].data==views[0].data && !memcmp(views[i].data,&value,4));
    return views[0].data;
}

static void demand(unsigned variant){
    assert(!setenv("LAMQ_EXPERT_ON_DEMAND","1",1));
    native_qwen4_cold *s=q4_verify_create(fds,80,records,10240,slab,base+4096,2);
    assert(s);
    // All 33 slots can hold non-candidates. Read the oldest key again.
    batch(s,1,variant);
    batch(s,2,variant);
    batch(s,1,variant);
    native_qwen4_cold_stats stats;
    assert(native_qwen4_cold_get_stats(s,&stats) && stats.misses==33);
    candidate(s,variant,0);
    batch(s,34,variant);batch(s,66,variant);
    // Eight duplicates did not promote the candidate. Second batch does.
    const void *protected_slot=candidate(s,variant,0);
    batch(s,98,variant);batch(s,130,variant);
    assert(candidate(s,variant,1)==protected_slot);
    native_qwen4_cold_destroy(s);
    assert(!setenv("LAMQ_EXPERT_LRU_ONLY","1",1));
    assert(!q4_verify_create(fds,80,records,10240,slab,base+4096,2));
    unsetenv("LAMQ_EXPERT_LRU_ONLY");
    unsetenv("LAMQ_EXPERT_ON_DEMAND");
}
#endif

static void exercise(unsigned variant){
    unsetenv("LAMQ_EXPERT_PLAN");
    assert(!setenv("LAMQ_EXPERT_TRACE","trace",1));
    native_qwen4_cold *s=q4_verify_create(fds,80,records,10240,slab,base,2);
    assert(s);
    batch(s,0,variant);batch(s,0,variant);
    native_qwen4_cold_destroy(s);
    unsetenv("LAMQ_EXPERT_TRACE");
    assert(!system("./plan 4096 trace > current.pins"));
    assert(!unlink("trace"));
    assert(!setenv("LAMQ_EXPERT_PLAN","current.pins",1));
    s=q4_verify_create(fds,80,records,10240,slab,base+4096,2);
    assert(s);
    batch(s,0,variant);batch(s,32,variant);batch(s,0,variant);
    native_qwen4_cold_stats stats;
    assert(native_qwen4_cold_get_stats(s,&stats));
    assert(stats.hits==1 && stats.misses==95 && stats.bank_slots[0]==33 && stats.bank_slots[1]==32);
    native_qwen4_cold_destroy(s);
#ifdef TEST_DEMAND
    demand(variant);
#endif
}

int main(void){
    FILE *a=tmpfile(),*b=tmpfile();
    assert(a && b);
    unsetenv("LAMQ_EXPERT_LRU_ONLY");
    unsetenv("LAMQ_EXPERT_ON_DEMAND");
    load_model(a,0);
    size_t banks[41];
    assert(q4_verify_plan(records,10240,80,banks));
    base=banks[40];
    assert(!posix_memalign(&slab,4096,base+4096));
    exercise(0);
    load_model(b,17);
    assert(!q4_verify_create(fds,80,records,10240,slab,base+4096,2));
    exercise(17);
    free(slab);fclose(a);fclose(b);
}
