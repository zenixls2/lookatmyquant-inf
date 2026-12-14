#define _POSIX_C_SOURCE 200809L
#include "native_qwen4_cold.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    uint32_t key;
    uint64_t age;
    int valid, pinned;
} cold_slot;
struct native_qwen4_cold {
    int *fds;
    size_t files, records, slots, stride;
    native_qwen4_cold_record *index;
    unsigned char *slab;
    cold_slot *cache;
    size_t *jobs, *order;
    size_t jobs_count, next, pending, batch_count, order_capacity;
    pthread_t *threads;
    unsigned started;
    pthread_mutex_t mutex;
    pthread_cond_t work, done;
    int stop, active, error, owns_slab;
    uint64_t age, hits, misses, read_bytes;
};

static int read_record(native_qwen4_cold *s, size_t slot, size_t *read_bytes) {
    native_qwen4_cold_record r=s->index[s->cache[slot].key];
    size_t done=0;
    while (done<r.bytes) {
        size_t chunk=r.bytes-done;
        if (chunk>INT_MAX) chunk=INT_MAX;
        ssize_t n=pread(s->fds[r.file],s->slab+slot*s->stride+done,
            chunk,(off_t)(r.offset+done));
        if (n<0 && errno==EINTR) continue;
        if (n<=0) { *read_bytes=done; return n==0?EIO:errno; }
        done+=(size_t)n;
    }
    *read_bytes=done;
    return 0;
}

static void *reader(void *arg) {
    native_qwen4_cold *s=arg;
    pthread_mutex_lock(&s->mutex);
    for (;;) {
        while (!s->stop && s->next==s->jobs_count)
            pthread_cond_wait(&s->work,&s->mutex);
        if (s->stop) break;
        size_t slot=s->jobs[s->next++];
        pthread_mutex_unlock(&s->mutex);
        size_t bytes=0;
        int error=read_record(s,slot,&bytes);
        pthread_mutex_lock(&s->mutex);
        s->read_bytes+=bytes;
        s->cache[slot].valid=!error;
        if (error && !s->error) s->error=error;
        if (!--s->pending) pthread_cond_broadcast(&s->done);
    }
    pthread_mutex_unlock(&s->mutex);
    return NULL;
}

static native_qwen4_cold *create(const int *fds,size_t files,
    const native_qwen4_cold_record *records,size_t count,size_t budget,unsigned workers,
    void *storage) {
    if (!fds || !files || !records || !count || !workers || workers>32 ||
        count>UINT32_MAX || files>UINT32_MAX ||
        count>SIZE_MAX/sizeof(*records) || files>SIZE_MAX/sizeof(int)) {
        errno=EINVAL; return NULL;
    }
    size_t maximum=0;
    for (size_t i=0;i<count;++i) {
        native_qwen4_cold_record r=records[i];
        struct stat st;
        if (r.file>=files || !r.bytes || r.offset>INT64_MAX ||
            r.bytes>(uint64_t)INT64_MAX-r.offset) { errno=EINVAL; return NULL; }
        if (fstat(fds[r.file],&st)<0) return NULL;
        if (!S_ISREG(st.st_mode) || st.st_size<0 ||
            r.offset+r.bytes>(uint64_t)st.st_size) { errno=EINVAL; return NULL; }
        if (r.bytes>maximum) maximum=r.bytes;
    }
    if (maximum>SIZE_MAX-4095) { errno=EOVERFLOW; return NULL; }
    size_t stride=(maximum+4095)&~(size_t)4095, slots=budget/stride;
    if (slots>count) slots=count;
    if (!slots) { errno=ENOSPC; return NULL; }
    native_qwen4_cold *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    int e=pthread_mutex_init(&s->mutex,NULL);
    if (e) { free(s); errno=e; return NULL; }
    e=pthread_cond_init(&s->work,NULL);
    if (e) { pthread_mutex_destroy(&s->mutex); free(s); errno=e; return NULL; }
    e=pthread_cond_init(&s->done,NULL);
    if (e) { pthread_cond_destroy(&s->work); pthread_mutex_destroy(&s->mutex);
        free(s); errno=e; return NULL; }
    s->fds=malloc(files*sizeof(*s->fds));
    if (s->fds) for (size_t i=0;i<files;++i) s->fds[i]=-1;
    s->files=files; s->records=count; s->slots=slots; s->stride=stride;
    s->index=malloc(count*sizeof(*records));
    s->cache=calloc(slots,sizeof(*s->cache));
    s->jobs=calloc(slots,sizeof(*s->jobs));
    s->order=calloc(slots,sizeof(*s->order));
    s->order_capacity=slots;
    s->threads=calloc(workers,sizeof(*s->threads));
    s->owns_slab=!storage;
    if (storage) { s->slab=storage; e=0; }
    else e=posix_memalign((void **)&s->slab,4096,slots*stride);
    if (!s->fds || !s->index || !s->cache || !s->jobs || !s->order || !s->threads || e) {
        errno=e?e:ENOMEM; goto fail;
    }
    memcpy(s->index,records,count*sizeof(*records));
    for (size_t i=0;i<files;++i) {
        s->fds[i]=fcntl(fds[i],F_DUPFD_CLOEXEC,0);
        if (s->fds[i]<0) goto fail;
    }
    for (unsigned i=0;i<workers;++i) {
        e=pthread_create(&s->threads[i],NULL,reader,s);
        if (e) { errno=e; goto fail; }
        ++s->started;
    }
    return s;
fail:
    e=errno;
    native_qwen4_cold_destroy(s);
    errno=e; return NULL;
}

native_qwen4_cold *native_qwen4_cold_create(const int *fds,size_t files,
    const native_qwen4_cold_record *records,size_t count,size_t budget,unsigned workers) {
    return create(fds,files,records,count,budget,workers,NULL);
}

native_qwen4_cold *native_qwen4_cold_create_inplace(const int *fds,size_t files,
    const native_qwen4_cold_record *records,size_t count,void *storage,
    size_t bytes,unsigned workers) {
    if (!storage || (uintptr_t)storage%4096) { errno=EINVAL; return NULL; }
    return create(fds,files,records,count,bytes,workers,storage);
}

void native_qwen4_cold_destroy(native_qwen4_cold *s) {
    if (!s) return;
    pthread_mutex_lock(&s->mutex);
    s->stop=1;
    pthread_cond_broadcast(&s->work);
    pthread_mutex_unlock(&s->mutex);
    for (unsigned i=0;i<s->started;++i) pthread_join(s->threads[i],NULL);
    if (s->fds) for (size_t i=0;i<s->files;++i)
        if (s->fds[i]>=0) close(s->fds[i]);
    free(s->fds); free(s->index);
    if (s->owns_slab) free(s->slab);
    free(s->cache);
    free(s->jobs); free(s->order); free(s->threads);
    pthread_cond_destroy(&s->done); pthread_cond_destroy(&s->work);
    pthread_mutex_destroy(&s->mutex); free(s);
}

int native_qwen4_cold_submit(native_qwen4_cold *s,const uint32_t *keys,size_t count) {
    if (!s || !keys || !count || count>SIZE_MAX/sizeof(size_t)) { errno=EINVAL; return 0; }
    pthread_mutex_lock(&s->mutex);
    if (s->active) { errno=EBUSY; goto fail; }
    size_t unique=0;
    for (size_t i=0;i<count;++i) {
        if (keys[i]>=s->records) { errno=EINVAL; goto fail; }
        size_t j=0; for (;j<i;++j) if (keys[j]==keys[i]) break;
        if (j==i) ++unique;
    }
    if (unique>s->slots) { errno=ENOSPC; goto fail; }
    /* Ordinary routed batches fit the preallocated slot count. Duplicate-heavy
       callers may request more views than slots; grow only at a new high-water
       mark, before changing cache state, and retain storage for subsequent use. */
    if (count>s->order_capacity) {
        size_t *order=malloc(count*sizeof(*order));
        if (!order) goto fail;
        free(s->order); s->order=order; s->order_capacity=count;
    }
    s->jobs_count=s->next=s->pending=0; s->error=0;
    for (size_t i=0;i<s->slots;++i) s->cache[i].pinned=0;
    /* Pin every requested hit before choosing victims for misses. */
    for (size_t i=0;i<count;++i)
        for (size_t j=0;j<s->slots;++j)
            if (s->cache[j].valid && s->cache[j].key==keys[i])
                s->cache[j].pinned=1;
    for (size_t i=0;i<count;++i) {
        size_t slot=s->slots;
        for (size_t j=0;j<s->slots;++j)
            if ((s->cache[j].valid || s->cache[j].pinned) &&
                s->cache[j].key==keys[i]) { slot=j; break; }
        if (slot<s->slots) ++s->hits;
        else {
            for (size_t j=0;j<s->slots;++j)
                if (!s->cache[j].pinned && (slot==s->slots ||
                    (!s->cache[j].valid && s->cache[slot].valid) ||
                    (s->cache[j].valid==s->cache[slot].valid &&
                     s->cache[j].age<s->cache[slot].age))) slot=j;
            s->cache[slot].key=keys[i]; s->cache[slot].valid=0;
            s->jobs[s->jobs_count++]=slot; ++s->misses;
        }
        s->cache[slot].pinned=1; s->cache[slot].age=++s->age;
        s->order[i]=slot;
    }
    s->pending=s->jobs_count; s->batch_count=count; s->active=1;
    pthread_cond_broadcast(&s->work);
    pthread_mutex_unlock(&s->mutex); return 1;
fail:
    pthread_mutex_unlock(&s->mutex); return 0;
}

int native_qwen4_cold_wait(native_qwen4_cold *s,native_qwen4_cold_view *views,size_t count) {
    if (!s || !views) { errno=EINVAL; return 0; }
    pthread_mutex_lock(&s->mutex);
    if (!s->active || count!=s->batch_count) {
        pthread_mutex_unlock(&s->mutex); errno=EINVAL; return 0;
    }
    while (s->pending) pthread_cond_wait(&s->done,&s->mutex);
    int error=s->error; s->active=0;
    if (!error) for (size_t i=0;i<count;++i) {
        size_t slot=s->order[i];
        views[i]=(native_qwen4_cold_view){s->slab+slot*s->stride,
            s->index[s->cache[slot].key].bytes};
    }
    pthread_mutex_unlock(&s->mutex);
    if (error) { errno=error; return 0; }
    return 1;
}

int native_qwen4_cold_get_stats(native_qwen4_cold *s,native_qwen4_cold_stats *stats) {
    if (!s || !stats) { errno=EINVAL; return 0; }
    pthread_mutex_lock(&s->mutex);
    *stats=(native_qwen4_cold_stats){s->hits,s->misses,s->read_bytes,
        s->slots*s->stride,s->stride,s->slots};
    pthread_mutex_unlock(&s->mutex); return 1;
}
