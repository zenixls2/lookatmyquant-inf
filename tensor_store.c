#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include "tensor_store.h"
#include <archive.h>
#include <archive_entry.h>
#include <json-c/json.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

void tensor_store_free(tensor_store *s) {
    for (size_t i = 0; i < s->count; ++i) {
        free(s->items[i].name);
        free(s->items[i].data);
    }
    free(s->items);
    *s = (tensor_store){0};
}

const tensor *tensor_store_find(const tensor_store *s, const char *name) {
    for (size_t i = 0; i < s->count; ++i)
        if (!strcmp(s->items[i].name, name)) return &s->items[i];
    return NULL;
}

static tensor *append(tensor_store *s, const char *name, size_t n) {
    char *key = malloc(n+1);
    if (!key) return NULL;
    memcpy(key, name, n);
    key[n] = 0;
    if (tensor_store_find(s, key) || s->count >= SIZE_MAX/sizeof(tensor)) {
        free(key);
        return NULL;
    }
    tensor *p = realloc(s->items, (s->count+1)*sizeof(*p));
    if (!p) { free(key); return NULL; }
    s->items = p;
    tensor *t = &p[s->count++];
    *t = (tensor){.name = key};
    return t;
}

static int finish(tensor_store *dst, tensor_store *tmp, int ok) {
    if (ok) {
        tensor_store_free(dst);
        *dst = *tmp;
    } else tensor_store_free(tmp);
    return ok;
}

int tensor_store_npz(tensor_store *dst, const char *path) {
    tensor_store s = {0};
    struct archive *a = archive_read_new();
    if (!a) return 0;
    int ok = 0, rc;
    archive_read_support_format_zip(a);
    if (archive_read_open_filename(a, path, 65536) != ARCHIVE_OK) goto done;
    struct archive_entry *e;
    while ((rc = archive_read_next_header(a, &e)) == ARCHIVE_OK) {
        const char *name = archive_entry_pathname(e);
        size_t n = name ? strlen(name) : 0;
        int64_t size = archive_entry_size(e);
        if (n < 5 || strcmp(name+n-4, ".npy") || size < 10 ||
            (uint64_t)size > SIZE_MAX || archive_entry_filetype(e) != AE_IFREG) goto done;
        tensor *t = append(&s, name, n-4);
        if (!t) goto done;
        unsigned char *raw = malloc((size_t)size);
        if (!raw) goto done;
        size_t pos = 0, offset;
        while (pos < (size_t)size) {
            la_ssize_t got = archive_read_data(a, raw+pos, (size_t)size-pos);
            if (got <= 0) break;
            pos += (size_t)got;
        }
        unsigned char extra;
        if (pos != (size_t)size || archive_read_data(a, &extra, 1) != 0 ||
            !npy_read_header(raw, pos, t, &offset)) { free(raw); goto done; }
        memmove(raw, raw+offset, t->bytes);
        t->data = raw;
    }
    ok = rc == ARCHIVE_EOF;
done:
    archive_read_free(a);
    return finish(dst, &s, ok);
}

static size_t width(const char *dtype) {
    const char *groups[][8] = {
        {"BOOL","U8","I8","F8_E4M3","F8_E5M2",NULL},
        {"U16","I16","F16","BF16",NULL},
        {"U32","I32","F32",NULL},
        {"U64","I64","F64",NULL}
    };
    for (size_t i=0;i<4;++i)
        for (size_t j=0;groups[i][j];++j)
            if (!strcmp(dtype,groups[i][j])) return (size_t)1<<i;
    return 0;
}

static int integer(json_object *o, size_t *v) {
    if (!o || !json_object_is_type(o,json_type_int) || json_object_get_int64(o)<0 ||
        json_object_get_uint64(o)>SIZE_MAX) return 0;
    *v=(size_t)json_object_get_uint64(o);
    return 1;
}

typedef struct { size_t start,end,index; } span;
static int compare(const void *a,const void *b) {
    const span *x=a,*y=b;
    if(x->start!=y->start) return x->start<y->start?-1:1;
    return (x->end>y->end)-(x->end<y->end);
}

enum { READ_CHUNK = 4*1024*1024, READ_WORKERS = 4 };

static int pread_all(int fd, void *data, size_t count, off_t offset) {
    unsigned char *p=data;
    while(count) {
        size_t request=count>READ_CHUNK?READ_CHUNK:count;
        ssize_t got=pread(fd,p,request,offset);
        if(got<0 && errno==EINTR) continue;
        if(got<=0) return 0;
        p+=got;
        offset+=got;
        count-=(size_t)got;
    }
    return 1;
}

typedef struct {
    tensor_store *store;
    const span *ranges;
    off_t base;
    int cached,noncached;
    pthread_mutex_t lock;
    size_t index,position;
    int failed;
} read_queue;

static void *read_worker(void *arg) {
    read_queue *q=arg;
    for(;;) {
        pthread_mutex_lock(&q->lock);
        while(q->index<q->store->count &&
              q->position==q->ranges[q->index].end-q->ranges[q->index].start) {
            ++q->index;
            q->position=0;
        }
        if(q->failed || q->index==q->store->count) {
            pthread_mutex_unlock(&q->lock);
            return NULL;
        }
        const span *r=&q->ranges[q->index];
        tensor *t=&q->store->items[r->index];
        size_t position=q->position;
        size_t count=t->bytes-position;
        if(count>READ_CHUNK) count=READ_CHUNK;
        q->position+=count;
        pthread_mutex_unlock(&q->lock);
        int fd=q->noncached>=0 && t->bytes>=READ_CHUNK?q->noncached:q->cached;
        if(!pread_all(fd,(unsigned char *)t->data+position,count,
                      q->base+(off_t)(r->start+position))) {
            pthread_mutex_lock(&q->lock);
            q->failed=1;
            pthread_mutex_unlock(&q->lock);
            return NULL;
        }
    }
}

static int read_parallel(tensor_store *s,const span *ranges,off_t base,
                         int fd,const char *path,int hybrid) {
    int direct=-1;
#if defined(__APPLE__) && defined(F_NOCACHE)
    if(hybrid) {
        direct=open(path,O_RDONLY);
        if(direct>=0) {
            struct stat a,b;
            if(fstat(fd,&a) || fstat(direct,&b) || a.st_dev!=b.st_dev ||
               a.st_ino!=b.st_ino || a.st_size!=b.st_size ||
               fcntl(direct,F_NOCACHE,1)<0) {
                close(direct);
                direct=-1;
            }
        }
    }
#else
    (void)path;
    (void)hybrid;
#endif
    read_queue q={.store=s,.ranges=ranges,.base=base,.cached=fd,.noncached=direct};
    int ok=0;
    if(!pthread_mutex_init(&q.lock,NULL)) {
        pthread_t threads[READ_WORKERS-1];
        size_t started=0;
        for(;started<READ_WORKERS-1;++started)
            if(pthread_create(&threads[started],NULL,read_worker,&q)) break;
        read_worker(&q);
        for(size_t i=0;i<started;++i) pthread_join(threads[i],NULL);
        ok=!q.failed;
        pthread_mutex_destroy(&q.lock);
    }
    if(direct>=0) close(direct);
    return ok;
}

int tensor_store_safetensors(tensor_store *dst,const char *path) {
    tensor_store s={0};
    FILE *f=fopen(path,"rb");
    if(!f) return 0;
    int ok=0;
    unsigned char prefix[8];
    char *header=NULL;
    json_object *root=NULL;
    span *ranges=NULL;
    const char *mode=getenv("KV_SAFETENSORS_READ");
    int hybrid=mode && !strcmp(mode,"hybrid");
    int parallel=hybrid || (mode && !strcmp(mode,"pread"));
    int fd=fileno(f);
    off_t length;
    if(parallel) {
        struct stat st;
        if(fstat(fd,&st) || st.st_size<8 || !pread_all(fd,prefix,8,0)) goto done;
        length=st.st_size;
    } else {
        if(fseek(f,0,SEEK_END)) goto done;
        length=ftell(f);
        if(length<8 || fseek(f,0,SEEK_SET) || fread(prefix,1,8,f)!=8) goto done;
    }
    uint64_t n=0;
    for(unsigned i=0;i<8;++i) n|=(uint64_t)prefix[i]<<(8*i);
    if(n<2 || n>100000000 || n>(uint64_t)(length-8)) goto done;
    if((uint64_t)length-8-n>SIZE_MAX) goto done;
    size_t payload=(size_t)(length-8-n);
    header=malloc((size_t)n+1);
    if(!header || (parallel?!pread_all(fd,header,(size_t)n,8):
                   fread(header,1,(size_t)n,f)!=n) || memchr(header,0,(size_t)n)) goto done;
    header[n]=0;
    json_tokener *tok=json_tokener_new();
    if(!tok) goto done;
    json_tokener_set_flags(tok,JSON_TOKENER_STRICT);
    root=json_tokener_parse_ex(tok,header,(int)n);
    int parsed=json_tokener_get_error(tok)==json_tokener_success;
    json_tokener_free(tok);
    if(!parsed || !json_object_is_type(root,json_type_object)) goto done;
    ranges=calloc((size_t)json_object_object_length(root)+1,sizeof(*ranges));
    if(!ranges) goto done;
    json_object_object_foreach(root,name,item) {
        if(!strcmp(name,"__metadata__")) continue;
        json_object *dt,*shape,*offsets;
        if(!json_object_is_type(item,json_type_object) ||
           !json_object_object_get_ex(item,"dtype",&dt) || !json_object_is_type(dt,json_type_string) ||
           !json_object_object_get_ex(item,"shape",&shape) || !json_object_is_type(shape,json_type_array) ||
           !json_object_object_get_ex(item,"data_offsets",&offsets) || !json_object_is_type(offsets,json_type_array) ||
           json_object_array_length(offsets)!=2) goto done;
        tensor *t=append(&s,name,strlen(name));
        if(!t) goto done;
        const char *dtype=json_object_get_string(dt);
        size_t count=width(dtype),start,end;
        t->rank=json_object_array_length(shape);
        if(!count || t->rank>TENSOR_MAX_RANK) goto done;
        strcpy(t->dtype,dtype);
        for(size_t i=0;i<t->rank;++i) {
            size_t d;
            if(!integer(json_object_array_get_idx(shape,i),&d) || (d && count>SIZE_MAX/d)) goto done;
            t->shape[i]=d;
            count*=d;
        }
        if(!integer(json_object_array_get_idx(offsets,0),&start) ||
           !integer(json_object_array_get_idx(offsets,1),&end) ||
           start>end || end>payload || end-start!=count) goto done;
        ranges[s.count-1]=(span){start,end,s.count-1};
        t->bytes=count;
        t->data=malloc(count?count:1);
        if(!t->data || (!parallel && (fseek(f,(long)(8+n+start),SEEK_SET) ||
           fread(t->data,1,count,f)!=count))) goto done;
    }
    qsort(ranges,s.count,sizeof(*ranges),compare);
    size_t cursor=0;
    for(size_t i=0;i<s.count;++i) {
        if(ranges[i].start!=cursor) goto done;
        cursor=ranges[i].end;
    }
    ok=cursor==payload && (!parallel || read_parallel(&s,ranges,(off_t)(8+n),fd,path,hybrid));
done:
    free(ranges);
    free(header);
    if(root) json_object_put(root);
    fclose(f);
    return finish(dst,&s,ok);
}
