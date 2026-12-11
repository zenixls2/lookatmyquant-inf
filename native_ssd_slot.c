#include "native_ssd_slot.h"
#include <errno.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define HALF_PER_PAGE (NATIVE_SSD_PAGE_BYTES / 2)
#define MEANS_PER_BLOCK (NATIVE_SSD_HEADS * NATIVE_SSD_DIM)
#define ROW_BYTES (NATIVE_SSD_DIM * 2)

typedef struct {
    uint32_t key;
    uint64_t age;
    uint16_t data[HALF_PER_PAGE];
} hot_page;

struct native_ssd_slot {
    int fd, nocache;
    uint32_t capacity, length, hot_capacity;
    uint64_t age, read_bytes, write_bytes, hits;
    _Float16 *means;
    double *radii;
    hot_page *hot;
    uint16_t scratch[HALF_PER_PAGE];
};

typedef struct { float score; uint32_t block; } rank_entry;
struct native_ssd_stage {
    uint32_t max_rows, max_width, max_pages, read_workers;
    uint16_t *pages;
    native_ssd_page *descriptors;
    uint32_t *selection, *keys, *counts;
    rank_entry *heap;
};

static int fail(int code) { errno = code; return 0; }
static uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t blocks(uint32_t n) { return n / 8 + !!(n % 8); }
static void *allocate(size_t count, size_t size) {
    if (count > SIZE_MAX / size) { errno = EOVERFLOW; return NULL; }
    return calloc(count ? count : 1, size);
}
int native_ssd_slot_set_hot_pages(native_ssd_slot *s,uint32_t pages) {
    if (!s || pages>UINT32_MAX/NATIVE_SSD_PAGE_BYTES) return fail(EINVAL);
    if (pages==s->hot_capacity) return 1;
    hot_page *hot=allocate(pages,sizeof(*hot));
    if (!hot) return 0;
    for (uint32_t i=0;i<pages;++i) hot[i].key=UINT32_MAX;
    free(s->hot); s->hot=hot; s->hot_capacity=pages;
    return 1;
}
uint64_t native_ssd_slot_hot_allocated_bytes(const native_ssd_slot *s) {
    return s?(uint64_t)s->hot_capacity*sizeof(hot_page):0;
}
int native_ssd_slot_clear_hot(native_ssd_slot *s) {
    if (!s) return fail(EINVAL);
    for (uint32_t i=0;i<s->hot_capacity;++i) s->hot[i].key=UINT32_MAX;
    s->age=0;
    return 1;
}

native_ssd_slot *native_ssd_slot_create(const char *directory, uint32_t max_positions,
                                       uint32_t hot_pages, int nocache) {
    if (!max_positions || max_positions > INT32_MAX ||
        blocks(max_positions) > UINT32_MAX / (MEANS_PER_BLOCK * 2) ||
        hot_pages > UINT32_MAX / NATIVE_SSD_PAGE_BYTES) { errno = EINVAL; return NULL; }
    native_ssd_slot *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->fd = -1;
    s->capacity = max_positions;
    s->hot_capacity = hot_pages;
    s->means = allocate((size_t)blocks(max_positions) * MEANS_PER_BLOCK, sizeof(*s->means));
    s->hot = allocate(hot_pages, sizeof(*s->hot));
    if (!s->means || !s->hot) goto error;
    for (uint32_t i = 0; i < hot_pages; ++i) s->hot[i].key = UINT32_MAX;
    if (!directory) directory = getenv("TMPDIR");
    if (!directory) directory = "/tmp";
    size_t n = strlen(directory) + sizeof("/native-ssd-XXXXXX");
    char *path = malloc(n);
    if (!path) goto error;
    snprintf(path, n, "%s/native-ssd-XXXXXX", directory);
    s->fd = mkstemp(path);
    int saved = errno;
    if (s->fd >= 0 && unlink(path) < 0) {
        saved = errno;
        close(s->fd);
        s->fd = -1;
    }
    free(path);
    if (s->fd < 0) { errno = saved; goto error; }
    if (fcntl(s->fd, F_SETFD, FD_CLOEXEC) < 0) goto error;
    if (nocache) {
#ifdef F_NOCACHE
        if (fcntl(s->fd, F_NOCACHE, 1) < 0) goto error;
        s->nocache = 1;
#else
        errno = ENOTSUP;
        goto error;
#endif
    }
    return s;
error:
    saved = errno;
    native_ssd_slot_destroy(s);
    errno = saved;
    return NULL;
}

void native_ssd_slot_destroy(native_ssd_slot *s) {
    if (!s) return;
    if (s->fd >= 0) close(s->fd);
    free(s->means);
    free(s->radii);
    free(s->hot);
    free(s);
}

static int transfer_fd(int fd, void *buffer, size_t bytes, off_t offset, int write,
                       uint64_t *transferred) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = write ? pwrite(fd, (char *)buffer + done, bytes - done, offset + done)
                          : pread(fd, (char *)buffer + done, bytes - done, offset + done);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return 0;
        if (!n) return fail(EIO);
        done += (size_t)n;
        *transferred += (uint64_t)n;
    }
    return 1;
}

static int transfer(native_ssd_slot *s, void *buffer, size_t bytes, off_t offset, int write) {
    return transfer_fd(s->fd, buffer, bytes, offset, write,
                       write ? &s->write_bytes : &s->read_bytes);
}

static hot_page *find_hot(native_ssd_slot *s, uint32_t key) {
    for (uint32_t i = 0; i < s->hot_capacity; ++i)
        if (s->hot[i].key == key) return &s->hot[i];
    return NULL;
}

static void remember(native_ssd_slot *s, uint32_t key, const uint16_t *data) {
    if (!s->hot_capacity) return;
    hot_page *p = &s->hot[0];
    for (uint32_t i = 0; i < s->hot_capacity; ++i) {
        if (s->hot[i].key == UINT32_MAX) { p = &s->hot[i]; break; }
        if (s->hot[i].age < p->age) p = &s->hot[i];
    }
    p->key = key;
    p->age = ++s->age;
    memcpy(p->data, data, NATIVE_SSD_PAGE_BYTES);
}

static int read_page(native_ssd_slot *s, uint32_t key, uint16_t *data) {
    hot_page *p = find_hot(s, key);
    if (p) {
        ++s->hits;
        p->age = ++s->age;
        memcpy(data, p->data, NATIVE_SSD_PAGE_BYTES);
        return 1;
    }
    if (!transfer(s, data, NATIVE_SSD_PAGE_BYTES, (off_t)key * NATIVE_SSD_PAGE_BYTES, 0)) return 0;
    remember(s, key, data);
    return 1;
}

int native_ssd_slot_truncate(native_ssd_slot *s, uint32_t length) {
    if (!s || length > s->length) return fail(EINVAL);
    uint32_t previous=s->length;
    for (uint32_t i = 0; i < s->hot_capacity; ++i)
        if (s->hot[i].key / 8 >= blocks(length)) s->hot[i].key = UINT32_MAX;
    s->length = length;
    if (s->radii)
        for (uint32_t b=length/8;b<blocks(previous);++b)
            for (uint32_t h=0;h<8;++h)
                s->radii[((size_t)b*8+h)*2]=
                    s->radii[((size_t)b*8+h)*2+1]=INFINITY;
    return 1;
}

int native_ssd_slot_append(native_ssd_slot *s, uint32_t start, uint32_t count, const uint16_t *kv) {
    if (!s || start > s->length || count > s->capacity - start || (count && !kv)) return fail(EINVAL);
    native_ssd_slot_truncate(s, start);
    for (uint32_t done = 0; done < count;) {
        uint32_t block = (start + done) / 8, row = (start + done) % 8;
        uint32_t take = min_u32(8 - row, count - done);
        for (uint32_t head = 0; head < 8; ++head) {
            uint32_t key = block * 8 + head;
            off_t offset = (off_t)key * NATIVE_SSD_PAGE_BYTES;
            hot_page *p = find_hot(s, key);
            if (p) p->key = UINT32_MAX;
            if (!row) memset(s->scratch, 0, sizeof(s->scratch));
            for (uint32_t plane = 0; plane < 2; ++plane) {
                const uint16_t *src = kv + (((size_t)plane * 8 + head) * count + done) * 128;
                if (row) {
                    if (!transfer(s, (void *)src, take * ROW_BYTES,
                                  offset + (plane * 8 + row) * ROW_BYTES, 1)) return 0;
                } else memcpy(s->scratch + plane * 8 * 128, src, take * ROW_BYTES);
            }
            if (!row) {
                if (!transfer(s, s->scratch, sizeof(s->scratch), offset, 1)) return 0;
                remember(s, key, s->scratch);
            } else if (row + take == 8 && !read_page(s, key, s->scratch)) return 0;
            if (row + take == 8) {
                for (uint32_t d = 0; d < 128; ++d) {
                    float sum = 0;
                    for (uint32_t r = 0; r < 8; ++r) {
                        _Float16 value;
                        memcpy(&value, &s->scratch[r * 128 + d], 2);
                        sum += (float)value;
                    }
                    s->means[(size_t)key * 128 + d] = (_Float16)(sum / 8);
                }
                if (s->radii) {
                    double maximum[2]={0,0};
                    for (uint32_t r=0;r<8;++r) {
                        double norm=0;
                        for (uint32_t d=0;d<128;++d) {
                            _Float16 value;
                            memcpy(&value,&s->scratch[r*128+d],2);
                            double delta=(double)value-(double)s->means[(size_t)key*128+d];
                            norm=nextafter(norm+nextafter(delta*delta,INFINITY),INFINITY);
                            if (d==63 && norm>maximum[0]) maximum[0]=norm;
                        }
                        if (norm>maximum[1]) maximum[1]=norm;
                    }
                    for (uint32_t j=0;j<2;++j)
                        s->radii[(size_t)key*2+j]=
                            nextafter(sqrt(maximum[j]),INFINITY);
                }
            }
        }
        done += take;
        s->length = start + done;
    }
    return 1;
}

int native_ssd_slot_bounds_enable(native_ssd_slot *s) {
    if (!s) return fail(EINVAL);
    if (s->radii) return 1;
    if (s->length) return fail(EBUSY);
    size_t count=(size_t)blocks(s->capacity)*8*2;
    s->radii=allocate(count,sizeof(double));
    if (!s->radii) return 0;
    for (size_t i=0;i<count;++i) s->radii[i]=INFINITY;
    return 1;
}
uint64_t native_ssd_slot_bounds_allocated_bytes(const native_ssd_slot *s) {
    return s && s->radii?(uint64_t)blocks(s->capacity)*8*2*sizeof(double):0;
}
int native_ssd_slot_log_mass_upper(native_ssd_slot *s,uint32_t block,
    uint32_t head,const float *q,uint32_t dim,double scale,double bias,double *out) {
    if (!s || !q || !out || head>=8 || block>=blocks(s->length) ||
        (dim!=64 && dim!=128) || !isfinite(scale) || scale<=0 ||
        isnan(bias) || bias==-INFINITY) return fail(EINVAL);
    for (uint32_t d=0;d<dim;++d) if (!isfinite(q[d])) return fail(EDOM);
    size_t key=(size_t)block*8+head;
    if (!s->radii || !isfinite(s->radii[key*2+(dim==128)]) || bias==INFINITY) {
        *out=INFINITY; return 1;
    }
    double dot=0,norm=0;
    for (uint32_t d=0;d<dim;++d) {
        double mean=(double)s->means[key*128+d];
        if (!isfinite(mean)) { *out=INFINITY; return 1; }
        dot=nextafter(dot+(double)q[d]*mean,INFINITY);
        norm=nextafter(norm+nextafter((double)q[d]*q[d],INFINITY),INFINITY);
    }
    double spread=nextafter(nextafter(sqrt(norm),INFINITY)*
        s->radii[key*2+(dim==128)],INFINITY);
    double score=nextafter(nextafter(dot+spread,INFINITY)*scale,INFINITY);
    *out=nextafter(nextafter(score+bias,INFINITY)+nextafter(log(8.0),INFINITY),INFINITY);
    return 1;
}

int native_ssd_slot_stats(native_ssd_slot *s, native_ssd_stats *stats) {
    if (!s || !stats) return fail(EINVAL);
    struct stat st;
    if (fstat(s->fd, &st) < 0) return 0;
    uint32_t hot = 0;
    for (uint32_t i = 0; i < s->hot_capacity; ++i) hot += s->hot[i].key != UINT32_MAX;
    *stats = (native_ssd_stats){s->read_bytes, s->write_bytes, s->hits, s->length,
        blocks(s->length) * MEANS_PER_BLOCK * 2, hot * NATIVE_SSD_PAGE_BYTES,
        (uint64_t)st.st_size, s->nocache};
    return 1;
}

int native_ssd_slot_group_append(const native_ssd_append_source *sources,
    size_t count, uint32_t base, uint32_t accepted) {
    if (!sources || !count) return fail(EINVAL);
    for (size_t i = 0; i < count; ++i) {
        native_ssd_append_source a = sources[i];
        if (!a.slot || a.slot->length != base || accepted > a.slot->capacity - base ||
            (a.dim != 64 && a.dim != 128) || (accepted && (!a.keys || !a.values)) ||
            (a.ring_capacity && (a.ring_start >= a.ring_capacity || accepted > a.ring_capacity)) ||
            (!a.ring_capacity && a.ring_start))
            return fail(EINVAL);
        for (size_t j = 0; j < i; ++j)
            if (sources[j].slot == a.slot) return fail(EINVAL);
    }
    uint16_t scratch[2 * 8 * 8 * 128];
    for (size_t i = 0; i < count; ++i) {
        native_ssd_append_source a = sources[i];
        for (uint32_t done = 0; done < accepted;) {
            uint32_t take = min_u32(8 - (base + done) % 8, accepted - done);
            const uint16_t *planes[] = {a.keys, a.values};
            memset(scratch, 0, (size_t)2 * 8 * take * 128 * sizeof(uint16_t));
            for (uint32_t plane = 0; plane < 2; ++plane)
                for (uint32_t h = 0; h < 8; ++h)
                    for (uint32_t t = 0; t < take; ++t) {
                        size_t row = ((size_t)done + t) * 8 + h;
                        if (a.ring_capacity)
                            row = (size_t)h * a.ring_capacity +
                                ((uint64_t)a.ring_start + done + t) % a.ring_capacity;
                        memcpy(scratch + (((size_t)plane * 8 + h) * take + t) * 128,
                               planes[plane] + row * a.dim,
                               a.dim * sizeof(uint16_t));
                    }
            if (!native_ssd_slot_append(a.slot, base + done, take, scratch)) {
                int saved = errno;
                for (size_t j = 0; j <= i; ++j)
                    native_ssd_slot_truncate(sources[j].slot, base);
                return fail(saved);
            }
            done += take;
        }
    }
    return 1;
}

int native_ssd_slot_commit_path(native_ssd_slot *s, uint32_t base,
                                uint32_t block_len, const uint32_t *path,
                                uint32_t count, uint16_t *scratch,
                                size_t scratch_elements) {
    if (!s || base > s->length || block_len != s->length - base ||
        (count && !path) || count > s->capacity - base) return fail(EINVAL);
    int prefix = 1;
    for (uint32_t i = 0; i < count; ++i) {
        if (path[i] >= block_len) return fail(EINVAL);
        if (path[i] != i) prefix = 0;
    }
    if (prefix) return native_ssd_slot_truncate(s, base + count);
    if (!scratch || scratch_elements / (2 * 8 * 128) < count) return fail(ENOSPC);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t position = base + path[i];
        for (uint32_t head = 0; head < 8; ++head) {
            if (!read_page(s, position / 8 * 8 + head, s->scratch)) return 0;
            for (uint32_t plane = 0; plane < 2; ++plane) {
                uint16_t *dest = scratch + (((size_t)plane * 8 + head) * count + i) * 128;
                memcpy(dest, s->scratch + (plane * 8 + position % 8) * 128, ROW_BYTES);
            }
        }
    }
    return native_ssd_slot_append(s, base, count, scratch);
}

native_ssd_stage *native_ssd_stage_create(uint32_t rows, uint32_t width, uint32_t pages) {
    if (!rows || !width || (uint64_t)rows * width > UINT32_MAX ||
        pages > UINT32_MAX / HALF_PER_PAGE) { errno = EINVAL; return NULL; }
    native_ssd_stage *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->read_workers = 1;
    s->max_rows = rows;
    s->max_width = width;
    s->max_pages = pages;
    s->pages = allocate((size_t)pages * HALF_PER_PAGE, sizeof(uint16_t));
    s->descriptors = allocate(pages, sizeof(native_ssd_page));
    s->selection = allocate((size_t)rows * width, sizeof(uint32_t));
    s->keys = allocate((size_t)rows * width, sizeof(uint32_t));
    s->counts = allocate(rows, sizeof(uint32_t));
    s->heap = allocate(width, sizeof(rank_entry));
    if (!s->pages || !s->descriptors || !s->selection || !s->keys || !s->counts || !s->heap) {
        int saved = errno;
        native_ssd_stage_destroy(s);
        errno = saved;
        return NULL;
    }
    return s;
}

int native_ssd_stage_set_read_workers(native_ssd_stage *s, uint32_t workers) {
    if (!s || !workers || workers > NATIVE_SSD_MAX_READ_WORKERS) return fail(EINVAL);
    s->read_workers = workers;
    return 1;
}

void native_ssd_stage_destroy(native_ssd_stage *s) {
    if (!s) return;
    free(s->pages);
    free(s->descriptors);
    free(s->selection);
    free(s->keys);
    free(s->counts);
    free(s->heap);
    free(s);
}

uint64_t native_ssd_stage_allocated_bytes(const native_ssd_stage *s) {
    if (!s) return 0;
    uint64_t pages=s->max_pages;
    return sizeof(*s)+
        pages*(NATIVE_SSD_PAGE_BYTES+sizeof(native_ssd_page))+
        (uint64_t)s->max_rows*s->max_width*2*sizeof(uint32_t)+
        (uint64_t)s->max_rows*sizeof(uint32_t)+
        (uint64_t)s->max_width*sizeof(rank_entry);
}

static int worse(rank_entry a, rank_entry b) {
    return a.score < b.score || (a.score == b.score && a.block > b.block);
}

static void heap_add(rank_entry *heap, uint32_t index, rank_entry entry) {
    while (index) {
        uint32_t parent = (index - 1) / 2;
        if (!worse(entry, heap[parent])) break;
        heap[index] = heap[parent];
        index = parent;
    }
    heap[index] = entry;
}

static void heap_replace(rank_entry *heap, uint32_t count, rank_entry entry) {
    uint32_t index = 0;
    while (index < count / 2) {
        uint32_t child = index * 2 + 1;
        if (child + 1 < count && worse(heap[child + 1], heap[child])) ++child;
        if (!worse(heap[child], entry)) break;
        heap[index] = heap[child];
        index = child;
    }
    heap[index] = entry;
}

static int ascending(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int descending(const void *a, const void *b) { return -ascending(a, b); }

static int select_row(native_ssd_stage *stage, const native_ssd_slot *slot,
                      const float *q, uint32_t dim, uint32_t head,
                      native_ssd_visibility vis, uint32_t sink, uint32_t budget,
                      uint32_t *out, uint32_t *count) {
    uint32_t total = blocks(vis.visible_end);
    uint32_t sink_end = min_u32(total, blocks(sink));
    uint32_t cold_end = min_u32(vis.local_start / 8, vis.historical_end / 8);
    if (cold_end < sink_end) cold_end = sink_end;
    uint32_t top = min_u32(budget, cold_end - sink_end);
    if (budget == NATIVE_SSD_ALL_PAGES) { sink_end = total; cold_end = total; top = 0; }
    *count = sink_end + top + total - cold_end;
    if (*count > stage->max_width) return fail(ENOSPC);
    for (uint32_t b = 0; b < sink_end; ++b) out[b] = b * 8 + head;
    if (top == cold_end - sink_end) {
        for (uint32_t i = 0; i < top; ++i) out[sink_end + i] = (sink_end + i) * 8 + head;
    } else if (top && !q) {
        for (uint32_t i = 0; i < top; ++i)
            out[sink_end + i] = (cold_end - top + i) * 8 + head;
    } else if (top) {
        for (uint32_t b = sink_end; b < cold_end; ++b) {
            const _Float16 *mean = slot->means + ((size_t)b * 8 + head) * 128;
            float score = 0;
            for (uint32_t d = 0; d < dim; ++d) score += q[d] * (float)mean[d];
            if (!isfinite(score)) return fail(EDOM);
            rank_entry entry = {score, b};
            if (b - sink_end < top) heap_add(stage->heap, b - sink_end, entry);
            else if (worse(stage->heap[0], entry)) heap_replace(stage->heap, top, entry);
        }
        for (uint32_t i = 0; i < top; ++i) out[sink_end + i] = stage->heap[i].block * 8 + head;
        qsort(out + sink_end, top, sizeof(*out), ascending);
    }
    for (uint32_t b = cold_end; b < total; ++b) out[sink_end + top + b - cold_end] = b * 8 + head;
    return 1;
}

static void pack_page(native_ssd_stage *s, uint32_t i, uint32_t key,
                      uint32_t length, uint32_t dim, const uint16_t *data) {
    uint32_t position = key / 8 * 8;
    uint32_t count = min_u32(8, length - position);
    uint16_t *dest = s->pages + (size_t)i * 2 * 8 * dim;
    for (uint32_t plane = 0; plane < 2; ++plane) {
        for (uint32_t r = 0; r < 8; ++r) {
            uint16_t *row = dest + (plane * 8 + r) * dim;
            if (r < count) memcpy(row, data + (plane * 8 + r) * 128, dim * 2);
            else for (uint32_t d = 0; d < dim; ++d) row[d] = 0x7e00;
        }
    }
    s->descriptors[i] = (native_ssd_page){position, count, key % 8};
}

typedef struct {
    native_ssd_stage *stage;
    native_ssd_slot *slot;
    uint32_t count, dim, workers;
    uint64_t bytes[NATIVE_SSD_MAX_READ_WORKERS];
    int errors[NATIVE_SSD_MAX_READ_WORKERS];
} read_batch;

static void read_worker(void *context, size_t lane) {
    read_batch *batch = context;
    uint16_t data[HALF_PER_PAGE];
    for (uint32_t i = (uint32_t)lane; i < batch->count; i += batch->workers) {
        uint32_t key = batch->stage->keys[i];
        if (!transfer_fd(batch->slot->fd, data, sizeof(data),
                         (off_t)key * NATIVE_SSD_PAGE_BYTES, 0, &batch->bytes[lane])) {
            batch->errors[lane] = errno;
            return;
        }
        pack_page(batch->stage, i, key, batch->slot->length, batch->dim, data);
    }
}

static int retrieve_pages(native_ssd_stage *s, native_ssd_slot *slot,
                          uint32_t count, uint32_t dim) {
    uint32_t workers = min_u32(s->read_workers, count);
    // Preserve deterministic hot-cache LRU behavior and counters.
    if (workers < 2 || slot->hot_capacity) {
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t key = s->keys[i];
            if (!read_page(slot, key, slot->scratch)) return 0;
            pack_page(s, i, key, slot->length, dim, slot->scratch);
        }
        return 1;
    }
    read_batch batch = {.stage = s, .slot = slot, .count = count, .dim = dim,
                        .workers = workers};
    dispatch_apply_f(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &batch, read_worker);
    int error = 0;
    for (uint32_t i = 0; i < workers; ++i) {
        slot->read_bytes += batch.bytes[i];
        if (!error) error = batch.errors[i];
    }
    return error ? fail(error) : 1;
}

int native_ssd_stage_read_chunk(native_ssd_stage *s,native_ssd_slot *slot,
    const uint32_t *keys,uint32_t count,uint32_t dim,native_ssd_staged *out) {
    if (out) memset(out,0,sizeof(*out));
    if (!s || !slot || !out || (count && !keys) || (dim!=64 && dim!=128))
        return fail(EINVAL);
    if (count>s->max_pages || (uint64_t)count>(uint64_t)s->max_rows*s->max_width)
        return fail(ENOSPC);
    for (uint32_t i=0;i<count;++i) {
        if (keys[i]/8>=blocks(slot->length)) return fail(EINVAL);
        for (uint32_t j=0;j<i;++j) if (keys[j]==keys[i]) return fail(EINVAL);
    }
    if (count) memcpy(s->keys,keys,(size_t)count*sizeof(*keys));
    if (!retrieve_pages(s,slot,count,dim)) return 0;
    *out=(native_ssd_staged){count,0,s->pages,s->descriptors,NULL};
    return 1;
}

static int stage_run(native_ssd_stage *s, native_ssd_slot *slot,
                         const float *queries, uint32_t tokens, uint32_t heads,
                         uint32_t dim, const native_ssd_visibility *visibility,
                          uint32_t sink, uint32_t top, int prefix, int metadata_only,
                          native_ssd_staged *result) {
    if (result) memset(result, 0, sizeof(*result));
    if (!s || !slot || !visibility || !result || !tokens || !heads || heads % 8 ||
        (dim != 64 && dim != 128) || (uint64_t)tokens * heads > s->max_rows ||
        (uint64_t)tokens * heads * dim > UINT32_MAX) return fail(EINVAL);
    uint32_t rows = tokens * heads, width = 1, used = 0;
    for (uint32_t t = 0; t < tokens; ++t) {
        native_ssd_visibility vis = visibility[t];
        if (vis.historical_end > vis.visible_end || vis.visible_end > slot->length ||
            vis.local_start > vis.historical_end ||
            (!queries && ((!prefix && vis.visible_end != slot->length) ||
                          vis.visible_end != vis.historical_end))) return fail(EINVAL);
        for (uint32_t h = 0; h < heads; ++h) {
            uint32_t row = t * heads + h;
            uint32_t *out = s->selection + (size_t)row * s->max_width;
            if (!select_row(s, slot, queries ? queries + (size_t)row * dim : NULL,
                            dim, h / (heads / 8),
                            vis, sink, top, out, &s->counts[row])) return 0;
            uint32_t count = s->counts[row];
            if (count > width) width = count;
            memcpy(s->keys + used, out, count * sizeof(*out));
            used += count;
        }
    }
    qsort(s->keys, used, sizeof(*s->keys), descending);
    uint32_t unique = 0;
    for (uint32_t i = 0; i < used; ++i)
        if (!unique || s->keys[i] != s->keys[unique - 1]) s->keys[unique++] = s->keys[i];
    if (unique > s->max_pages) return fail(ENOSPC);
    if (metadata_only) {
        for (uint32_t i=0;i<unique;++i) {
            uint32_t position=s->keys[i]/8*8;
            s->descriptors[i]=(native_ssd_page){position,
                min_u32(8,slot->length-position),s->keys[i]%8};
        }
    } else if (!retrieve_pages(s, slot, unique, dim)) return 0;
    for (uint32_t row = 0; row < rows; ++row) {
        uint32_t *src = s->selection + (size_t)row * s->max_width;
        uint32_t *out = s->selection + (size_t)row * width;
        for (uint32_t j = 0; j < s->counts[row]; ++j) {
            uint32_t *key = bsearch(&src[j], s->keys, unique, sizeof(*s->keys), descending);
            out[j] = (uint32_t)(key - s->keys);
        }
        for (uint32_t j = s->counts[row]; j < width; ++j) out[j] = NATIVE_SSD_PAGE_END;
    }
    *result = (native_ssd_staged){unique, width, metadata_only?NULL:s->pages,
        s->descriptors, s->selection};
    return 1;
}

int native_ssd_stage_run(native_ssd_stage *s, native_ssd_slot *slot,
    const float *queries, uint32_t tokens, uint32_t heads, uint32_t dim,
    const native_ssd_visibility *visibility, uint32_t sink, uint32_t top,
    native_ssd_staged *result) {
    if (!queries) {
        if (result) memset(result, 0, sizeof(*result));
        return fail(EINVAL);
    }
    return stage_run(s, slot, queries, tokens, heads, dim, visibility, sink, top, 0, 0, result);
}

struct native_ssd_async {
    native_ssd_stage *stage;
    float *queries;
    native_ssd_visibility *visibility;
    pthread_t worker;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    int state, stop, error; /* 0 idle, 1 queued, 2 working, 3 ready */
    native_ssd_slot *slot;
    uint32_t tokens, heads, dim, sink, top;
    native_ssd_staged result;
    native_ssd_async_stats stats;
};

static uint64_t monotonic_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

static void *async_worker(void *context) {
    native_ssd_async *a = context;
    pthread_mutex_lock(&a->mutex);
    for (;;) {
        while (!a->stop && a->state != 1)
            pthread_cond_wait(&a->changed, &a->mutex);
        if (a->state != 1) break;
        a->state = 2;
        pthread_mutex_unlock(&a->mutex);
        uint64_t start = monotonic_ns(), bytes = a->slot->read_bytes;
        int ok = native_ssd_stage_run(a->stage, a->slot, a->queries,
            a->tokens, a->heads, a->dim, a->visibility, a->sink, a->top, &a->result);
        int error = ok ? 0 : errno;
        uint64_t elapsed = monotonic_ns() - start;
        pthread_mutex_lock(&a->mutex);
        a->error = error;
        ++a->stats.requests;
        a->stats.read_bytes += a->slot->read_bytes - bytes;
        a->stats.worker_ns += elapsed;
        a->state = 3;
        pthread_cond_broadcast(&a->changed);
    }
    pthread_mutex_unlock(&a->mutex);
    return NULL;
}

native_ssd_async *native_ssd_async_create(uint32_t rows, uint32_t width, uint32_t pages) {
    if (rows < 8 || (uint64_t)rows * 128 > UINT32_MAX) {
        errno = EINVAL;
        return NULL;
    }
    native_ssd_async *a = calloc(1, sizeof(*a));
    if (!a) return NULL;
    a->stage = native_ssd_stage_create(rows, width, pages);
    a->queries = allocate((size_t)rows * 128, sizeof(float));
    a->visibility = allocate(rows / 8, sizeof(native_ssd_visibility));
    int error = errno;
    if (!a->stage || !a->queries || !a->visibility) goto failed;
    error = pthread_mutex_init(&a->mutex, NULL);
    if (error) goto failed;
    error = pthread_cond_init(&a->changed, NULL);
    if (error) { pthread_mutex_destroy(&a->mutex); goto failed; }
    error = pthread_create(&a->worker, NULL, async_worker, a);
    if (!error) return a;
    pthread_cond_destroy(&a->changed);
    pthread_mutex_destroy(&a->mutex);
failed:
    native_ssd_stage_destroy(a->stage);
    free(a->queries);
    free(a->visibility);
    free(a);
    errno = error;
    return NULL;
}

void native_ssd_async_destroy(native_ssd_async *a) {
    if (!a) return;
    pthread_mutex_lock(&a->mutex);
    a->stop = 1;
    pthread_cond_broadcast(&a->changed);
    pthread_mutex_unlock(&a->mutex);
    pthread_join(a->worker, NULL);
    pthread_cond_destroy(&a->changed);
    pthread_mutex_destroy(&a->mutex);
    native_ssd_stage_destroy(a->stage);
    free(a->queries);
    free(a->visibility);
    free(a);
}

uint64_t native_ssd_async_allocated_bytes(const native_ssd_async *a) {
    if (!a) return 0;
    return sizeof(*a) + native_ssd_stage_allocated_bytes(a->stage) +
        (uint64_t)a->stage->max_rows * 128 * sizeof(float) +
        (uint64_t)(a->stage->max_rows / 8) * sizeof(native_ssd_visibility);
}

int native_ssd_async_set_read_workers(native_ssd_async *a, uint32_t workers) {
    if (!a) return fail(EINVAL);
    pthread_mutex_lock(&a->mutex);
    int ok = a->state ? fail(EBUSY) : native_ssd_stage_set_read_workers(a->stage, workers);
    pthread_mutex_unlock(&a->mutex);
    return ok;
}

int native_ssd_async_submit(native_ssd_async *a, native_ssd_slot *slot,
    const float *queries, uint32_t tokens, uint32_t heads, uint32_t dim,
    const native_ssd_visibility *visibility, uint32_t sink, uint32_t top) {
    if (!a) return fail(EINVAL);
    pthread_mutex_lock(&a->mutex);
    int error = 0;
    if (a->state) error = EBUSY;
    else if (!slot || !queries || !visibility || !tokens || !heads || heads % 8 ||
        (dim != 64 && dim != 128) || (uint64_t)tokens * heads > a->stage->max_rows)
        error = EINVAL;
    if (error) {
        pthread_mutex_unlock(&a->mutex);
        return fail(error);
    }
    memcpy(a->queries, queries, (size_t)tokens * heads * dim * sizeof(float));
    memcpy(a->visibility, visibility, (size_t)tokens * sizeof(*visibility));
    a->slot = slot;
    a->tokens = tokens; a->heads = heads; a->dim = dim;
    a->sink = sink; a->top = top;
    a->state = 1;
    pthread_cond_signal(&a->changed);
    pthread_mutex_unlock(&a->mutex);
    return 1;
}

int native_ssd_async_poll(native_ssd_async *a) {
    if (!a) { errno = EINVAL; return -1; }
    pthread_mutex_lock(&a->mutex);
    int ready = a->state == 3, idle = !a->state;
    pthread_mutex_unlock(&a->mutex);
    if (idle) { errno = ENOENT; return -1; }
    return ready;
}

int native_ssd_async_wait(native_ssd_async *a, native_ssd_staged *result,
                           native_ssd_async_stats *stats) {
    if (result) memset(result, 0, sizeof(*result));
    if (!a || !result) return fail(EINVAL);
    pthread_mutex_lock(&a->mutex);
    if (!a->state) {
        pthread_mutex_unlock(&a->mutex);
        return fail(ENOENT);
    }
    uint64_t start = monotonic_ns();
    while (a->state != 3) pthread_cond_wait(&a->changed, &a->mutex);
    a->stats.wait_ns += monotonic_ns() - start;
    int error = a->error;
    if (!error) *result = a->result;
    if (stats) *stats = a->stats;
    a->state = 0;
    a->slot = NULL;
    pthread_mutex_unlock(&a->mutex);
    return error ? fail(error) : 1;
}

int native_ssd_stage_prefetch(native_ssd_stage *s, native_ssd_slot *slot,
    uint32_t tokens, uint32_t heads, uint32_t dim,
    const native_ssd_visibility *visibility, uint32_t sink, uint32_t recent,
    native_ssd_staged *result) {
    return stage_run(s, slot, NULL, tokens, heads, dim, visibility, sink, recent, 0, 0, result);
}
int native_ssd_stage_select(native_ssd_stage *s,native_ssd_slot *slot,
    const float *queries,uint32_t tokens,uint32_t heads,uint32_t dim,
    const native_ssd_visibility *visibility,uint32_t sink,uint32_t top,
    native_ssd_staged *result) {
    return stage_run(s,slot,queries,tokens,heads,dim,visibility,sink,top,0,1,result);
}

int native_ssd_stage_sink(native_ssd_stage *s, native_ssd_slot *slot,
    uint32_t tokens, uint32_t heads, uint32_t dim, uint32_t sink,
    native_ssd_staged *result) {
    if (result) memset(result,0,sizeof(*result));
    if (!slot || !tokens || tokens>8) return fail(EINVAL);
    uint32_t end=blocks(sink)>=blocks(slot->length)?slot->length:blocks(sink)*8;
    native_ssd_visibility vis[8];
    for (uint32_t t=0;t<tokens;++t) vis[t]=(native_ssd_visibility){end,end,end};
    return stage_run(s,slot,NULL,tokens,heads,dim,vis,sink,0,1,0,result);
}

int native_ssd_stage_sink_retained(native_ssd_stage *s, native_ssd_slot *slot,
    uint32_t tokens, uint32_t heads, uint32_t dim, uint32_t sink,
    native_ssd_sink_retention *retention, uint16_t *pages,
    native_ssd_page *descriptors, uint32_t *selection, native_ssd_staged *result) {
    if (result) memset(result,0,sizeof(*result));
    if (!s || !slot || !retention || !pages || !descriptors || !selection ||
        !result || !tokens || tokens>8 || !heads || heads%8 ||
        (dim!=64 && dim!=128) || (uint64_t)tokens*heads>s->max_rows)
        return fail(EINVAL);
    uint32_t end=blocks(sink)>=blocks(slot->length)?slot->length:blocks(sink)*8;
    if (!retention->selection_width || retention->length!=end) {
        native_ssd_staged staged;
        // Sink visibility and GQA selections are identical for every query token.
        if (!native_ssd_stage_sink(s,slot,1,heads,dim,sink,&staged)) return 0;
        if (staged.page_count) {
            memcpy(pages,staged.pages,(size_t)staged.page_count*16*dim*sizeof(*pages));
            memcpy(descriptors,staged.descriptors,(size_t)staged.page_count*sizeof(*descriptors));
        }
        memcpy(selection,staged.selection,(size_t)heads*staged.selection_width*sizeof(*selection));
        *retention=(native_ssd_sink_retention){end,staged.page_count,staged.selection_width};
    }
    size_t row_words=(size_t)heads*retention->selection_width;
    for (uint32_t t=1;t<tokens;++t)
        memcpy(selection+t*row_words,selection,row_words*sizeof(*selection));
    *result=(native_ssd_staged){retention->page_count,retention->selection_width,
        pages,descriptors,selection};
    return 1;
}
