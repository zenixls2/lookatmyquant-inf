#include "native_ssd_slot.h"
#include <errno.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
    for (uint32_t i = 0; i < s->hot_capacity; ++i)
        if (s->hot[i].key / 8 >= blocks(length)) s->hot[i].key = UINT32_MAX;
    s->length = length;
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
            }
        }
        done += take;
        s->length = start + done;
    }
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

static int stage_run(native_ssd_stage *s, native_ssd_slot *slot,
                         const float *queries, uint32_t tokens, uint32_t heads,
                         uint32_t dim, const native_ssd_visibility *visibility,
                          uint32_t sink, uint32_t top, int prefix, native_ssd_staged *result) {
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
    if (!retrieve_pages(s, slot, unique, dim)) return 0;
    for (uint32_t row = 0; row < rows; ++row) {
        uint32_t *src = s->selection + (size_t)row * s->max_width;
        uint32_t *out = s->selection + (size_t)row * width;
        for (uint32_t j = 0; j < s->counts[row]; ++j) {
            uint32_t *key = bsearch(&src[j], s->keys, unique, sizeof(*s->keys), descending);
            out[j] = (uint32_t)(key - s->keys);
        }
        for (uint32_t j = s->counts[row]; j < width; ++j) out[j] = NATIVE_SSD_PAGE_END;
    }
    *result = (native_ssd_staged){unique, width, s->pages, s->descriptors, s->selection};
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
    return stage_run(s, slot, queries, tokens, heads, dim, visibility, sink, top, 0, result);
}

int native_ssd_stage_prefetch(native_ssd_stage *s, native_ssd_slot *slot,
    uint32_t tokens, uint32_t heads, uint32_t dim,
    const native_ssd_visibility *visibility, uint32_t sink, uint32_t recent,
    native_ssd_staged *result) {
    return stage_run(s, slot, NULL, tokens, heads, dim, visibility, sink, recent, 0, result);
}

int native_ssd_stage_sink(native_ssd_stage *s, native_ssd_slot *slot,
    uint32_t tokens, uint32_t heads, uint32_t dim, uint32_t sink,
    native_ssd_staged *result) {
    if (result) memset(result,0,sizeof(*result));
    if (!slot || !tokens || tokens>8) return fail(EINVAL);
    uint32_t end=blocks(sink)>=blocks(slot->length)?slot->length:blocks(sink)*8;
    native_ssd_visibility vis[8];
    for (uint32_t t=0;t<tokens;++t) vis[t]=(native_ssd_visibility){end,end,end};
    return stage_run(s,slot,NULL,tokens,heads,dim,vis,sink,0,1,result);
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
