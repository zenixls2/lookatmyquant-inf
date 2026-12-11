#include "native_ssd_slot.h"
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static native_ssd_slot *archive(const char *directory, uint32_t length, int nocache) {
    native_ssd_slot *s = native_ssd_slot_create(directory, length, 0, nocache);
    assert(s);
    size_t count = (size_t)2 * 8 * length * 128;
    _Float16 *kv = malloc(count * sizeof(*kv));
    assert(kv);
    for (size_t i = 0; i < count; ++i)
        kv[i] = (_Float16)((int)((i * 17 + i / 128 * 3) % 251) - 125) / 128;
    assert(native_ssd_slot_append(s, 0, length, (const uint16_t *)kv));
    free(kv);
    return s;
}

static void equal(native_ssd_staged a, native_ssd_staged b,
                  uint32_t rows, uint32_t dim) {
    assert(a.page_count == b.page_count && a.selection_width == b.selection_width);
    assert(!memcmp(a.pages, b.pages, (size_t)a.page_count * 16 * dim * 2));
    assert(!memcmp(a.descriptors, b.descriptors,
                   (size_t)a.page_count * sizeof(native_ssd_page)));
    assert(!memcmp(a.selection, b.selection, (size_t)rows * a.selection_width * 4));
}

static void tests(const char *directory) {
    native_ssd_slot *s = archive(directory, 515, 0);
    native_ssd_stage *sync = native_ssd_stage_create(32, 16, 256);
    native_ssd_async *a = native_ssd_async_create(32, 16, 256);
    assert(sync && a);
    assert(native_ssd_async_allocated_bytes(a) > native_ssd_stage_allocated_bytes(sync));
    float q[32 * 128], saved[32 * 128];
    for (uint32_t i = 0; i < 32 * 128; ++i) saved[i] = ((int)(i % 31) - 15) / 16.f;
    native_ssd_async_stats stats = {0};
    uint64_t requests = 0;
    for (uint32_t workers = 1; workers <= 4; workers *= 4)
        for (uint32_t dim = 64; dim <= 128; dim *= 2)
            for (uint32_t top_i = 0; top_i < 3; ++top_i) {
                uint32_t top = top_i == 2 ? NATIVE_SSD_ALL_PAGES : (top_i ? 0 : 3);
                native_ssd_visibility vis[2] = {{512,480,515}, {504,472,507}};
                if (top_i == 2) {
                    vis[0] = (native_ssd_visibility){56,32,63};
                    vis[1] = (native_ssd_visibility){48,24,57};
                }
                memcpy(q, saved, sizeof(q));
                assert(native_ssd_stage_set_read_workers(sync, workers));
                assert(native_ssd_async_set_read_workers(a, workers));
                native_ssd_staged expected, actual;
                assert(native_ssd_stage_run(sync, s, saved, 2,16,dim,vis,8,top,&expected));
                native_ssd_stats before, after;
                assert(native_ssd_slot_stats(s, &before));
                assert(native_ssd_async_submit(a,s,q,2,16,dim,vis,8,top));
                memset(q, 0, sizeof(q));
                memset(vis, 0, sizeof(vis));
                assert(!native_ssd_async_submit(a,s,q,2,16,dim,vis,8,top) && errno == EBUSY);
                assert(!native_ssd_async_set_read_workers(a,1) && errno == EBUSY);
                assert(native_ssd_async_poll(a) >= 0);
                assert(native_ssd_async_wait(a,&actual,&stats));
                ++requests;
                assert(stats.requests == requests && stats.worker_ns > 0);
                equal(expected, actual, 32, dim);
                assert(native_ssd_slot_stats(s, &after));
                assert(after.read_bytes - before.read_bytes ==
                       (uint64_t)actual.page_count * NATIVE_SSD_PAGE_BYTES);
                assert(native_ssd_async_poll(a) == -1 && errno == ENOENT);
                assert(!native_ssd_async_wait(a,&actual,NULL) && errno == ENOENT);
            }
    native_ssd_visibility vis[2] = {{512,480,515}, {512,480,515}};
    native_ssd_staged result;
    assert(native_ssd_async_submit(a,s,saved,2,16,128,vis,8,3));
    uint64_t deadline = now_ns() + 10000000000ull;
    while (!native_ssd_async_poll(a)) {
        assert(now_ns() < deadline);
        sched_yield();
    }
    assert(native_ssd_async_poll(a) == 1);
    /* Readiness alone does not release ownership or replace a completed result. */
    assert(!native_ssd_async_submit(a,s,saved,2,16,128,vis,8,3) && errno == EBUSY);
    assert(native_ssd_async_wait(a,&result,NULL));
    assert(!native_ssd_async_submit(a,s,saved,3,16,128,vis,8,3) && errno == EINVAL);
    assert(!native_ssd_async_submit(a,s,NULL,2,16,128,vis,8,3) && errno == EINVAL);
    assert(!native_ssd_async_wait(a,NULL,NULL) && errno == EINVAL);
    memcpy(q, saved, sizeof(q));
    q[0] = NAN;
    assert(native_ssd_async_submit(a,s,q,2,16,128,vis,8,3));
    assert(!native_ssd_async_wait(a,&result,&stats) && errno == EDOM);
    assert(!result.pages && !result.page_count);
    vis[0].visible_end = 516;
    assert(native_ssd_async_submit(a,s,saved,2,16,128,vis,8,3));
    assert(!native_ssd_async_wait(a,&result,NULL) && errno == EINVAL);
    vis[0].visible_end = 515;
    /* A failed worker request is consumed, so reuse and pending destroy work. */
    native_ssd_stats before, after;
    assert(native_ssd_slot_stats(s,&before));
    assert(native_ssd_async_submit(a,s,saved,2,16,128,vis,8,3));
    native_ssd_async_destroy(a);
    assert(native_ssd_slot_stats(s,&after));
    assert(after.read_bytes > before.read_bytes);
    a = native_ssd_async_create(32,1,8);
    assert(a);
    assert(native_ssd_async_submit(a,s,saved,2,16,128,vis,8,3));
    assert(!native_ssd_async_wait(a,&result,NULL) && errno == ENOSPC);
    native_ssd_async_destroy(a);
    a = native_ssd_async_create(32,16,1);
    assert(a);
    assert(native_ssd_async_submit(a,s,saved,2,16,128,vis,8,3));
    assert(!native_ssd_async_wait(a,&result,NULL) && errno == ENOSPC);
    native_ssd_async_destroy(a);
    assert(!native_ssd_async_create(7,16,256) && errno == EINVAL);
    assert(!native_ssd_async_create(32,0,256) && errno == EINVAL);
    assert(native_ssd_async_poll(NULL) == -1 && errno == EINVAL);
    native_ssd_async_destroy(NULL);
    native_ssd_stage_destroy(sync);
    native_ssd_slot_destroy(s);
    puts("PASS: ranked sync/async archive equality, copied inputs, bounded busy queue, "
         "worker errors/reuse, parallel reads, pending destroy");
}

/* Real independent CPU index scoring, not a delay. Keep inputs separate from
 * the submitted query/index to model useful computation at a decoder boundary. */
static double index_compute(const float *index, const float *q) {
    double total = 0;
    for (uint32_t repeat = 0; repeat < 8; ++repeat)
        for (uint32_t row = 0; row < 4096; ++row) {
            float score = 0;
            for (uint32_t d = 0; d < 128; ++d) score += index[row * 128 + d] * q[d];
            total += score;
        }
    return total;
}

static void benchmark(const char *directory) {
    const uint32_t length = 16384, iterations = 8, top = 64;
    native_ssd_slot *s = archive(directory,length,1);
    native_ssd_stage *sync = native_ssd_stage_create(8,top+1,(top+1)*8);
    native_ssd_async *a = native_ssd_async_create(8,top+1,(top+1)*8);
    assert(sync && a);
    float q[8*128], *index = malloc(4096*128*sizeof(float));
    assert(index);
    for (uint32_t i=0;i<8*128;++i) q[i]=((int)(i%19)-9)/16.f;
    for (uint32_t i=0;i<4096*128;++i) index[i]=((int)(i%47)-23)/32.f;
    native_ssd_visibility vis = {length,length,length};
    native_ssd_staged result;
    native_ssd_async_stats stats = {0};
    native_ssd_stats before, after;
    double checksums[2] = {0}, elapsed[2], compute_ms[2] = {0};
    uint64_t bytes[2], serial_stage_ns = 0;
    for (uint32_t mode=0;mode<2;++mode) {
        assert(native_ssd_slot_stats(s,&before));
        uint64_t start=now_ns();
        for (uint32_t i=0;i<iterations;++i) {
            q[0] = (float)i/16;
            uint64_t stage_start=now_ns();
            if (mode) assert(native_ssd_async_submit(a,s,q,1,8,128,&vis,8,top));
            else {
                assert(native_ssd_stage_run(sync,s,q,1,8,128,&vis,8,top,&result));
                serial_stage_ns += now_ns()-stage_start;
            }
            uint64_t compute_start=now_ns();
            checksums[mode] += index_compute(index,q);
            compute_ms[mode] += (now_ns()-compute_start)/1e6;
            if (mode) assert(native_ssd_async_wait(a,&result,&stats));
            assert(result.page_count == (top+1)*8);
        }
        elapsed[mode]=(now_ns()-start)/1e6;
        assert(native_ssd_slot_stats(s,&after));
        bytes[mode]=after.read_bytes-before.read_bytes;
    }
    assert(checksums[0] == checksums[1] && bytes[0] == bytes[1]);
    assert(bytes[0] == (uint64_t)iterations*(top+1)*8*NATIVE_SSD_PAGE_BYTES);
    printf("{\"workload\":\"CPU synthetic ranked index + independent index scoring\","
           "\"nocache\":true,\"iterations\":%u,\"archive_bytes\":%llu,"
           "\"pread_bytes_per_mode\":%llu,\"sync_ms\":%.3f,\"async_ms\":%.3f,"
           "\"sync_stage_ms\":%.3f,\"async_worker_ms\":%.3f,\"async_wait_ms\":%.3f,"
           "\"sync_compute_ms\":%.3f,\"async_compute_ms\":%.3f,\"speedup\":%.3f,"
           "\"bounded_bytes\":%llu,\"checksum\":%.6f}\n",
           iterations,(unsigned long long)after.file_bytes,(unsigned long long)bytes[0],
           elapsed[0],elapsed[1],serial_stage_ns/1e6,stats.worker_ns/1e6,
           stats.wait_ns/1e6,compute_ms[0],compute_ms[1],elapsed[0]/elapsed[1],
           (unsigned long long)native_ssd_async_allocated_bytes(a),checksums[0]);
    free(index);
    native_ssd_async_destroy(a);
    native_ssd_stage_destroy(sync);
    native_ssd_slot_destroy(s);
}

int main(int argc, char **argv) {
    const char *directory = getenv("TMPDIR");
    if (argc == 2 && !strcmp(argv[1],"--bench")) benchmark(directory);
    else tests(directory);
    return 0;
}
