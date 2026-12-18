// Standalone fixture for the metadata handoff. No Metal device or weights.
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t key;
    uint64_t age;
    size_t offset, capacity;
    int valid, pinned;
} cold_slot;

typedef struct { unsigned file; size_t bytes; } record;
typedef struct {
    pthread_mutex_t mutex;
    unsigned char *slab;
    cold_slot *cache;
    record *index;
    size_t banks[41], slots, stride, records, pending;
    int owns_slab, layered, active, error;
    uint64_t age;
    struct { size_t *offset; } profile;
} native_qwen4_cold;
#include "mtp_adaptive/warm/window.inc"

static void check_window(unsigned slots, unsigned stop) {
    enum { page = 4096, maximum = 2*page };
    cold_slot prompt[64] = {0}, banks[2560] = {0};
    record records[40] = {0};
    unsigned char *warm = calloc(64, maximum);
    native_qwen4_cold w = {.mutex=PTHREAD_MUTEX_INITIALIZER, .slab=warm, .slots=64,
        .stride=maximum, .records=40, .cache=prompt, .index=records};
    native_qwen4_cold v = {.mutex=PTHREAD_MUTEX_INITIALIZER, .slots=40*slots,
        .stride=maximum, .records=40, .cache=banks, .index=records};
    for (unsigned l=0; l<40; ++l) {
        // A wide layer can borrow parts of two subsequent banks.
        size_t width = l%3 == 0 ? maximum : page;
        records[l] = (record){l%2 ? l : l+40, width};
        v.banks[l+1] = v.banks[l] + slots*width;
        for (unsigned i=0; i<slots; ++i)
            banks[l*slots+i] = (cold_slot){.offset=v.banks[l]+i*width, .capacity=width};
    }
    v.slab = calloc(1, v.banks[40]);
    assert(warm && v.slab);
    size_t view[3];
    assert(!q4_window(&w,&v,slots==64 ? 40 : 39,0,warm,view));
    for (unsigned l=4; l<stop; ++l) {
        w.active = 1;
        assert(!q4_window(&w,&v,l,0,warm,view));
        w.active = 0;
        banks[slots*l+40].valid = 1;
        assert(!q4_window(&w,&v,l,0,warm,view));
        banks[slots*l+40].valid = 0;
        assert(q4_window(&w,&v,l,0,warm,view));
        assert(view[0]==v.banks[l] && view[1]==view[0]+64*records[l].bytes);
        assert(view[1]<=view[2] && view[2]==v.banks[40]);
        for (unsigned i=0; i<64; ++i) {
            prompt[i].valid = prompt[i].pinned = 1;
            prompt[i].key = l;
            prompt[i].age = l*64+i;
            memset(w.slab+prompt[i].offset,l+i,prompt[i].capacity);
        }
        w.pending = 1;
        assert(!q4_window(&w,&v,l,1,warm,view));
        w.pending = 0;
        prompt[slots-1].key = 40;
        assert(!q4_window(&w,&v,l,1,warm,view));
        assert(!banks[l*slots].valid);
        prompt[slots-1].key = l;
        assert(q4_window(&w,&v,l,1,warm,view));
        assert(w.slab==warm && (l==39 || !banks[slots*(l+1)].valid));
        for (unsigned i=0; i<64; ++i)
            assert(!prompt[i].valid && prompt[i].offset==i*maximum);
    }
    for (unsigned l=4; l<stop; ++l) for (unsigned i=0; i<slots; ++i) {
        cold_slot c = banks[l*slots+i];
        assert(c.valid && !c.pinned && c.key==l && c.age==l*64+i);
        for (size_t j=0; j<c.capacity; ++j) assert(v.slab[c.offset+j]==l+i);
    }
    assert(v.age==(stop-1)*64+slots-1);
    free(warm);
    free(v.slab);
    pthread_mutex_destroy(&v.mutex);
    pthread_mutex_destroy(&w.mutex);
}

int main(void) {
    check_window(32, 38);
    check_window(64, 40);
}
