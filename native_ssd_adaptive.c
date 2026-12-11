#include "native_ssd_adaptive.h"
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>

typedef struct { double upper; uint32_t index; uint8_t protected_page; } entry;
struct native_ssd_adaptive {
    uint32_t capacity, chunk, pages, left, pending;
    int active;
    double epsilon, kept;
    entry *heap;
    uint32_t *indices;
};
static int fail(int error) { errno=error; return 0; }
static int higher(entry a, entry b) {
    if (a.protected_page!=b.protected_page) return a.protected_page>b.protected_page;
    return a.upper>b.upper || (a.upper==b.upper && a.index<b.index);
}
static void push(native_ssd_adaptive *s, entry e) {
    uint32_t i=s->left++;
    while (i) {
        uint32_t parent=(i-1)/2;
        if (!higher(e,s->heap[parent])) break;
        s->heap[i]=s->heap[parent]; i=parent;
    }
    s->heap[i]=e;
}
static entry pop(native_ssd_adaptive *s) {
    entry top=s->heap[0], last=s->heap[--s->left];
    uint32_t i=0;
    while ((uint64_t)i*2+1<s->left) {
        uint32_t child=i*2+1;
        if (child+1<s->left && higher(s->heap[child+1],s->heap[child])) ++child;
        if (!higher(s->heap[child],last)) break;
        s->heap[i]=s->heap[child]; i=child;
    }
    if (s->left) s->heap[i]=last;
    return top;
}
native_ssd_adaptive *native_ssd_adaptive_create(uint32_t pages,uint32_t chunk) {
    if (!pages || !chunk || chunk>pages ||
        sizeof(entry)>SIZE_MAX/pages || sizeof(uint32_t)>SIZE_MAX/chunk) {
        errno=EINVAL; return NULL;
    }
    native_ssd_adaptive *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    s->capacity=pages; s->chunk=chunk;
    s->heap=calloc(pages,sizeof(entry)); s->indices=calloc(chunk,sizeof(uint32_t));
    if (!s->heap || !s->indices) { native_ssd_adaptive_destroy(s); return NULL; }
    return s;
}
void native_ssd_adaptive_destroy(native_ssd_adaptive *s) {
    if (!s) return;
    free(s->heap); free(s->indices); free(s);
}
uint64_t native_ssd_adaptive_allocated_bytes(const native_ssd_adaptive *s) {
    return s?sizeof(*s)+(uint64_t)s->capacity*sizeof(entry)+
        (uint64_t)s->chunk*sizeof(uint32_t):0;
}
int native_ssd_adaptive_begin(native_ssd_adaptive *s,const double *upper,
    const uint8_t *protected_pages,uint32_t pages,double epsilon) {
    if (!s || (pages && !upper) || !isfinite(epsilon) || epsilon<0 || epsilon>=1)
        return fail(EINVAL);
    if (pages>s->capacity) return fail(ENOSPC);
    for (uint32_t i=0;i<pages;++i) if (isnan(upper[i])) return fail(EDOM);
    s->left=s->pending=0; s->pages=pages; s->epsilon=epsilon;
    s->kept=-INFINITY; s->active=1;
    for (uint32_t i=0;i<pages;++i)
        push(s,(entry){upper[i],i,protected_pages?!!protected_pages[i]:0});
    return 1;
}
/* Recompute, do not subtract already-read bounds from a total: subtraction
 * after one dominating page can erase the collective remaining mass. */
static double log_unread(native_ssd_adaptive *s) {
    double maximum=-INFINITY;
    for (uint32_t i=0;i<s->left;++i)
        if (s->heap[i].upper>maximum) maximum=s->heap[i].upper;
    if (!isfinite(maximum)) return maximum;
    double total=0;
    for (uint32_t i=0;i<s->left;++i) {
        double x=nextafter(exp(nextafter(s->heap[i].upper-maximum,INFINITY)),INFINITY);
        total=nextafter(total+x,INFINITY);
    }
    return nextafter(maximum+nextafter(log(total),INFINITY),INFINITY);
}
int native_ssd_adaptive_next(native_ssd_adaptive *s,double kept,
    const uint32_t **indices,uint32_t *count,native_ssd_adaptive_stats *stats) {
    if (indices) *indices=NULL;
    if (count) *count=0;
    if (!s || !s->active || !indices || !count || !stats || isnan(kept) ||
        kept==INFINITY || kept<s->kept) return fail(EINVAL);
    if (s->pending) return fail(EBUSY);
    s->kept=kept;
    double unread=log_unread(s), mass=1;
    if (unread==-INFINITY) mass=0;
    else if (isfinite(unread) && isfinite(kept)) {
        /* U/Zkept is a (looser) upper bound on U/(Zkept+U).
         * Avoid rounded denominator errors in a claimed certificate. */
        mass=fmin(1,nextafter(exp(nextafter(unread-kept,INFINITY)),INFINITY));
    }
    int done=!s->left || (s->epsilon>0 && !s->heap[0].protected_page &&
        kept!=-INFINITY && mass<=s->epsilon);
    *stats=(native_ssd_adaptive_stats){s->pages-s->left,s->left,unread,mass,done};
    if (done) return 1;
    while (s->left && s->pending<s->chunk)
        s->indices[s->pending++]=pop(s).index;
    *indices=s->indices; *count=s->pending;
    return 1;
}
int native_ssd_adaptive_complete(native_ssd_adaptive *s) {
    if (!s || !s->active || !s->pending) return fail(EINVAL);
    s->pending=0;
    return 1;
}
