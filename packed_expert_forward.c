#include "packed_expert_forward.h"
#include "packed_linear_forward.h"
#include "packed_row_parallel.h"
#include "tensor_numeric.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    const expert_fallback_slab *binding;
    float *table;
    size_t row_bytes;
    int little;
} projection_format;

static int little_endian(const tensor *t) {
    const uint16_t one = 1;
    return t->dtype[0] == '<' ||
        ((t->dtype[0] == '=' || t->dtype[0] == '|') && *(const unsigned char *)&one);
}

static int layout(const tensor *t, const char *dtype, size_t width,
                  size_t count, size_t leading) {
    if (!t || !t->data || t->fortran_order || !t->rank || t->rank > TENSOR_MAX_RANK ||
        !memchr(t->dtype, 0, sizeof(t->dtype)) || strcmp(t->dtype+1,dtype) ||
        !t->dtype[0] || !strchr("<>=|", t->dtype[0]) ||
        (leading && t->shape[0] != leading) ||
        count > SIZE_MAX/width || t->bytes != count*width) return 0;
    size_t product = 1;
    for (size_t i = 0; i < t->rank; ++i) {
        if (!t->shape[i] || product > SIZE_MAX/t->shape[i]) return 0;
        product *= t->shape[i];
    }
    return product == count;
}

static float half_at(const tensor *t, size_t i) {
    const unsigned char *p = t->data + 2*i;
    int little = little_endian(t);
    uint16_t bits = (uint16_t)(p[little ? 0 : 1] | (p[little ? 1 : 0] << 8));
    float value;
    tensor_f16_to_f32(&bits, &value, 1);
    return value;
}

static int prepare(projection_format *f, const expert_fallback_side *view,
                   const expert_side *side, unsigned fid, size_t n, size_t rows) {
    const expert_fallback_slab *b = NULL;
    for (size_t i = 0; i < view->count; ++i)
        if (view->slabs[i].fid == fid) b = &view->slabs[i];
    if (!b || b->slab != &side->slabs[fid] || !b->params) return 0;
    const expert_format_params *p = b->params;
    const expert_slab *s = b->slab;
    if (!p->k || p->k > 4 || !p->g || p->g > 4 || !p->K || p->K > 4096 ||
        n > SIZE_MAX/p->k || n*p->k % 32 || n % p->g ||
        !s->locations || s->locations > SIZE_MAX/rows) return 0;
    size_t words = n*p->k/32, total_rows = s->locations*rows;
    if (total_rows > SIZE_MAX/words ||
        !layout(s->codes,"u4",4,total_rows*words,s->locations) ||
        !layout(s->scales,"f2",2,total_rows,s->locations) ||
        !layout(b->lut,"f2",2,p->K*p->g,0)) return 0;
    f->table = malloc(p->K*p->g*sizeof(float));
    if (!f->table) return 0;
    for (size_t i = 0; i < p->K*p->g; ++i) f->table[i] = half_at(b->lut,i);
    f->binding = b;
    f->row_bytes = words*4;
    f->little = little_endian(s->codes);
    return 1;
}

typedef struct {
    const projection_format *format;
    size_t n, rows, loc, group, matches;
    const float **inputs;
    float **outputs;
} expert_rows;

static int expert_range(void *context, size_t begin, size_t end, float *row) {
    const expert_rows *work = context;
    const projection_format *f = work->format;
    const expert_format_params *p = f->binding->params;
    const expert_slab *s = f->binding->slab;
    for (size_t r = begin; r < end; ++r) {
        size_t index = work->loc*work->rows+r;
        if (!packed_row_decode(s->codes->data+index*f->row_bytes,work->n,p->k,p->g,p->K,
                               p->hash_mult,f->little,f->table,1,row)) return 0;
        float scale = half_at(s->scales,index);
        /* Each slot retains the original ordered scalar accumulation. */
        for (size_t match = 0; match < work->matches; ++match) {
            const float *input = work->inputs[match];
            float sum = 0;
            for (size_t j = 0; j < work->n; ++j) sum += row[j]*input[j];
            work->outputs[match][work->group*work->rows+r] = sum*scale;
        }
    }
    return 1;
}

/* Schedule heterogeneous row groups in one worker-team dispatch. Each row
 * retains its format-specific decoder, input vector and accumulation order. */
typedef struct {
    expert_rows *groups;
    size_t rows, group_count;
} expert_tile;

static int expert_tile_range(void *context, size_t begin, size_t end, float *row) {
    const expert_tile *tile = context;
    /* Stripe the row dimension so a contiguous worker range includes all
     * formats rather than assigning one worker an unusually expensive set
     * of RTR groups. Use a divisor for arbitrary supported group shapes. */
    size_t stripe = tile->rows % 16 == 0 ? 16 : tile->rows;
    while (begin < end) {
        size_t block = begin / stripe;
        size_t group = block % tile->group_count;
        size_t first = (block / tile->group_count) * stripe + begin % stripe;
        size_t count = stripe - begin % stripe;
        if (count > end - begin) count = end - begin;
        if (!expert_range(&tile->groups[group], first, first + count, row)) return 0;
        begin += count;
    }
    return 1;
}

static int projection(const expert_side *side, const expert_fallback_side *view,
                      const initialized_tensor *signs, size_t n, size_t m,
                      size_t tokens, size_t top_k, size_t x_div, const float *x,
                      const uint32_t *ids, float *y) {
    if (!x || !ids || !y || !n || !m || !tokens || !top_k ||
        tokens > SIZE_MAX/top_k || !side->experts || top_k > side->experts || !side->groups ||
        m % side->groups || view->count > 7 || !side->fid || !side->loc ||
        (side->has_row_groups && (!side->row_groups ||
         side->experts > SIZE_MAX/2/side->groups)) ||
        (!side->has_row_groups && side->groups != 1) ||
        !signs->data || signs->rank != 1 || signs->shape[0] != n || signs->count != n)
        return 0;
    /* A mixed checkpoint must never silently run a subset of its experts
     * through the legacy CPU decoder depending on the current routes. */
    if (!side->has_row_groups && side->signs_out) return 0;
    for (unsigned f=8; f<INKLING_EXPERT_COUNT; ++f)
        if (side->slabs[f].codes) return 0;
    size_t slots = tokens*top_k, rows = m/side->groups;
    if (!x_div || slots > SIZE_MAX/sizeof(*ids) || slots/x_div > SIZE_MAX/sizeof(float)/n ||
        slots > SIZE_MAX/sizeof(float)/m) return 0;
    projection_format formats[7] = {0};
    /* Bound the rotation scratch independently of the prefill length. */
    enum { SLOT_TILE = 32 };
    size_t tile = slots < SLOT_TILE ? slots : SLOT_TILE;
    if (x_div <= tile) tile -= tile % x_div;
    size_t rotation_count = (tile-1)/x_div+1;
    if (tile < slots && x_div > 1 && tile % x_div) ++rotation_count;
    if (rotation_count > SIZE_MAX/sizeof(float)/n) return 0;
    const char *tile_mode = getenv("NATIVE_PACKED_EXPERT_TILE");
    int tiled = tile_mode && !strcmp(tile_mode, "1");
    if (tiled && side->groups > SIZE_MAX / tile / sizeof(expert_rows)) return 0;
    expert_rows *jobs = tiled ? malloc(tile * side->groups * sizeof(*jobs)) : NULL;
    float *rot = malloc(rotation_count*n*sizeof(float)), *row = malloc(n*sizeof(float));
    int ok = 0;
    if (!rot || !row || (tiled && !jobs)) goto done;
    for (size_t start = 0; start < slots; ) {
        size_t count = slots-start < tile ? slots-start : tile;
        size_t first_input = start/x_div, last_input = (start+count-1)/x_div;
        for (size_t input = first_input; input <= last_input; ++input)
            if (!packed_rotation(rot+(input-first_input)*n,x+input*n,signs->data,n,0))
                goto done;
        unsigned char visited[SLOT_TILE] = {0};
        const float *tile_inputs[SLOT_TILE][SLOT_TILE];
        float *tile_outputs[SLOT_TILE][SLOT_TILE];
        size_t job_count = 0;
        for (size_t offset = 0; offset < count; ++offset) {
            if (visited[offset]) continue;
            size_t eid = ids[start+offset];
            if (eid >= side->experts) goto done;
            const float **inputs = tile_inputs[offset];
            float **outputs = tile_outputs[offset];
            size_t matches = 0;
            for (size_t j = offset; j < count; ++j) {
                if (ids[start+j] == eid) {
                    visited[j] = 1;
                    inputs[matches] = rot+((start+j)/x_div-first_input)*n;
                    outputs[matches++] = y+(start+j)*m;
                }
            }
            for (size_t group = 0; group < side->groups; ++group) {
                size_t pair = 2*(eid*side->groups+group);
                unsigned fid = side->has_row_groups ? (unsigned)side->row_groups[pair] : (unsigned)side->fid[eid];
                size_t loc = side->has_row_groups ? (size_t)side->row_groups[pair+1] : side->loc[eid];
                if (fid >= 7 || loc >= side->slabs[fid].locations) goto done;
                projection_format *f = &formats[fid];
                if (!f->binding && !prepare(f,view,side,fid,n,rows)) goto done;
                expert_rows work = {f, n, rows, loc, group, matches, inputs, outputs};
                if (tiled) jobs[job_count++] = work;
                else if (!packed_rows_run(rows,n,row,expert_range,&work)) goto done;
            }
        }
        if (tiled) {
            expert_tile batch = {jobs, rows, job_count};
            if (!packed_rows_run(job_count * rows, n, row, expert_tile_range, &batch))
                goto done;
        }
        start += count;
    }
    ok = 1;
done:
    for (size_t i = 0; i < 7; ++i) free(formats[i].table);
    free(rot);
    free(row);
    free(jobs);
    return ok;
}

int packed_expert_gu_forward(const expert_init *experts, const expert_fallback_view *view,
                             const moe_router_init *router, const float *hidden,
                             const uint32_t *ids, size_t tokens, float *output) {
    if (!experts || !view || !router || router->intermediate_size > SIZE_MAX/2 ||
        experts->gu.experts != router->experts) return 0;
    return projection(&experts->gu,&view->gu,&router->gu_signs_in,router->hidden_size,
                      2*router->intermediate_size,tokens,router->top_k,router->top_k,
                      hidden,ids,output);
}

int packed_expert_dn_forward(const expert_init *experts, const expert_fallback_view *view,
                             const moe_router_init *router, const float *activated,
                             const uint32_t *ids, size_t tokens, float *output) {
    if (!experts || !view || !router || experts->dn.experts != router->experts) return 0;
    return projection(&experts->dn,&view->dn,&router->dn_signs_in,router->intermediate_size,
                      router->hidden_size,tokens,router->top_k,1,activated,ids,output);
}
