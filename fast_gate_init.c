#include "fast_gate_init.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void fast_gate_free(fast_gate_state *dst) {
    if (!dst) return;
    free(dst->qkv_dh3.data);
    free(dst->qkv_dm3.data);
    free(dst->qkv_fm3.data);
    free(dst->mlp_dh.data);
    free(dst->mlp_dm.data);
    free(dst->mlp_fm.data);
    *dst = (fast_gate_state){0};
}

static int matches(const message_gate_tensor *t, size_t rows, size_t cols) {
    return t->data && rows <= SIZE_MAX / cols &&
           t->shape[0] == rows && t->shape[1] == cols &&
           t->count == rows * cols;
}

static int matches_gate(const message_gate_weights *w, size_t hidden, size_t rank) {
    return matches(&w->down_proj, rank, hidden * 2) &&
           matches(&w->forget_proj, hidden, rank) &&
           matches(&w->message_proj, hidden, rank);
}

static int allocate(fast_gate_tensor *t, size_t ndim, size_t a, size_t b, size_t c) {
    if (a > SIZE_MAX / b || a * b > SIZE_MAX / c ||
        a * b * c > SIZE_MAX / sizeof(uint16_t)) return 0;
    size_t count = a * b * c;
    t->data = malloc(count * sizeof(*t->data));
    if (!t->data) return 0;
    t->rank = ndim;
    t->shape[0] = a;
    t->shape[1] = b;
    if (ndim == 3) t->shape[2] = c;
    t->count = count;
    return 1;
}

static void split(const message_gate_weights *g, uint16_t *dh, uint16_t *dm,
                  size_t hidden, size_t rank) {
    for (size_t r = 0; r < rank; ++r) {
        const uint16_t *row = g->down_proj.data + r * 2 * hidden;
        memcpy(dh + r * hidden, row, hidden * sizeof(*dh));
        memcpy(dm + r * hidden, row + hidden, hidden * sizeof(*dm));
    }
}

static void concat(const message_gate_weights *g, uint16_t *out, size_t hidden,
                   size_t rank) {
    size_t n = hidden * rank;
    memcpy(out, g->forget_proj.data, n * sizeof(*out));
    memcpy(out + n, g->message_proj.data, n * sizeof(*out));
}

int fast_gate_init(fast_gate_state *dst, const message_gate_state *src,
                   size_t hidden, size_t rank) {
    if (!dst || !src || !hidden || !rank || hidden > SIZE_MAX / 2 ||
        (src->is_loop != 0 && src->is_loop != 1)) return 0;
    fast_gate_state tmp = {.layer_idx = src->layer_idx, .is_loop = src->is_loop};
    if (!src->is_loop) {
        fast_gate_free(dst);
        *dst = tmp;
        return 1;
    }
    const message_gate_weights *gates[] = {&src->q, &src->k, &src->v, &src->mlp};
    for (size_t i = 0; i < 4; ++i)
        if (!matches_gate(gates[i], hidden, rank)) return 0;
    if (!allocate(&tmp.qkv_dh3, 3, 3, rank, hidden) ||
        !allocate(&tmp.qkv_dm3, 3, 3, rank, hidden) ||
        !allocate(&tmp.qkv_fm3, 3, 3, 2 * hidden, rank) ||
        !allocate(&tmp.mlp_dh, 2, rank, hidden, 1) ||
        !allocate(&tmp.mlp_dm, 2, rank, hidden, 1) ||
        !allocate(&tmp.mlp_fm, 2, 2 * hidden, rank, 1)) {
        fast_gate_free(&tmp);
        return 0;
    }
    size_t plane = rank * hidden;
    for (size_t i = 0; i < 3; ++i) {
        split(gates[i], tmp.qkv_dh3.data + i * plane,
              tmp.qkv_dm3.data + i * plane, hidden, rank);
        concat(gates[i], tmp.qkv_fm3.data + i * 2 * plane, hidden, rank);
    }
    split(gates[3], tmp.mlp_dh.data, tmp.mlp_dm.data, hidden, rank);
    concat(gates[3], tmp.mlp_fm.data, hidden, rank);
    fast_gate_free(dst);
    *dst = tmp;
    return 1;
}
