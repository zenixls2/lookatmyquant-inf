#include "sampling.h"

#include <math.h>
#include <stdlib.h>

struct candidate {
    size_t index;
    double weight;
    float logit;
};

static int validate(const float *logits, size_t count, double temperature,
    double top_p, size_t *best)
{
    if (!logits || !count || count > SIZE_MAX / sizeof(struct candidate) ||
        !isfinite(temperature) || temperature < 0 ||
        !isfinite(top_p) || top_p < 0 || top_p > 1)
        return 0;
    *best = 0;
    for (size_t i = 0; i < count; ++i) {
        if (isnan(logits[i]) || logits[i] == INFINITY)
            return 0;
        if (logits[i] > logits[*best])
            *best = i;
    }
    return isfinite(logits[*best]);
}

static int descending(const void *left, const void *right)
{
    const struct candidate *a = left, *b = right;
    if (a->logit > b->logit) return -1;
    if (a->logit < b->logit) return 1;
    return (a->index > b->index) - (a->index < b->index);
}

static struct candidate *distribution(const float *logits, size_t count,
    double temperature, double top_p, size_t top_k, size_t best,
    size_t *kept, double *total)
{
    struct candidate *items = malloc(count * sizeof(*items));
    if (!items) return NULL;
    for (size_t i = 0; i < count; ++i) {
        items[i].index = i;
        items[i].logit = logits[i];
    }
    int nucleus = top_p > 0 && top_p < 1;
    int restrict_k = top_k > 0 && top_k < count;
    if (nucleus || restrict_k)
        qsort(items, count, sizeof(*items), descending);
    *kept = restrict_k ? top_k : count;
    *total = 0;
    for (size_t i = 0; i < *kept; ++i) {
        /* Subtract before scaling to avoid overflow at tiny temperatures. */
        items[i].weight = exp(((double)items[i].logit - logits[best]) / temperature);
        *total += items[i].weight;
    }
    if (nucleus) {
        double threshold = *total * top_p;
        double cumulative = 0;
        size_t n = 0;
        /* Include the crossing token, and always include the maximum. */
        do {
            cumulative += items[n++].weight;
        } while (n < *kept && cumulative < threshold);
        *kept = n;
        *total = cumulative;
    }
    return items;
}

int sampling_probabilities(const float *logits, size_t count, double temperature,
    double top_p, size_t top_k, double *probabilities)
{
    size_t best, kept;
    double total;
    if (!probabilities || !validate(logits, count, temperature, top_p, &best))
        return 0;
    if (temperature == 0) {
        for (size_t i = 0; i < count; ++i)
            probabilities[i] = i == best ? 1 : 0;
        return 1;
    }
    struct candidate *items = distribution(logits, count, temperature, top_p,
        top_k, best, &kept, &total);
    if (!items) return 0;
    for (size_t i = 0; i < count; ++i)
        probabilities[i] = 0;
    for (size_t i = 0; i < kept; ++i)
        probabilities[items[i].index] = items[i].weight / total;
    free(items);
    return 1;
}

static double uniform(sampling_rng *rng)
{
    uint64_t z = (rng->state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    z ^= z >> 31;
    return (double)(z >> 11) * 0x1p-53;
}

int sampling_next(const float *logits, size_t count, double temperature,
    double top_p, size_t top_k, sampling_rng *rng, size_t *token)
{
    size_t best, kept;
    double total;
    if (!token || !validate(logits, count, temperature, top_p, &best))
        return 0;
    if (temperature == 0) {
        *token = best;
        return 1;
    }
    if (!rng) return 0;
    struct candidate *items = distribution(logits, count, temperature, top_p,
        top_k, best, &kept, &total);
    if (!items) return 0;
    double target = uniform(rng) * total;
    double cumulative = 0;
    size_t selected = best;
    for (size_t i = 0; i < kept; ++i) {
        if (items[i].weight == 0) continue;
        selected = items[i].index;
        cumulative += items[i].weight;
        if (target < cumulative) break;
    }
    free(items);
    *token = selected;
    return 1;
}
