#include "packed_linear_forward.h"
#include "packed_row_parallel.h"
#include "tensor_numeric.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(NATIVE_PACKED_PARALLEL) && (defined(__unix__) || defined(__APPLE__))
#include <pthread.h>
#include <fenv.h>
#include <stdatomic.h>
#include <unistd.h>

enum { PACKED_MAX_THREADS = 16 };
static pthread_mutex_t packed_parallel_lock = PTHREAD_MUTEX_INITIALIZER;
/* A child of a multithreaded process must not touch inherited worker locks. */
static atomic_int packed_owner_pid;

typedef struct {
    packed_row_range run;
    void *context;
    size_t begin, end;
    float *row;
    int ok;
} row_job;

static void *run_job(void *arg) {
    row_job *job = arg;
    job->ok = job->run(job->context, job->begin, job->end, job->row);
    return NULL;
}

typedef struct {
    pthread_t thread;
    row_job *job;
} pool_worker;

static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_ready = PTHREAD_COND_INITIALIZER;
static pthread_cond_t pool_done = PTHREAD_COND_INITIALIZER;
static pool_worker pool_workers[PACKED_MAX_THREADS-1];
static size_t pool_count, pool_pending;
static int pool_stopping;
static fenv_t pool_fenv;

static void *pool_worker_run(void *arg) {
    pool_worker *worker = arg;
    pthread_mutex_lock(&pool_lock);
    while (!pool_stopping) {
        while (!worker->job && !pool_stopping)
            pthread_cond_wait(&pool_ready, &pool_lock);
        if (pool_stopping) break;
        row_job *job = worker->job;
        worker->job = NULL;
        fesetenv(&pool_fenv);
        pthread_mutex_unlock(&pool_lock);
        run_job(job);
        pthread_mutex_lock(&pool_lock);
        if (!--pool_pending) pthread_cond_signal(&pool_done);
    }
    pthread_mutex_unlock(&pool_lock);
    return NULL;
}

/* The team lock is held for the entire synchronous dispatch. */
static void pool_run(row_job *jobs, size_t threads) {
    pthread_mutex_lock(&pool_lock);
    while (pool_count < threads-1) {
        pool_worker *worker = &pool_workers[pool_count];
        if (pthread_create(&worker->thread, NULL, pool_worker_run, worker))
            break;
        ++pool_count;
    }
    size_t active = pool_count < threads-1 ? pool_count : threads-1;
    fegetenv(&pool_fenv);
    pool_pending = active;
    for (size_t i = 0; i < active; ++i) pool_workers[i].job = &jobs[i+1];
    pthread_cond_broadcast(&pool_ready);
    pthread_mutex_unlock(&pool_lock);

    run_job(&jobs[0]);
    for (size_t i = active+1; i < threads; ++i) run_job(&jobs[i]);

    pthread_mutex_lock(&pool_lock);
    while (pool_pending) pthread_cond_wait(&pool_done, &pool_lock);
    pthread_mutex_unlock(&pool_lock);
}

/* Runs on library unload as well as normal process termination. */
static void __attribute__((destructor)) pool_shutdown(void) {
    if (atomic_load(&packed_owner_pid) != (int)getpid()) return;
    pthread_mutex_lock(&packed_parallel_lock);
    pthread_mutex_lock(&pool_lock);
    pool_stopping = 1;
    pthread_cond_broadcast(&pool_ready);
    pthread_mutex_unlock(&pool_lock);
    for (size_t i = 0; i < pool_count; ++i)
        pthread_join(pool_workers[i].thread, NULL);
    pthread_mutex_unlock(&packed_parallel_lock);
}

static int parallel_owner(void) {
    int pid = (int)getpid(), expected = 0;
    atomic_compare_exchange_strong(&packed_owner_pid, &expected, pid);
    return !expected || expected == pid;
}

static size_t row_threads(size_t rows, size_t width) {
    const char *value = getenv("NATIVE_PACKED_THREADS");
    if (!value || !*value) return 1;
    size_t threads = 0;
    for (; *value; ++value) {
        if (*value < '0' || *value > '9') return 1;
        if (threads > PACKED_MAX_THREADS) return 1;
        threads = threads*10 + (size_t)(*value-'0');
    }
    if (threads < 2 || threads > PACKED_MAX_THREADS) return 1;
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus < 2) return 1;
    if (threads > (size_t)cpus) threads = (size_t)cpus;
    /* Avoid launching workers for small ranges. */
    if (!width || rows < 32 || (width < 262144 && rows < (262144 + width-1)/width))
        return 1;
    return threads < rows ? threads : rows;
}
#endif

int packed_rows_run(size_t rows, size_t width, float *scratch,
                    packed_row_range run, void *context) {
#if defined(NATIVE_PACKED_PARALLEL) && (defined(__unix__) || defined(__APPLE__))
    int owner = atomic_load(&packed_owner_pid);
    if (owner && owner != (int)getpid()) return run(context, 0, rows, scratch);
    size_t threads = row_threads(rows, width);
    /* Only one worker team at a time, including nested calls. */
    if (threads > 1 && parallel_owner() && !pthread_mutex_trylock(&packed_parallel_lock)) {
        int old_cancel;
        pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
        float *extra = NULL;
        if (width <= SIZE_MAX/sizeof(float)/(threads-1))
            extra = malloc((threads-1)*width*sizeof(float));
        if (extra) {
            row_job jobs[PACKED_MAX_THREADS];
            pthread_t workers[PACKED_MAX_THREADS-1];
            size_t started = 0, begin = 0;
            for (size_t i = 0; i < threads; ++i) {
                size_t count = rows/threads + (i < rows%threads);
                jobs[i] = (row_job){run, context, begin, begin+count,
                    i ? extra+(i-1)*width : scratch, 0};
                begin += count;
            }
            const char *pool = getenv("NATIVE_PACKED_POOL");
            if (pool && !strcmp(pool, "1")) {
                pool_run(jobs, threads);
            } else {
                for (; started < threads-1; ++started)
                    if (pthread_create(&workers[started], NULL, run_job, &jobs[started+1]))
                        break;
                run_job(&jobs[0]);
                for (size_t i = started+1; i < threads; ++i) run_job(&jobs[i]);
                for (size_t i = 0; i < started; ++i) pthread_join(workers[i], NULL);
            }
            int ok = 1;
            for (size_t i = 0; i < threads; ++i) ok &= jobs[i].ok;
            free(extra);
            pthread_mutex_unlock(&packed_parallel_lock);
            pthread_setcancelstate(old_cancel, NULL);
            return ok;
        }
        pthread_mutex_unlock(&packed_parallel_lock);
        pthread_setcancelstate(old_cancel, NULL);
    }
#else
    (void)width;
#endif
    return run(context, 0, rows, scratch);
}

static uint32_t word(const unsigned char *p, size_t width, int little) {
    uint32_t v = 0;
    for (size_t i = 0; i < width; ++i)
        v |= (uint32_t)p[little ? i : width - 1 - i] << (8 * i);
    return v;
}

static int row_layout(size_t n, size_t k, size_t g, size_t K, uint32_t hash) {
    if (!n || !k || k > 8 || n > SIZE_MAX / k) return 0;
    if (!g) return (k == 6 || k == 8) && K == ((size_t)1 << k) &&
        !hash && n * k % 8 == 0;
    return K > 1 && K <= 4096 && !(K & (K - 1)) &&
        g <= n && g <= SIZE_MAX/K && n % g == 0 && n * k % 32 == 0 &&
        (hash || K == 4096);
}

#if defined(__aarch64__)
static int arm_cpu_enabled(void);
#endif

int packed_row_decode(const void *codes, size_t n, size_t k, size_t g,
                      size_t K, uint32_t hash_mult, int little_endian,
                      const float *table, float scale, float *dst) {
    if (!codes || !table || !dst || !row_layout(n, k, g, K, hash_mult)) return 0;
    const unsigned char *p = codes;
    size_t bytes = n * k / 8;
    if (!g) {
#if defined(__aarch64__)
        if (arm_cpu_enabled()) {
            if (k == 8) {
                for (size_t i = 0; i < n; ++i) dst[i] = table[p[i]]*scale;
            } else {
                /* Four six-bit codes occupy exactly three bytes. */
                for (size_t i = 0, b = 0; i < n; i += 4, b += 3) {
                    uint32_t v = p[b] | ((uint32_t)p[b+1]<<8) | ((uint32_t)p[b+2]<<16);
                    dst[i] = table[v&63]*scale;
                    dst[i+1] = table[(v>>6)&63]*scale;
                    dst[i+2] = table[(v>>12)&63]*scale;
                    dst[i+3] = table[v>>18]*scale;
                }
            }
            return 1;
        }
#endif
        for (size_t i = 0; i < n; ++i) {
            size_t bit = i * k, b = bit / 8;
            uint32_t v = p[b];
            if (b + 1 < bytes) v |= (uint32_t)p[b + 1] << 8;
            dst[i] = table[(v >> (bit % 8)) & (K - 1)] * scale;
        }
        return 1;
    }
    unsigned shift = 32;
    for (size_t t = K; t > 1; t >>= 1) --shift;
    for (size_t col = 0; col < n; col += g) {
        size_t bit = (n - col - g) * k, b = bit / 32 * 4;
        unsigned off = bit % 32;
        uint32_t v = word(p + b, 4, little_endian) >> off;
        if (off > 20 && b + 4 < bytes)
            v |= word(p + b + 4, 4, little_endian) << (32 - off);
        uint32_t state = v & 4095u;
        size_t idx = hash_mult ? (uint32_t)(state * hash_mult) >> shift : state;
        for (size_t i = 0; i < g; ++i) dst[col + i] = table[idx*g + i] * scale;
    }
    return 1;
}

static int prime(size_t q) {
    if (q < 2) return 0;
    for (size_t d = 2; d <= q/d; ++d) if (!(q % d)) return 0;
    return 1;
}

#if defined(__aarch64__)
/* Preserve the scalar butterfly and Paley accumulation order. */
static int arm_cpu_enabled(void) {
    const char *value = getenv("NATIVE_ARM_CPU_OPT");
    return value && !strcmp(value, "1");
}

static void rotation_butterfly_arm(float *dst, size_t step, size_t n) {
    for (size_t b = 0; b < n; b += 2*step) {
        size_t i = 0;
        for (; i+4 <= step; i += 4) {
            float32x4_t u = vld1q_f32(dst+b+i);
            float32x4_t v = vld1q_f32(dst+b+i+step);
            vst1q_f32(dst+b+i, vaddq_f32(u,v));
            vst1q_f32(dst+b+i+step, vsubq_f32(u,v));
        }
        for (; i < step; ++i) {
            float u = dst[b+i], v = dst[b+i+step];
            dst[b+i] = u+v;
            dst[b+i+step] = u-v;
        }
    }
}
#endif

/* H = Sylvester(a) tensor Paley(q+1), or ordinary Sylvester when p=1.
 * A Sylvester power can be applied directly; upstream's factor split
 * for pure powers of two represents the same matrix. */
int packed_rotation(float *dst, const float *src, const float *signs,
                    size_t n, int inverse) {
    if (!dst || !src || !signs || !n || n > SIZE_MAX/sizeof(float)) return 0;
    size_t p = n;
    while (!(p % 2)) p /= 2;
    if (p != 1) {
        /* Upstream tries successively smaller Sylvester factors. */
        while (p <= n && !(p > 1 && (p-1)%4 == 3 && prime(p-1))) {
            if (p == n) return 0;
            p *= 2;
        }
    }
    signed char *chi = NULL;
    float *tmp = NULL;
    signed char local_chi[128];
    float local_tmp[128];
    int local = 0;
#if defined(__aarch64__)
    int arm = arm_cpu_enabled();
    local = arm && p <= 128;
#endif
    if (p > 1) {
        chi = local ? local_chi : malloc(p-1);
        tmp = local ? local_tmp : malloc(p*sizeof(float));
        if (!chi || !tmp) { free(chi); free(tmp); return 0; }
        size_t q = p-1;
        memset(chi, -1, q);
        chi[0] = 0;
        /* Iterate squares modulo q without overflowing size_t. */
        size_t square = 0;
        for (size_t x = 1; x < q; ++x) {
            square = (square + 2*x - 1) % q;
            chi[square] = 1;
        }
    }
    for (size_t i = 0; i < n; ++i) dst[i] = inverse ? src[i] : src[i]*signs[i];
    for (size_t step = p; step < n; step *= 2) {
#if defined(__aarch64__)
        if (arm) {
            rotation_butterfly_arm(dst,step,n);
            continue;
        }
#endif
        for (size_t b = 0; b < n; b += 2*step) {
            for (size_t i = 0; i < step; ++i) {
                float u = dst[b+i], v = dst[b+i+step];
                dst[b+i] = u+v;
                dst[b+i+step] = u-v;
            }
        }
    }
    if (p > 1) {
        size_t q = p-1;
#if defined(__aarch64__)
        if (local) {
            /* Store cyclic coefficients contiguously to remove modulus and
             * conditional sign selection from the innermost dot products. */
            float coefficients[256];
            for (size_t j = 0; j < 2*q; ++j)
                coefficients[j] = (inverse ? -1 : 1)*chi[j%q];
            float sign = inverse ? -1.0f : 1.0f;
            for (size_t b = 0; b < n; b += p) {
                const float *row = dst+b;
                float sum = row[0];
                for (size_t j = 1; j < p; ++j) sum += sign*row[j];
                tmp[0] = sum;
                for (size_t i = 1; i < p; ++i) {
                    const float *weights = coefficients+q-i;
                    sum = row[i];
                    sum += -sign*row[0];
                    for (size_t j = 1; j < i; ++j) sum += weights[j]*row[j];
                    for (size_t j = i+1; j < p; ++j) sum += weights[j]*row[j];
                    tmp[i] = sum;
                }
                memcpy(dst+b,tmp,p*sizeof(float));
            }
        } else
#endif
        for (size_t b = 0; b < n; b += p) {
            for (size_t i = 0; i < p; ++i) {
                float sum = dst[b+i];
                for (size_t j = 0; j < p; ++j) {
                    if (i == j) continue;
                    int h = !i ? 1 : !j ? -1 : chi[(j+q-i)%q];
                    sum += (inverse ? -h : h)*dst[b+j];
                }
                tmp[i] = sum;
            }
            memcpy(dst+b, tmp, p*sizeof(float));
        }
    }
    float norm = 1.0f/sqrtf((float)n);
    for (size_t i = 0; i < n; ++i) dst[i] *= inverse ? signs[i]*norm : norm;
    if (!local) {
        free(chi);
        free(tmp);
    }
    return 1;
}

static int raw(const linear_raw_tensor *t, const char *type, size_t width,
               size_t rank, size_t a, size_t b) {
    return t->data && t->rank == rank && t->shape[0] == a &&
        (rank == 1 || t->shape[1] == b) && a <= SIZE_MAX/b &&
        a*b <= SIZE_MAX/width && t->bytes == a*b*width &&
        t->dtype[1] == type[0] && t->dtype[2] == type[1] && !t->dtype[3] &&
        (t->dtype[0] == '<' || t->dtype[0] == '>' || t->dtype[0] == '=' ||
         (width == 1 && t->dtype[0] == '|'));
}

static int little(const linear_raw_tensor *t) {
    const uint16_t one = 1;
    return t->dtype[0] == '<' || (t->dtype[0] == '=' && *(const unsigned char *)&one);
}

static float half(const linear_raw_tensor *t, size_t i) {
    uint16_t h = (uint16_t)word(t->data+2*i, 2, little(t));
    float f;
    tensor_f16_to_f32(&h, &f, 1);
    return f;
}

static int vector(const initialized_tensor *t, size_t n) {
    return t->data && t->rank == 1 && t->count == n && t->shape[0] == n;
}

typedef struct {
    const initialized_linear *p;
    size_t bytes, K, count;
    const float *table, *rot;
    float *y;
} linear_rows;

static int linear_range(void *context, size_t begin, size_t end, float *row) {
    const linear_rows *work = context;
    const initialized_linear *p = work->p;
    for (size_t r = begin; r < end; ++r) {
        packed_row_decode(p->codes.data+r*work->bytes,p->n,p->k,p->g,work->K,
                          (uint32_t)p->hash_mult,little(&p->codes),work->table,1,row);
        float scale = half(&p->scales,r);
        for (size_t i = 0; i < work->count; ++i) {
            const float *xr = work->rot+i*p->n;
            float sum = 0;
            for (size_t j = 0; j < p->n; ++j) sum += row[j]*xr[j];
            work->y[i*p->m+r] = sum*scale;
        }
    }
    return 1;
}

int packed_linear_forward(const initialized_linear *p, const float *x,
                          size_t tokens, float *y) {
    if (!p || !x || !y || !p->m || !p->n || !tokens ||
        tokens > SIZE_MAX/sizeof(float)/p->n || tokens > SIZE_MAX/sizeof(float)/p->m ||
        !memchr(p->format, 0, sizeof(p->format))) return 0;
    int lm6 = !strcmp(p->format,"lm6"), lm8 = !strcmp(p->format,"lm8");
    int ht2 = !strcmp(p->format,"ht2"), ht3 = !strcmp(p->format,"ht3");
    int rtr4 = !strcmp(p->format,"rtr4"), lm = lm6 || lm8;
    if (!(lm || ht2 || ht3 || rtr4) ||
        (lm && (p->k != (size_t)(lm6 ? 6 : 8) || p->g || p->K || p->hash_mult)) ||
        (ht2 && (p->k != 2 || p->g != 4 || p->K != 512 || p->hash_mult != UINT32_C(2654435761))) ||
        (ht3 && (p->k != 3 || p->g != 2 || p->K != 1024 || p->hash_mult != UINT32_C(2654435761))) ||
        (rtr4 && (p->k != 4 || p->g != 1 || p->K != 4096 || p->hash_mult))) return 0;
    size_t K = lm ? (size_t)1 << p->k : p->K;
    if (!row_layout(p->n,p->k,p->g,K,(uint32_t)p->hash_mult) ||
        !vector(&p->signs_in,p->n) || (p->out_rot && !vector(&p->signs_out,p->m)) ||
        !raw(&p->scales,"f2",2,1,p->m,1)) return 0;
    size_t bytes = p->n*p->k/8;
    if (p->m > SIZE_MAX/bytes) return 0;
    if (lm ? (!raw(&p->codes,"u1",1,1,p->m*bytes,1) || !vector(&p->levels,K)) :
        (!raw(&p->codes,"u4",4,2,p->m,bytes/4) ||
         !raw(&p->lut,"f2",2,p->g == 1 ? 1 : 2,K,p->g))) return 0;
    /* Reuse each decoded weight row across a bounded tile of prompt tokens.
     * Keep scratch proportional to the input width even for long prompts. */
    const size_t tile_tokens = tokens < 8 ? tokens : 8;
    float *table = lm ? p->levels.data : malloc(K*p->g*sizeof(float));
    float *rot = malloc(tile_tokens*p->n*sizeof(float)), *row = malloc(p->n*sizeof(float));
    int ok = 0;
    if (!table || !rot || !row) goto done;
    if (!lm) for (size_t i = 0; i < K*p->g; ++i) table[i] = half(&p->lut,i);
    for (size_t t = 0; t < tokens;) {
        size_t count = tokens - t < tile_tokens ? tokens - t : tile_tokens;
        for (size_t i = 0; i < count; ++i)
            if (!packed_rotation(rot+i*p->n,x+(t+i)*p->n,p->signs_in.data,p->n,0)) goto done;
        linear_rows work = {p, bytes, K, count, table, rot, y+t*p->m};
        if (!packed_rows_run(p->m,p->n,row,linear_range,&work)) goto done;
        if (p->out_rot)
            for (size_t i = 0; i < count; ++i) {
                float *yr = y+(t+i)*p->m;
                if (!packed_rotation(yr,yr,p->signs_out.data,p->m,1)) goto done;
            }
        t += count;
    }
    ok = 1;
done:
    if (!lm) free(table);
    free(rot);
    free(row);
    return ok;
}
