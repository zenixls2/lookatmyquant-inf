#ifndef NATIVE_DFLASH2_H
#define NATIVE_DFLASH2_H
#include <stddef.h>
#include <stdint.h>

/* CPU reference for the original Inkling DFlash2 BF16 checkpoint. */
enum { DFLASH2_HIDDEN = 2304, DFLASH2_TAPS = 4, DFLASH2_BLOCK = 8,
       DFLASH2_VOCAB = 201024, DFLASH2_VALID_VOCAB = 200058,
       DFLASH2_MASK = 200056 };
typedef struct native_dflash2 native_dflash2;
/* Returns NULL if config or checkpoint geometry is incompatible. */
native_dflash2 *native_dflash2_open(const char *config, const char *weights);
/* Optional Metal backbone; quantize selects affine group64 packed weights. */
native_dflash2 *native_dflash2_open_metal(const char *config, const char *weights,
                                          const char *library, int quantize);
void native_dflash2_close(native_dflash2 *model);
void native_dflash2_reset(native_dflash2 *model);
/* Append contiguous committed taps [rows,4,2304]. Context is bounded to
 * the newest window; proposal rows are never committed. Returns 1 on success. */
int native_dflash2_push(native_dflash2 *model, const float *taps,
                         size_t rows, uint64_t start);
/* Full bidirectional eight-row block of normalized target embeddings,
 * including anchor and seven mask embeddings. Outputs [8,2304]. */
int native_dflash2_hidden(native_dflash2 *model, const float *embeddings,
                           float *hidden);
/* Greedy selector; target supplies raw token-ID ordered logits [cap,201024]
 * and hidden rows 1..cap from the full proposal. Output excludes anchor. */
int native_dflash2_select(native_dflash2 *model, const float *hidden,
                           const float *logits, size_t cap, uint32_t anchor,
                           uint32_t *ids);
/* Native BF16 checkpoint projection, FP32 input and output. */
int native_dflash2_project(native_dflash2 *model, const char *name,
                            const float *input, size_t rows, float *output);
#endif
