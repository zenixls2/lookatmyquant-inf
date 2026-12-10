#ifndef NATIVE_DSPARK_METAL_H
#define NATIVE_DSPARK_METAL_H
#include <stdint.h>
#include "native_dspark_coreml.h"
/* CPU-only checkpoint geometry validation; never creates a Metal device. */
int native_dspark_validate_checkpoint(const char *config, const char *weights);
#ifdef __OBJC__
#import <Metal/Metal.h>
typedef struct native_dspark native_dspark;
/* Single exclusive session. Capacity is the maximum committed length;
 * global layer retains all history. Original BF16 checkpoint only. */
native_dspark *native_dspark_create(id<MTLDevice> device, id<MTLLibrary> library,
                                    const char *config, const char *weights, uint32_t capacity);
void native_dspark_free(native_dspark *draft);
void native_dspark_reset(native_dspark *draft);
/* Committed taps FP32 [rows,4,2304], start must equal committed length.
 * Caller submits/waits, then calls finish_push to publish the append. */
int native_dspark_encode_push(native_dspark *, id<MTLCommandBuffer>, id<MTLBuffer> taps,
                              uint32_t rows, uint32_t start);
int native_dspark_finish_push(native_dspark *, int success);
/* Anchor embedding FP32 [2304]; masks stored in checkpoint. Full block of
 * eight bidirectional rows is always computed. Resets recurrent state. */
int native_dspark_encode_backbone(native_dspark *, id<MTLCommandBuffer>, id<MTLBuffer> anchor);
/* Called after the anchor and committed context GPU producers complete. */
int native_dspark_coreml_backbone(native_dspark *, native_dspark_coreml *, id<MTLBuffer> anchor);
/* Borrow full backbone FP32 [8,2304] (valid through next backbone). */
id<MTLBuffer> native_dspark_backbone_hidden(native_dspark *draft);
/* Borrow latest committed FP32 Markov context after push completion. */
id<MTLBuffer> native_dspark_markov_context(native_dspark *draft);
/* step=1..7, previous token uint32 at byte zero; recurrent state stays GPU
 * resident. Output FP32 [2304] for native_target_checkpoint_draft_pick. */
int native_dspark_encode_step(native_dspark *, id<MTLCommandBuffer>, uint32_t step,
                              id<MTLBuffer> previous, id<MTLBuffer> hidden);
#endif
#endif
