#ifndef NATIVE_DECODER_LAYER_CHECKPOINT_H
#define NATIVE_DECODER_LAYER_CHECKPOINT_H
#include "native_decoder_layer_metal.h"
#include "initialized_model.h"

/* Host-only geometry, validated against the checkpoint's six packed linears.
 * Metadata starts at an empty prefix. A recurrent visit can reuse the KV
 * transaction and buffers while owning distinct convolution transactions. */
typedef struct {
    native_dense_projection_config projection[NLP_COUNT];
    native_attention_prep_config prep;
    native_kv_config kv;
    native_conv_config conv[NLC_COUNT];
    float gate_cap, up_cap;
} native_layer_checkpoint_plan;

int native_layer_checkpoint_plan_init(native_layer_checkpoint_plan *,
    const initialized_model *, size_t layer, const decoder_linears *,
    uint32_t max_tokens, uint32_t capacity);

#ifdef __OBJC__
/* Owners retain all backing resources. No command submission. Shader libraries
 * are the compiled native_attention_prep, native_kv, and native_conv sources.
 * Dense and packed MoE libraries are compiled internally. */
typedef struct native_layer_checkpoint_pipelines native_layer_checkpoint_pipelines;
typedef struct native_layer_checkpoint_weights native_layer_checkpoint_weights;
typedef struct native_layer_checkpoint_scratch native_layer_checkpoint_scratch;
native_layer_checkpoint_pipelines *native_layer_checkpoint_pipelines_create(
    id<MTLDevice>, id<MTLLibrary> attention, id<MTLLibrary> kv, id<MTLLibrary> conv);
void native_layer_checkpoint_pipelines_free(native_layer_checkpoint_pipelines *);
const native_layer_metal_pipelines *native_layer_checkpoint_pipeline_view(
    const native_layer_checkpoint_pipelines *);
/* Snapshots all weights; model may be freed after successful creation. */
native_layer_checkpoint_weights *native_layer_checkpoint_weights_create(
    const native_layer_checkpoint_pipelines *, const initialized_model *, size_t layer,
    uint32_t max_tokens, uint32_t capacity);
void native_layer_checkpoint_weights_free(native_layer_checkpoint_weights *);
const native_layer_checkpoint_plan *native_layer_checkpoint_weights_plan(
    const native_layer_checkpoint_weights *);
/* Scratch and MoE workspace are independent of history. Caller supplies the
 * two KV and four convolution history buffers per physical visit. Owners must
 * remain alive through completion; scratch can be reused serially. */
native_layer_checkpoint_scratch *native_layer_checkpoint_scratch_create(
    const native_layer_checkpoint_pipelines *, const native_layer_checkpoint_plan *);
void native_layer_checkpoint_scratch_free(native_layer_checkpoint_scratch *);
int native_layer_checkpoint_bind(native_layer_metal_bindings *,
    const native_layer_checkpoint_weights *, native_layer_checkpoint_scratch *,
    id<MTLBuffer> const kv_history[2], id<MTLBuffer> const conv_history[NLC_COUNT], int paired);
int native_layer_checkpoint_bind_tiered(native_layer_metal_bindings *,
    const native_layer_checkpoint_weights *, native_layer_checkpoint_scratch *,
    id<MTLBuffer> const kv_history[2], id<MTLBuffer> const cold[2], native_kv_tiers,
    id<MTLBuffer> const conv_history[NLC_COUNT], int paired);
int native_layer_checkpoint_bind_ssd(native_layer_metal_bindings *,
    const native_layer_checkpoint_weights *, native_layer_checkpoint_scratch *,
    id<MTLBuffer> const kv_history[2], const native_layer_ssd_history *,
    id<MTLBuffer> const conv_history[NLC_COUNT], int paired);
#endif
#endif
