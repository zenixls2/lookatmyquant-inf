#ifndef PACKED_MOE_REGION_H
#define PACKED_MOE_REGION_H

#include "expert_init.h"
#include "moe_router_init.h"
#include "native_conv_metal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Direct Metal region: normalized FP32 hidden -> FP32 weighted expert sum.
 * Decoder normalization, convolution and residual are outside this API.
 * Fixed geometry H=2304, I=1152, E=128, K=8.
 * Device, command and buffer arguments are bridged Objective-C objects.
 * Create functions return owned handles (NULL on failure).
 * Layer creation snapshots all host weights; no source lifetime dependency.
 * Legacy 18-group maps use HT/RTR formats 0..6. Whole-expert maps
 * support scalar RTR (including periodic rates and RTR5) and NVFP4.
 * Whole-expert projections bypass the row-group tuning switches below.
 * Layers retain their pipeline set, and workspaces are independent of layers.
 * NATIVE_METAL_T1_MOE=1 at pipeline creation selects direct routed packed
 * projections for one token, using expanded RTR lookup tables and FP32
 * dot products. Multi-token execution retains the original plan.
 * NATIVE_METAL_MOE_RTR23_PAIR_PIPELINE=1 also selects direct T1 and adds
 * one-pair register lookahead for RTR2/RTR3 only.
 * NATIVE_METAL_MOE_REGISTER_DOUBLE_BUFFER=1 selects direct T1 with
 * one packed-fragment lookahead across rows and columns and scale
 * lookahead on the first column. It supports either T1 geometry.
 * NATIVE_METAL_MOE_ALIGNED_LOOKAHEAD=1 selects aligned packed-fragment
 * lookahead across rows and columns, =2 restricts it to rows. Both retain
 * original scale loading and take precedence over REGISTER_DOUBLE_BUFFER.
 * NATIVE_METAL_MOE_ADDRESS_INDUCTION=1 hoists the packed word offset
 * and lane-invariant alignment in direct T1, optionally with aligned
 * lookahead. Takes precedence over REGISTER_DOUBLE_BUFFER.
 * NATIVE_METAL_MOE_INTERLEAVED_LOOKAHEAD=1 carries aligned uint4 packed
 * fragments across columns on either word-interleaved direct T1 side.
 * Mode 2 aligns the four-row vector once per column without lookahead.
 * NATIVE_METAL_MOE_INTERLEAVED_HT_GROUP_MAJOR=1 streams each HT activation
 * group across the four interleaved rows in direct T1, retaining ordered
 * FP32 additions. It has no effect on RTR or row-major sides.
 * NATIVE_METAL_MOE_INTERLEAVED_HT_VECTOR_INPUT=1 loads each activation
 * group as float4 (HT1/2) or float2 (HT3) in that group-major path.
 * NATIVE_METAL_MOE_INTERLEAVED_RTR_GROUP_MAJOR=1 streams RTR triples,
 * pairs or scalar weights across four interleaved rows in direct T1,
 * retaining expanded LUT semantics and ordered FP32 additions.
 * Row-major sides and alternate RTR arithmetic schedules are unchanged.
 * NATIVE_METAL_MOE_RTR1_SCALAR_TAIL=1 appends the original 8KiB RTR1
 * scalar LUT to the direct T1 triple table for dense tail accesses.
 * NATIVE_METAL_MOE_RTR1_INTERLEAVED_PAIR_LOAD=1 exchanges four-row RTR1
 * packed words between adjacent lanes on interleaved direct T1 sides.
 * Interleaved lookahead and RTR group-major retain precedence.
 * NATIVE_METAL_T1_MOE_GU_STRIPE_ROUTE=1 caches interleaved GU route
 * keys during the existing persistent geometry HT selection pass.
 * Other geometries, down projections and masks without that pass
 * retain their original route lookup.
 * NATIVE_METAL_MOE_REUSE4=1 selects adaptive scalar/pair/four-row register
 * reuse for multi-token paired regions. Single-token visits are unchanged.
 * NATIVE_METAL_MOE_MATRIX8=1 selects experimental eight-input SIMD matrix
 * projection for paired multi-token regions, overriding REUSE4. It uses
 * original packed weights and FP32 operands but changes accumulation order.
 */
typedef struct packed_moe_region_pipelines packed_moe_region_pipelines;
typedef struct packed_moe_region_layer packed_moe_region_layer;
typedef struct packed_moe_region_workspace packed_moe_region_workspace;

packed_moe_region_pipelines *packed_moe_region_pipelines_create(void *device);
/* Opt-in SIMD matrix Paley rotation with the checkpoint's FP16 boundary. */
packed_moe_region_pipelines *packed_moe_region_pipelines_create_with_rotation(
    void *device, int matrix);
void packed_moe_region_pipelines_free(packed_moe_region_pipelines *);
packed_moe_region_layer *packed_moe_region_layer_create(
    const packed_moe_region_pipelines *, const expert_init *,
    const expert_fallback_view *, const moe_router_init *, const fast_router_init *);
void packed_moe_region_layer_free(packed_moe_region_layer *);
packed_moe_region_workspace *packed_moe_region_workspace_create(
    const packed_moe_region_pipelines *, size_t max_tokens);
void packed_moe_region_workspace_free(packed_moe_region_workspace *);

/* Append to an uncommitted caller-owned command buffer with retained references.
 * Input/output buffers must have at least tokens*2304 float32 values from
 * offset zero. tokens is 1..max_tokens (max 8). Buffers must use tracked hazards.
 * Input and output may be the same buffer; input is consumed before reduction.
 * Workspace can be reused for successive regions in one command buffer, or
 * serially on the same queue; concurrent in-flight work on different queues
 * must use separate workspaces. Caller serializes host encoding.
 * Does not commit, wait, inspect buffer contents, or modify decoder state.
 * On failure discard the entire command buffer (possibly partially encoded).
 * paired=0 device scalar control; paired=1 device paired compaction.
 * Rotation is selected at pipeline creation; the default uses FP32 rotation.
 * The router's SIMD reduction order can differ from MLX.
 */
int packed_moe_region_encode(const packed_moe_region_layer *,
    packed_moe_region_workspace *, void *command, void *hidden, void *output,
    size_t tokens, float gate_cap, float up_cap, int paired);

/* Single-token static residual convolution, committing raw history suffix.
 * Same command ownership and discard-on-failure contract as the region.
 * Buffers are offset-zero, distinct, tracked, and sized by native_conv_sizes. */
int packed_moe_region_encode_conv_t1(const packed_moe_region_layer *,
    packed_moe_region_workspace *, void *command, void *hidden,
    size_t tokens, float gate_cap, float up_cap, int paired,
    native_conv_config config, void *history, void *weight, void *residual, void *output);

#ifdef __cplusplus
}
#endif
#endif
