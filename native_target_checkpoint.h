#ifndef NATIVE_TARGET_CHECKPOINT_H
#define NATIVE_TARGET_CHECKPOINT_H
#include "native_target_metal.h"
#include "initialized_model.h"

typedef struct {
    native_target_embedding_config embedding;
    native_target_head_config head;
    size_t code_words, scales, levels, max_bucket_rows;
} native_target_checkpoint_plan;

/* Host-only plan from the existing checkpoint constructors. The embedding
 * vocabulary may be larger than the output head vocabulary. Acceptance
 * operates on the head vocabulary (previously emitted and predicted IDs). */
int native_target_checkpoint_plan_init(native_target_checkpoint_plan *dst,
    const initialized_model *model, uint32_t max_rows);

#ifdef __OBJC__
#include "native_model_checkpoint.h"
typedef struct native_target_checkpoint native_target_checkpoint;
/* Owns root pipelines, uploaded immutable weights and reusable root scratch,
 * including shared IDs, picks, EOS and acceptance plan. The source model may
 * be freed after upload. acceptance_library contains native_acceptance.
 * Keep the owner alive and exclusive through command completion/finish. */
native_target_checkpoint *native_target_checkpoint_create(id<MTLDevice> device,
    id<MTLLibrary> acceptance_library, const initialized_model *model,
    uint32_t max_rows, const int32_t *eos, uint32_t eos_count);
void native_target_checkpoint_free(native_target_checkpoint *owner);
const native_target_checkpoint_plan *native_target_checkpoint_get_plan(const native_target_checkpoint *owner);
id<MTLBuffer> native_target_checkpoint_ids(const native_target_checkpoint *owner);
id<MTLBuffer> native_target_checkpoint_picks(const native_target_checkpoint *owner);
/* Borrow the model views separately; these must outlive the command too.
 * All three destination views are unchanged on failure. */
int native_target_checkpoint_bind(const native_target_checkpoint *owner,
    const native_model_metal_pipelines *model_pipelines,
    const native_model_metal_bindings *model_bindings,
    const native_model_metal_workspace *model_workspace,
    native_target_metal_pipelines *pipelines, native_target_metal_bindings *bindings,
    native_target_metal_workspace *workspace);
/* config.eos_count must match the uploaded list; config.rows <= max_rows.
 * The shared output is readable only after successful command completion. */
int native_target_checkpoint_acceptance(const native_target_checkpoint *owner,
    native_acceptance_config config, native_target_metal_acceptance *dst);
/* Encode using the separately owned model, on a single retained command.
 * IDs and picks are the owner's shared buffers. Discard command on failure.
 * Finish through this API before reusing either owner. The caller alone
 * submits, waits and selects the accepted prefix (zero to cancel). */
int native_target_checkpoint_encode(native_target_checkpoint *owner,
    native_model_checkpoint *model, id<MTLCommandBuffer> command, uint32_t rows,
    const native_acceptance_config *acceptance);
/* Prompt-only forward: append cache rows without projecting vocabulary logits. */
int native_target_checkpoint_encode_prefill(native_target_checkpoint *owner,
    native_model_checkpoint *model, id<MTLCommandBuffer> command, uint32_t rows);
/* Diagnostic full-model split execution, including target head/acceptance on
 * the returned FINAL command. See model split contract. prefill!=0 skips the
 * head and requires acceptance==NULL and full_logits==nil. Submitted prefixes
 * are drained on failure, and zero acceptance cancels every transaction. */
int native_target_checkpoint_encode_split(native_target_checkpoint *owner,
    native_model_checkpoint *model, id<MTLCommandBuffer> initial_command,
    id<MTLCommandQueue> queue, uint32_t rows,
    const native_acceptance_config *acceptance, id<MTLBuffer> full_logits, int prefill,
    native_model_split_ready_fn ready, void *user,
    id<MTLCommandBuffer> __strong *final_command);
/* Optional tracked, distinct caller-owned FP32 [rows,head.vocabulary] output.
 * All evaluated rows are exported (including any subsequently rejected rows).
 * Read only after successful command completion. NULL/nil preserves greedy path. */
int native_target_checkpoint_encode_logits(native_target_checkpoint *owner,
    native_model_checkpoint *model, id<MTLCommandBuffer> command, uint32_t rows,
    const native_acceptance_config *acceptance, id<MTLBuffer> full_logits);
int native_target_checkpoint_finish(native_target_checkpoint *owner, uint32_t accepted);
/* Standalone draft roots: encode on an otherwise empty retained command.
 * Caller fills IDs or FP32 hidden and reads shared output after completion.
 * No target cache mutation. The head exports raw token-ID ordered logits. */
int native_target_checkpoint_draft_embedding(native_target_checkpoint *, id<MTLCommandBuffer>,
    uint32_t rows, id<MTLBuffer> output);
int native_target_checkpoint_draft_head(native_target_checkpoint *, id<MTLCommandBuffer>,
    uint32_t rows, id<MTLBuffer> hidden, id<MTLBuffer> logits);
/* Single-row draft argmax with a caller-owned GPU token buffer. May be
 * chained with subsequent drafter steps in the same command buffer. */
int native_target_checkpoint_draft_pick(native_target_checkpoint *, id<MTLCommandBuffer>,
    id<MTLBuffer> hidden, id<MTLBuffer> token);
#endif
#endif
