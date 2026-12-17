# Architecture

## Shared Metal operators

Inkling and Qwen4 compile the same operator source into their own pipelines.
Each model still owns its checkpoint layout, tensor bindings, cache lifetime
and order of operations. The compiler specializes the inner loops for the
model's shape and precision. No model switch runs inside a token loop.

| Shared source | Inkling | Qwen4 |
|---|---|---|
| [Gate projection and top-k](../lamq_router.metalh) | 2304 inputs, 128 experts, one or two rows per SIMD group, FP16 rounding | 2048 inputs, 256 experts, BF16 operands, four columns per lane |
| [Activation and mixing](../lamq_moe.metalh) | Clipped gate and up values, FP32 output, optional fused convolution | BF16 intermediates and an extra BF16 rounding before adding the shared branch |
| [SIMD Hadamard rotation](../lamq_rotation.metalh) | Router, dense and packed expert rotations | Optimized HC projection and fused expert rotations in the SIMD build |
| [Packed bit windows](../lamq_quant.metalh) | Embedding, vocabulary head and dense projections | Embedding and vocabulary head |
| [Greedy reduction](../lamq_greedy.metalh) | Reduce each bucket after softcapping, then merge winners | Restore vocabulary order and reduce twice, also used for MTP proposals |
| [Metal backend](../lamq_metal.h) | Pipeline creation for the packed MoE region and safe math for dense and vocabulary kernels | Safe compilation options, kernel requirements and tracked buffer dispatch |

For example, the router assigns each lane experts spaced 32 apart. The
winning key comes from a SIMD maximum. A SIMD minimum breaks ties by
expert ID. Inkling ranks the sigmoid score plus a bias, then weights the
winner with the original sigmoid score. Qwen4 ranks the rounded softmax
probabilities and can skip renormalization. Keeping keys separate from
scores lets both models use the same selector. An optimization to that
selector reaches the two models on the next rebuild.

The rotation helper handles aligned groups of 1, 2, 4, 8, 16 or 32 lanes.
Each stage exchanges values with a neighboring lane. The lower lane adds
the two values and the upper lane subtracts the higher value from the lower
one. Inkling uses a scalar per lane. Qwen4 also passes pairs and groups
of four floats through the same code. Each caller controls the layout for
larger transforms, sign bits and normalization.

### Adding a model

1. Map checkpoint tensors into the model's graph. Specify the data type,
   packed row layout, output rounding and dispatch grid for each operation.
   Reuse an existing operator wherever those contracts agree.
2. Include the relevant `lamq_*.metalh` file in a thin Metal entry point.
   For instance, `lamq_route_topk<64,4>` takes two keys and two scores per
   lane for a 64-expert, four-winner layer. Each token uses one 32-lane
   SIMD group for selection. The [compile fixture](../tests/shared/test_lamq_ops.py)
   exercises this third geometry without a checkpoint or a new runtime.
3. Use `lamq_shader_source` for runtime source compilation or include the
   same header directly in a C string initializer. The offline builder
   ships the headers alongside the Metal files. Register new shared headers
   in [the runtime include table](../lamq_shader_source.h). Update the
   affected hashes in `experimental/qwen4_simd/inputs.json` for isolated
   Qwen4 builds. Existing binaries retain their previous kernels.
4. Describe the pipeline's thread count and SIMD width with `LamqKernel`.
   Use `lamq_encode_tracked` for disjoint whole buffers with no offsets.
   Keep specialized encoding for subranges, aliased buffers, barriers,
   fused stages or custom cache transactions.
5. Test the scalar numerical contract, compile the embedded and offline
   shaders, then compare generated IDs against the model's own reference.
   Keep benchmarks separate for different router weights and cache policies.

Run the CPU and offline Metal tests with `python3 -B -m tests.shared.test_lamq_ops`.
On an idle Apple GPU, add `--gpu` to compare the SIMD and serial selectors
and exercise both Inkling row schedules. The full Inkling vocabulary fixture
is available through `python3 -B -m tests.inkling.test_native_target_roots_metal --gpu`.

The shared window reader handles bounded word reads. Specialized trellis
tiles, complete attention kernels, the Qwen4 verifier and the Inkling loop
scheduler still have separate implementations.

## Inkling execution path

| Component | Entry points |
|---|---|
| Checkpoint loading and model metadata | `initialized_model.c`, `model_weights.c`, `tensor_store.c` |
| Owned Metal target | `native_target_checkpoint.h`, `native_target_checkpoint.m` |
| Logical loop traversal | `native_model_schedule.c`, `native_metal_schedule.c` |
| GPU execution and transactions | `native_model_metal.m`, `native_decoder_layer_metal.m` |
| Packed linear projections | `native_dense_projection_metal.m`, `native_dense_dot_shader.h` |
| Packed expert routing and computation | `packed_moe_region.m`, `native_moe_packed_math.h` |
| Attention and cache | `native_kv_metal.m`, `native_kv_metal.metal`, `native_ssd_slot.c` |
| Convolution | `native_conv_metal.h`, `native_conv_metal.metal` |
| Embedding, vocabulary head and greedy pick | `native_target_roots_metal.m`, `native_acceptance.metal` |
| Draft models | `native_dspark_metal.*`, `native_dflash2*` |
| Native HTTP and tokenizer | `native_owned_http_backend.m`, `native_http_server.m`, `native_tokenizer/` |

The target loads checkpoint metadata and immutable packed tensors, creates
device bindings and workspaces, and encodes the logical layer visits into Metal
command buffers. Intermediate activations remain on the device. Host
synchronization occurs at command completion, rather than between layers.

## Ownership and scheduling

The model has physical layers and logical visits through shared weights.
Shared loop KV slots have transient writers and final committed writers;
convolution state is tracked by logical visit. The schedule batches independent
prefix/suffix regions while recurrent visits preserve token order.

Cache transactions stage writes, validate the accepted prefix, then publish
committed lengths. Rejected speculative tails must not become logically
visible. Convolution uses a bounded ring sized for the history and maximum
transaction width. Absolute positions remain distinct from physical ring
indices. See `native_inference_cache.h`, `native_model_metal.h`, and
`native_conv_metal.h` for ownership contracts.

The HTTP backend uses a single active decoder, resets logical state per
request, and skips vocabulary projection for intermediate prompt chunks.
Speculative execution is available in the checkpoint benchmark, separately
from HTTP serving.

## SSD cache

Global FP16 history can be archived in eight-token pages. Recent pages remain
in a bounded GPU ring; retained sink pages avoid repeated disk reads. Staging
is query-independent and completed before the model command, avoiding
per-layer CPU synchronization. Sliding attention and convolution retain their
own state. Evicting historical pages changes the attention approximation:
memory savings do not imply numerical equivalence.

## Kernel settings

`native_kernel_config.json` is the serial profile. The speculative profile
overrides three options for serial-order attention and batched projections.
The SSD profile overrides ordered split-K and retained-sink settings.
The launcher merges profile overrides into the serial defaults and exports
them to the native process; explicit JSON settings override inherited flags.
