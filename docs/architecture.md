# Architecture

## Execution path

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
