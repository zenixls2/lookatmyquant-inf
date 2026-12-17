# Native Metal API integration

The owned checkpoint interface is declared in
[`native_target_checkpoint.h`](../native_target_checkpoint.h) and
[`native_model_checkpoint.h`](../native_model_checkpoint.h). It is a
C-style interface to Metal objects, callable from Objective-C or
Objective-C++. Build clients with ARC and link the two checkpoint dylibs,
Foundation, and Metal. The benchmark in
[`tools/benchmarks/bench_native_target_checkpoint.m`](../tools/benchmarks/bench_native_target_checkpoint.m)
is the canonical complete example.

## Initialization

1. Load `initialized_model` using `initialized_model_load`.
2. Create an `MTLDevice` and a command queue.
3. Load the generated `native_acceptance`, `native_decoder_metal`,
   `native_attention_prep_metal`, `native_kv_metal`, and `native_conv_metal`
   libraries from the build directory.
4. Call `native_target_checkpoint_create` for root weights, pipelines,
   token IDs, and greedy picks. Call `native_model_checkpoint_create`
   for layer bindings, cache capacity, and decoder scratch. Set the
   maximum transaction width and shared-loop option consistently.
5. Release the host model when both owners have been successfully created.

Owners have reusable workspaces and support one in-flight encode each.
They must outlive all command buffers that use their resources.

## Encode, submit, finish

For a serial decode or prompt chunk:

```objc
// target, decoder and queue are initialized owners. tokens contains rows IDs.
memcpy(native_target_checkpoint_ids(target).contents, tokens,
       rows * sizeof(int32_t));
id<MTLCommandBuffer> command = [queue commandBuffer];
if (!native_target_checkpoint_encode(target, decoder, command, rows, NULL)) {
    // Discard the unsubmitted command; follow the failure contract in the header.
    return 0;
}
[command commit];
[command waitUntilCompleted];
if (command.status != MTLCommandBufferStatusCompleted) {
    native_target_checkpoint_finish(target, 0);
    return 0;
}
const int32_t *picks = native_target_checkpoint_picks(target).contents;
// Read or copy picks before the next encode.
if (!native_target_checkpoint_finish(target, rows))
    return 0;
```

For intermediate prompt chunks, use `native_target_checkpoint_encode_prefill`
instead; it appends cache state without generating vocabulary logits.
Use `native_target_checkpoint_encode_logits` with a suitably sized FP32
Metal buffer to export all evaluated rows. Only read shared results after
successful command completion.

Speculative verification passes an acceptance configuration and commits only
the validated prefix with `native_target_checkpoint_finish`. An accepted
count of zero cancels a staged transaction. The committed position is available
via `native_model_checkpoint_position`.

After finishing outstanding transactions, `native_model_checkpoint_reset`
discards the logical prefix while retaining allocations and weights. Stale
physical rows are invisible to the next request. Free both owners when idle.

## Memory diagnostics

`native_model_checkpoint_kv_memory` reports logical Metal KV buffer lengths,
including sliding/global allocations, SSD ring and staging allocations,
and cumulative archive read/write counts. These are not physical RSS or
unified-memory residency measurements. Use OS memory statistics separately.

The model and target APIs are research interfaces; their ABI may change.
The `native_api.h` header also defines the older MLX-backed interface used
by historical comparison tools, which is outside the standalone build.
