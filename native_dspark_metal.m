#include "native_dspark_metal.h"
#include "native_stage_counters.h"
#include "checkpoint_json.h"
#include "tensor_store.h"
#import <Foundation/Foundation.h>
#include <math.h>
#include <string.h>

enum { H = 2304, B = 8, Q = 3072, K = 1024, F = 9216, R = 256, N = 3, CHUNK = 256 };
struct native_dspark {
    __strong id<MTLDevice> device;
    __strong NSMutableDictionary<NSString *, id<MTLBuffer>> *weights, *work;
    __strong NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes;
    __strong NSArray<id<MTLBuffer>> *keys, *values, *alpha;
    uint32_t capacity, count, pending, next_step;
};
static NSString *layer(unsigned i, NSString *suffix) {
    return [NSString stringWithFormat:@"layers.%u.%@", i, suffix];
}
static id<MTLBuffer> alloc(native_dspark *d, size_t count) {
    return [d->device newBufferWithLength:count * sizeof(float)
                                  options:MTLResourceStorageModeShared];
}
static BOOL matches(json_object *o, const char *key, const char *literal) {
    json_object *v = NULL, *e = json_tokener_parse(literal);
    BOOL ok = e && json_object_object_get_ex(o, key, &v) && json_object_equal(v, e);
    if (e)
        json_object_put(e);
    return ok;
}
static BOOL config_ok(const char *path) {
    json_object *root = checkpoint_json_load(path), *m = NULL, *t = NULL;
    BOOL ok =
        root && json_object_object_get_ex(root, "mtp_config", &m) &&
        json_object_object_get_ex(root, "text_config", &t) && matches(m, "hidden_size", "2304") &&
        matches(m, "num_hidden_layers", "3") && matches(m, "block_size", "8") &&
        matches(m, "head_dim", "128") && matches(m, "num_attention_heads", "24") &&
        matches(m, "num_key_value_heads", "8") && matches(m, "intermediate_size", "9216") &&
        matches(m, "markov_rank", "256") && matches(m, "markov_head_type", "\"rnn_hidden\"") &&
        matches(m, "local_layer_ids", "[0,2]") && matches(m, "sliding_window_size", "1024") &&
        matches(m, "target_layer_ids", "[5,23,41,48]") && matches(m, "rope_theta", "1000000.0") &&
        matches(m, "rms_norm_eps", "0.000001") && matches(m, "q_bias", "false") &&
        matches(m, "o_bias", "false") && matches(t, "vocab_size", "201024");
    if (root)
        json_object_put(root);
    return ok;
}
static BOOL weight(native_dspark *d, const tensor_store *s, NSString *name, size_t a, size_t b) {
    const tensor *t = tensor_store_find(s, name.UTF8String);
    if (!t || strcmp(t->dtype, "BF16") || t->rank != (b ? 2 : 1) || t->shape[0] != a ||
        (b && t->shape[1] != b))
        return NO;
    if (!d)
        return YES;
    id<MTLBuffer> w = [d->device newBufferWithBytes:t->data
                                             length:t->bytes
                                            options:MTLResourceStorageModeShared];
    if (!w)
        return NO;
    d->weights[name] = w;
    return YES;
}
static float bf_value(uint16_t v) {
    uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static BOOL load(native_dspark *d, const char *path) {
    tensor_store s = {0};
    BOOL ok = NO;
    if (!tensor_store_safetensors(&s, path))
        return NO;
#define W(name, a, b)                                                                              \
    if (!weight(d, &s, name, a, b))                                                                \
    goto done
    W(@"fuse_weight", 4, 4);
    W(@"mask_embed", H, 0);
    W(@"norm.weight", H, 0);
    W(@"markov_head.dflare_norm.weight", H, 0);
    W(@"markov_head.markov_w1.weight", 201024, R);
    W(@"markov_head.rnn_proj.weight", 3 * R, 2 * R + 2 * H);
    W(@"markov_head.rnn_proj.bias", 3 * R, 0);
    W(@"markov_head.hidden_out.weight", H, R);
    W(@"markov_head.hidden_out.bias", H, 0);
    for (unsigned i = 0; i < N; ++i) {
        W(layer(i, @"dflare_norm.weight"), H, 0);
        W(layer(i, @"input_layernorm.weight"), H, 0);
        W(layer(i, @"post_attention_layernorm.weight"), H, 0);
        W(layer(i, @"self_attn.q_norm.weight"), 128, 0);
        W(layer(i, @"self_attn.k_norm.weight"), 128, 0);
        W(layer(i, @"self_attn.k_norm_ctx.weight"), 128, 0);
        W(layer(i, @"self_attn.q_proj.weight"), Q, H);
        W(layer(i, @"self_attn.k_proj.weight"), K, H);
        W(layer(i, @"self_attn.v_proj.weight"), K, H);
        W(layer(i, @"self_attn.k_proj_ctx.weight"), K, H);
        W(layer(i, @"self_attn.v_proj_ctx.weight"), K, H);
        W(layer(i, @"self_attn.o_proj.weight"), H, Q);
        W(layer(i, @"mlp.gate_proj.weight"), F, H);
        W(layer(i, @"mlp.up_proj.weight"), F, H);
        W(layer(i, @"mlp.down_proj.weight"), H, F);
    }
#undef W
    if (d) {
        NSMutableArray *alpha = [NSMutableArray new];
        const uint16_t *f = [d->weights[@"fuse_weight"] contents];
        for (unsigned i = 0; i < 4; ++i) {
            id<MTLBuffer> b = alloc(d, 4);
            if (!b)
                goto done;
            float *a = b.contents;
            float hi = -INFINITY, sum = 0;
            for (unsigned j = 0; j < 4; ++j)
                hi = fmaxf(hi, bf_value(f[i * 4 + j]));
            for (unsigned j = 0; j < 4; ++j) {
                a[j] = expf(bf_value(f[i * 4 + j]) - hi);
                sum += a[j];
            }
            for (unsigned j = 0; j < 4; ++j)
                a[j] /= sum;
            [alpha addObject:b];
        }
        d->alpha = alpha;
    }
    ok = YES;
done:
    tensor_store_free(&s);
    return ok;
}
int native_dspark_validate_checkpoint(const char *config, const char *weights) {
    return config && weights && config_ok(config) && load(NULL, weights);
}
native_dspark *native_dspark_create(id<MTLDevice> device, id<MTLLibrary> library,
                                    const char *config, const char *weights, uint32_t capacity) {
    if (!device || !library || !config || !weights || !capacity || capacity > 1048576 ||
        !config_ok(config))
        return NULL;
    native_dspark *d = calloc(1, sizeof(*d));
    if (!d)
        return NULL;
    d->device = device;
    d->capacity = capacity;
    d->weights = [NSMutableDictionary new];
    d->pipes = [NSMutableDictionary new];
    d->work = [NSMutableDictionary new];
    if (!load(d, weights))
        goto fail;
    for (NSString *name in @[
             @"df_project", @"df_project_context", @"df_project_block", @"df_norm", @"ds_round",
             @"ds_init", @"ds_mix", @"ds_rope", @"ds_half", @"ds_add", @"ds_swiglu",
             @"ds_attention", @"ds_markov_input", @"ds_rnn", @"ds_predict"
         ]) {
        id<MTLFunction> f = [library newFunctionWithName:name];
        if (!f)
            goto fail;
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:nil];
        if (!p || p.threadExecutionWidth != 32 ||
            p.maxTotalThreadsPerThreadgroup < ([name isEqualToString:@"ds_attention"] ? 256 : 128))
            goto fail;
        d->pipes[name] = p;
    }
    {
        NSDictionary *sizes = @{
            @"ctx" : @(CHUNK * H),
            @"f" : @(H),
            @"pending_f" : @(H),
            @"x" : @(B * H),
            @"a" : @(B * H),
            @"y" : @(B * H),
            @"q" : @(B * Q),
            @"att" : @(B * Q),
            @"gate" : @(B * F),
            @"up" : @(B * F),
            @"state" : @(R),
            @"latent" : @(R),
            @"input" : @(2 * R + 2 * H),
            @"proj" : @(3 * R)
        };
        for (NSString *name in sizes) {
            id<MTLBuffer> b = alloc(d, [sizes[name] unsignedLongLongValue]);
            if (!b)
                goto fail;
            d->work[name] = b;
        }
        NSMutableArray *keys = [NSMutableArray new], *values = [NSMutableArray new];
        for (unsigned i = 0; i < N; ++i) {
            id<MTLBuffer> k = alloc(d, ((size_t)capacity + B) * K),
                          v = alloc(d, ((size_t)capacity + B) * K);
            if (!k || !v)
                goto fail;
            [keys addObject:k];
            [values addObject:v];
        }
        d->keys = keys;
        d->values = values;
    }
    return d;
fail:
    native_dspark_free(d);
    return NULL;
}
void native_dspark_free(native_dspark *d) {
    if (!d)
        return;
    d->device = nil;
    d->weights = nil;
    d->work = nil;
    d->pipes = nil;
    d->keys = nil;
    d->values = nil;
    d->alpha = nil;
    free(d);
}
void native_dspark_reset(native_dspark *d) {
    if (d) {
        d->count = 0;
        d->pending = 0;
        d->next_step = 0;
    }
}
static id<MTLComputeCommandEncoder> enc_named(native_dspark *d, id<MTLCommandBuffer> cb,
    NSString *name, NSString *stage, NSArray *args) {
    id<MTLComputeCommandEncoder> e = native_stage_encoder(cb, stage);
    e.label = stage;
    [e setComputePipelineState:d->pipes[name]];
    for (NSUInteger i = 0; i < args.count; ++i)
        [e setBuffer:args[i] offset:0 atIndex:i];
    return e;
}
static id<MTLComputeCommandEncoder> enc(native_dspark *d, id<MTLCommandBuffer> cb, NSString *name,
                                        NSArray *args) {
    return enc_named(d, cb, name, name, args);
}
static void grid(id<MTLComputeCommandEncoder> e, uint32_t n) {
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
}
static void unary(native_dspark *d, id<MTLCommandBuffer> cb, NSString *name, id<MTLBuffer> x,
                  uint32_t offset, uint32_t n) {
    id<MTLComputeCommandEncoder> e = enc(d, cb, name, @[ x ]);
    [e setBuffer:x offset:(size_t)offset * 4 atIndex:0];
    grid(e, n);
}
static void project(native_dspark *d, id<MTLCommandBuffer> cb, NSString *name, id<MTLBuffer> x,
                    id<MTLBuffer> y, uint32_t rows, uint32_t n, uint32_t k, uint32_t offset) {
    BOOL tiled = n % 32 == 0 && k % 64 == 0 && rows > 1;
    NSString *pipe =
        tiled ? (rows > 8 ? @"df_project_context" : @"df_project_block") : @"df_project";
    id<MTLComputeCommandEncoder> e = enc_named(d, cb, pipe, name, @[ x, d->weights[name], y ]);
    uint32_t p[] = {rows, n, k, offset};
    [e setBytes:p length:sizeof(p) atIndex:3];
    uint32_t c = tiled ? 32 : 4, r = tiled && rows > 8 ? 32 : 8;
    [e dispatchThreadgroups:MTLSizeMake((n + c - 1) / c, (rows + r - 1) / r, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
}
static void norm(native_dspark *d, id<MTLCommandBuffer> cb, NSString *name, id<MTLBuffer> x,
                 id<MTLBuffer> y, uint32_t rows, uint32_t width, uint32_t offset, BOOL round) {
    id<MTLComputeCommandEncoder> e = enc_named(d, cb, @"df_norm", name, @[ x, d->weights[name], y ]);
    uint32_t p[] = {width, offset};
    [e setBytes:p length:sizeof(p) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    if (round)
        unary(d, cb, @"ds_round", y, offset, rows * width);
}
static void rope(native_dspark *d, id<MTLCommandBuffer> cb, id<MTLBuffer> x, uint32_t rows,
                 uint32_t heads, uint32_t off, uint32_t pos) {
    id<MTLComputeCommandEncoder> e = enc(d, cb, @"ds_rope", @[ x ]);
    [e setBuffer:x offset:(size_t)off * 4 atIndex:0];
    uint32_t p[] = {heads, pos};
    [e setBytes:p length:sizeof(p) atIndex:1];
    grid(e, rows * heads * 64);
}
static void mix(native_dspark *d, id<MTLCommandBuffer> cb, id<MTLBuffer> taps, id<MTLBuffer> out,
                uint32_t layerIndex, uint32_t start, uint32_t rows) {
    id<MTLComputeCommandEncoder> e = enc(d, cb, @"ds_mix", @[ taps, d->alpha[layerIndex], out ]);
    [e setBytes:&start length:4 atIndex:3];
    grid(e, rows * H);
}
static BOOL ready(native_dspark *d, id<MTLCommandBuffer> cb) {
    return d && cb && cb.device == d->device && !d->pending;
}
int native_dspark_encode_push(native_dspark *d, id<MTLCommandBuffer> cb, id<MTLBuffer> taps,
                              uint32_t rows, uint32_t start) {
    if (!ready(d, cb) || !rows || start != d->count || rows > d->capacity - start || !taps ||
        taps.device != d->device || taps.length < (size_t)rows * 4 * H * 4)
        return 0;
    id<MTLBuffer> ctx = d->work[@"ctx"];
    for (uint32_t j = 0; j < rows; j += CHUNK) {
        uint32_t n = MIN(CHUNK, rows - j), off = (start + j) * K;
        for (unsigned i = 0; i < N; ++i) {
            id<MTLBuffer> k = d->keys[i], v = d->values[i];
            mix(d, cb, taps, ctx, i, j, n);
            norm(d, cb, layer(i, @"dflare_norm.weight"), ctx, ctx, n, H, 0, NO);
            project(d, cb, layer(i, @"self_attn.k_proj_ctx.weight"), ctx, k, n, K, H, off);
            project(d, cb, layer(i, @"self_attn.v_proj_ctx.weight"), ctx, v, n, K, H, off);
            unary(d, cb, @"ds_round", k, off, n * K);
            unary(d, cb, @"ds_round", v, off, n * K);
            unary(d, cb, @"ds_half", v, off, n * K);
            norm(d, cb, layer(i, @"self_attn.k_norm_ctx.weight"), k, k, n * 8, 128, off, YES);
            rope(d, cb, k, n, 8, off, start + j);
        }
    }
    id<MTLBuffer> f = d->work[@"pending_f"];
    mix(d, cb, taps, f, 3, rows - 1, 1);
    norm(d, cb, @"markov_head.dflare_norm.weight", f, f, 1, H, 0, NO);
    d->pending = rows;
    return 1;
}
int native_dspark_finish_push(native_dspark *d, int success) {
    if (!d || !d->pending)
        return 0;
    if (success) {
        d->count += d->pending;
        id<MTLBuffer> f = d->work[@"f"];
        d->work[@"f"] = d->work[@"pending_f"];
        d->work[@"pending_f"] = f;
        d->next_step = 0;
    }
    d->pending = 0;
    return 1;
}
int native_dspark_encode_backbone(native_dspark *d, id<MTLCommandBuffer> cb, id<MTLBuffer> anchor) {
    if (!ready(d, cb) || !d->count || !anchor || anchor.device != d->device ||
        anchor.length < H * 4)
        return 0;
    id<MTLBuffer> x = d->work[@"x"], a = d->work[@"a"], y = d->work[@"y"], q = d->work[@"q"],
                  att = d->work[@"att"], gate = d->work[@"gate"], up = d->work[@"up"];
    grid(enc(d, cb, @"ds_init", @[ anchor, d->weights[@"mask_embed"], x ]), B * H);
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:d->work[@"state"] range:NSMakeRange(0, R * 4) value:0];
    [blit endEncoding];
    uint32_t off = d->count * K;
    for (unsigned i = 0; i < N; ++i) {
        id<MTLBuffer> k = d->keys[i], v = d->values[i];
        norm(d, cb, layer(i, @"input_layernorm.weight"), x, a, B, H, 0, YES);
        project(d, cb, layer(i, @"self_attn.q_proj.weight"), a, q, B, Q, H, 0);
        project(d, cb, layer(i, @"self_attn.k_proj.weight"), a, k, B, K, H, off);
        project(d, cb, layer(i, @"self_attn.v_proj.weight"), a, v, B, K, H, off);
        unary(d, cb, @"ds_round", q, 0, B * Q);
        unary(d, cb, @"ds_round", k, off, B * K);
        unary(d, cb, @"ds_round", v, off, B * K);
        unary(d, cb, @"ds_half", v, off, B * K);
        norm(d, cb, layer(i, @"self_attn.q_norm.weight"), q, q, B * 24, 128, 0, YES);
        norm(d, cb, layer(i, @"self_attn.k_norm.weight"), k, k, B * 8, 128, off, YES);
        rope(d, cb, q, B, 24, 0, d->count);
        rope(d, cb, k, B, 8, off, d->count);
        id<MTLComputeCommandEncoder> e = enc(d, cb, @"ds_attention", @[ q, k, v, att ]);
        uint32_t p[] = {i != 1 && d->count > 1024 ? d->count - 1024 : 0, d->count + B};
        [e setBytes:p length:sizeof(p) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(B * 24, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        project(d, cb, layer(i, @"self_attn.o_proj.weight"), att, y, B, H, Q, 0);
        unary(d, cb, @"ds_round", y, 0, B * H);
        grid(enc(d, cb, @"ds_add", @[ x, y ]), B * H);
        norm(d, cb, layer(i, @"post_attention_layernorm.weight"), x, a, B, H, 0, YES);
        project(d, cb, layer(i, @"mlp.gate_proj.weight"), a, gate, B, F, H, 0);
        project(d, cb, layer(i, @"mlp.up_proj.weight"), a, up, B, F, H, 0);
        unary(d, cb, @"ds_round", gate, 0, B * F);
        unary(d, cb, @"ds_round", up, 0, B * F);
        grid(enc(d, cb, @"ds_swiglu", @[ gate, up ]), B * F);
        project(d, cb, layer(i, @"mlp.down_proj.weight"), gate, y, B, H, F, 0);
        unary(d, cb, @"ds_round", y, 0, B * H);
        grid(enc(d, cb, @"ds_add", @[ x, y ]), B * H);
    }
    norm(d, cb, @"norm.weight", x, x, B, H, 0, NO);
    d->next_step = 1;
    return 1;
}
id<MTLBuffer> native_dspark_backbone_hidden(native_dspark *d) {
    return d && d->next_step ? d->work[@"x"] : nil;
}
id<MTLBuffer> native_dspark_markov_context(native_dspark *d) {
    return d && d->count && !d->pending ? d->work[@"f"] : nil;
}
int native_dspark_coreml_backbone(native_dspark *d, native_dspark_coreml *coreml,
    id<MTLBuffer> anchor) {
    if (!d || !coreml || d->pending || !d->count || !anchor ||
        anchor.device!=d->device || anchor.length<H*4 || !anchor.contents) return 0;
    const float *keys[N], *values[N];
    for (unsigned i=0;i<N;++i) {
        keys[i]=d->keys[i].contents;
        values[i]=d->values[i].contents;
    }
    if (!native_dspark_coreml_submit(coreml,d->count,anchor.contents,
        d->weights[@"mask_embed"].contents,keys,values) ||
        !native_dspark_coreml_wait(coreml,d->weights[@"norm.weight"].contents,
            d->work[@"x"].contents)) return 0;
    memset(d->work[@"state"].contents,0,R*4);
    d->next_step=1;
    return 1;
}
int native_dspark_encode_step(native_dspark *d, id<MTLCommandBuffer> cb, uint32_t step,
                              id<MTLBuffer> previous, id<MTLBuffer> hidden) {
    if (!ready(d, cb) || !d->count || step != d->next_step || step < 1 || step >= B || !previous ||
        previous.device != d->device || previous.length < 4 || !hidden ||
        hidden.device != d->device || hidden.length < H * 4)
        return 0;
    id<MTLBuffer> x = d->work[@"x"], state = d->work[@"state"], input = d->work[@"input"],
                  proj = d->work[@"proj"], latent = d->work[@"latent"], delta = d->work[@"y"];
    id<MTLComputeCommandEncoder> e = enc(
        d, cb, @"ds_markov_input",
        @[ state, previous, d->weights[@"markov_head.markov_w1.weight"], x, d->work[@"f"], input ]);
    [e setBytes:&step length:4 atIndex:6];
    grid(e, 2 * R + 2 * H);
    project(d, cb, @"markov_head.rnn_proj.weight", input, proj, 1, 3 * R, 2 * R + 2 * H, 0);
    grid(enc(d, cb, @"ds_rnn", @[ state, proj, d->weights[@"markov_head.rnn_proj.bias"], latent ]),
         R);
    project(d, cb, @"markov_head.hidden_out.weight", latent, delta, 1, H, R, 0);
    e = enc(d, cb, @"ds_predict",
            @[ x, delta, d->weights[@"markov_head.hidden_out.bias"], hidden ]);
    [e setBytes:&step length:4 atIndex:4];
    grid(e, H);
    d->next_step++;
    return 1;
}
