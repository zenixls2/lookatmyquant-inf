#include "native_dspark_coreml.h"
#import <CoreML/CoreML.h>
#include <math.h>
#include <string.h>
#include <time.h>

enum { H = 2304, B = 8, N = 3, K = 1024, HEADS = 8, D = 128 };
typedef _Float16 half;
struct native_dspark_coreml {
    __strong MLModel *model;
    __strong MLState *state;
    __strong NSDictionary<NSString *, MLMultiArray *> *arrays;
    __strong MLDictionaryFeatureProvider *features;
    __strong MLPredictionOptions *options;
    __strong dispatch_semaphore_t done;
    __strong id<MLFeatureProvider> result;
    uint32_t capacity, width, end, pending;
    int busy;
    double started, elapsed;
    native_dspark_coreml_profile profile;
};
static double now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }
static float bf(uint16_t v) {
    uint32_t bits = (uint32_t)v << 16;
    float value;
    memcpy(&value, &bits, 4);
    return value;
}
static float round_bf(float value) {
    uint32_t bits;
    memcpy(&bits, &value, 4);
    return bf((uint16_t)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16));
}
static MLMultiArray *array(NSArray *shape, MLMultiArrayDataType type) {
    NSMutableArray *strides = [NSMutableArray array];
    NSUInteger stride = 1;
    for (NSNumber *n in [shape reverseObjectEnumerator]) {
        [strides insertObject:@(stride) atIndex:0];
        stride *= n.unsignedLongLongValue;
    }
    return [[MLMultiArray alloc] initWithShape:shape dataType:type strides:strides];
}
static BOOL valid_feature(MLFeatureDescription *desc, MLMultiArray *a) {
    return desc.type == MLFeatureTypeMultiArray &&
           desc.multiArrayConstraint.dataType == a.dataType &&
           [desc.multiArrayConstraint.shape isEqualToArray:a.shape];
}
native_dspark_coreml *native_dspark_coreml_create(const char *path, uint32_t capacity, int cpu_only) {
    if (!path || !capacity || capacity > 1048576) return NULL;
    if (@available(macOS 15.0, *)) {
        double start = now();
        native_dspark_coreml *d = calloc(1, sizeof(*d));
        if (!d) return NULL;
        d->capacity = capacity;
        d->width = MIN(B, capacity);
        MLModelConfiguration *config = [MLModelConfiguration new];
        config.computeUnits = cpu_only ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;
        NSError *error = nil;
        d->model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path)] configuration:config error:&error];
        if (!d->model) {
            NSLog(@"DSpark Core ML load: %@", error);
            goto fail;
        }
        d->arrays = @{
            @"x": array(@[@(B), @(H)], MLMultiArrayDataTypeFloat16),
            @"delta_k": array(@[@(N), @(HEADS), @(d->width), @(D)], MLMultiArrayDataTypeFloat16),
            @"delta_v": array(@[@(N), @(HEADS), @(d->width), @(D)], MLMultiArrayDataTypeFloat16),
            @"slots": array(@[@(capacity)], MLMultiArrayDataTypeInt32),
            @"active": array(@[@1, @1, @(capacity), @1], MLMultiArrayDataTypeFloat16),
            @"mask": array(@[@(N), @1, @1, @(capacity+B)], MLMultiArrayDataTypeFloat16),
            @"cos": array(@[@1, @(B), @(D/2)], MLMultiArrayDataTypeFloat16),
            @"sin": array(@[@1, @(B), @(D/2)], MLMultiArrayDataTypeFloat16),
            @"y": array(@[@(B), @(H)], MLMultiArrayDataTypeFloat16),
            @"new_k": array(@[@(N), @(HEADS), @(B), @(D)], MLMultiArrayDataTypeFloat16),
            @"new_v": array(@[@(N), @(HEADS), @(B), @(D)], MLMultiArrayDataTypeFloat16)
        };
        {
            NSMutableDictionary *inputs = [NSMutableDictionary new], *outputs = [NSMutableDictionary new];
            MLModelDescription *desc = d->model.modelDescription;
            for (NSString *name in d->arrays) {
                MLMultiArray *a = d->arrays[name];
                if (valid_feature(desc.inputDescriptionsByName[name], a)) inputs[name] = a;
                else if (valid_feature(desc.outputDescriptionsByName[name], a)) outputs[name] = a;
                else goto fail;
            }
            if (inputs.count != 8 || outputs.count != 3 || desc.stateDescriptionsByName.count != 2) goto fail;
            for (NSString *name in @[@"cache_k", @"cache_v"]) {
                MLStateConstraint *s = desc.stateDescriptionsByName[name].stateConstraint;
                if (s.dataType != MLMultiArrayDataTypeFloat16 || ![s.bufferShape isEqualToArray:@[@(N),@(HEADS),@(capacity),@(D)]]) goto fail;
            }
            d->features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inputs error:&error];
            if (!d->features) goto fail;
            d->options = [MLPredictionOptions new];
            d->options.outputBackings = outputs;
        }
        d->done = dispatch_semaphore_create(0);
        d->profile.setup_seconds = now() - start;
        return d;
    fail:
        native_dspark_coreml_free(d);
    }
    return NULL;
}
void native_dspark_coreml_reset(native_dspark_coreml *d) {
    if (!d) return;
    if (d->busy) dispatch_semaphore_wait(d->done, DISPATCH_TIME_FOREVER);
    d->busy = 0;
    d->state = nil;
    d->result = nil;
    d->end = 0;
}
void native_dspark_coreml_free(native_dspark_coreml *d) {
    if (!d) return;
    native_dspark_coreml_reset(d);
    d->model = nil;
    d->arrays = nil;
    d->features = nil;
    d->options = nil;
    d->done = nil;
    free(d);
}
static uint32_t local_start(unsigned layer, uint32_t count) {
    return layer != 1 && count > 1024 ? count - 1024 : 0;
}
static void seed(native_dspark_coreml *d, NSString *name, const float *const data[N], uint32_t count) {
    [d->state getMultiArrayForStateNamed:name handler:^(MLMultiArray *a) {
        [a getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *strides) {
            half *p = bytes;
            memset(p, 0, size);
            size_t s[N+1];
            for (unsigned i = 0; i < N+1; ++i) s[i] = strides[i].unsignedLongLongValue;
            for (unsigned l = 0; l < N; ++l)
                for (unsigned h = 0; h < HEADS; ++h)
                    for (uint32_t r = local_start(l,count); r < count; ++r)
                        for (unsigned j = 0; j < D; ++j)
                            p[l*s[0]+h*s[1]+r*s[2]+j*s[3]] = (half)data[l][(size_t)r*K+h*D+j];
            d->profile.seed_bytes += size;
        }];
    }];
}
static void delta(native_dspark_coreml *d, NSString *name, const float *const data[N], uint32_t first, uint32_t count) {
    [d->arrays[name] getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray *strides) {
        (void)strides;
        half *p = bytes;
        memset(p, 0, size);
        for (unsigned l = 0; l < N; ++l)
            for (unsigned h = 0; h < HEADS; ++h)
                for (uint32_t r = MAX(d->end,local_start(l,count)); r < count; ++r)
                    for (unsigned j = 0; j < D; ++j)
                        p[((l*HEADS+h)*d->width+r-first)*D+j] = (half)data[l][(size_t)r*K+h*D+j];
        d->profile.delta_bytes += size;
    }];
}
int native_dspark_coreml_submit(native_dspark_coreml *d, uint32_t count, const float *anchor,
    const uint16_t *mask_embed, const float *const keys[N], const float *const values[N]) {
    if (!d || d->busy || !count || count > d->capacity || !anchor || !mask_embed || !keys || !values) return 0;
    for (unsigned l = 0; l < N; ++l) if (!keys[l] || !values[l]) return 0;
    double start = now();
    if (!d->state || count < d->end || count-d->end > d->width) {
        d->state = [d->model newState];
        if (!d->state) return 0;
        seed(d, @"cache_k", keys, count);
        seed(d, @"cache_v", values, count);
        d->profile.seeds++;
        d->end = count;
    }
    uint32_t first = MIN(d->end, d->capacity-d->width);
    delta(d,@"delta_k",keys,first,count);
    delta(d,@"delta_v",values,first,count);
    [d->arrays[@"x"] getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray *strides) {
        (void)size; (void)strides;
        half *p = bytes;
        for (unsigned j = 0; j < H; ++j) {
            p[j] = (half)round_bf(anchor[j]);
            for (unsigned i = 1; i < B; ++i) p[i*H+j] = (half)bf(mask_embed[j]);
        }
    }];
    [d->arrays[@"slots"] getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray *strides) {
        (void)size; (void)strides;
        int32_t *p = bytes;
        for (uint32_t i = 0; i < d->capacity; ++i) p[i] = i < first ? 0 : MIN(i-first,d->width-1);
    }];
    [d->arrays[@"active"] getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray *strides) {
        (void)size; (void)strides;
        half *p = bytes;
        for (uint32_t i = 0; i < d->capacity; ++i) p[i] = i >= d->end && i < count;
    }];
    [d->arrays[@"mask"] getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray *strides) {
        (void)size; (void)strides;
        half *p = bytes;
        for (unsigned l = 0; l < N; ++l)
            for (uint32_t i = 0; i < d->capacity+B; ++i)
                p[(size_t)l*(d->capacity+B)+i] = i < local_start(l,count) || (i >= count && i < d->capacity) ? -INFINITY : 0;
    }];
    for (NSString *name in @[@"cos", @"sin"]) {
        BOOL cosine = [name isEqualToString:@"cos"];
        [d->arrays[name] getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray *strides) {
            (void)size; (void)strides;
            half *p = bytes;
            for (unsigned j = 0; j < D/2; ++j) {
                float freq = powf(1000000.f, -2.f*j/D);
                for (unsigned i = 0; i < B; ++i) p[i*(D/2)+j] = (half)(cosine ? cosf((count+i)*freq) : sinf((count+i)*freq));
            }
        }];
    }
    d->profile.input_seconds += now()-start;
    d->pending = count;
    d->busy = 1;
    d->started = now();
    [d->model predictionFromFeatures:d->features usingState:d->state options:d->options completionHandler:^(id<MLFeatureProvider> output, NSError *error) {
        d->elapsed = now()-d->started;
        d->result = output;
        if (error) NSLog(@"DSpark Core ML prediction: %@", error);
        dispatch_semaphore_signal(d->done);
    }];
    return 1;
}
int native_dspark_coreml_wait(native_dspark_coreml *d, const uint16_t *final_norm, float *hidden) {
    if (!d || !d->busy || !final_norm || !hidden) return 0;
    double start = now();
    dispatch_semaphore_wait(d->done, DISPATCH_TIME_FOREVER);
    d->profile.wait_seconds += now()-start;
    d->profile.predict_seconds += d->elapsed;
    d->profile.calls++;
    d->busy = 0;
    start = now();
    __block BOOL ok = d->result != nil;
    float temp[B*H];
    float *out = temp;
    MLMultiArray *y = [d->result featureValueForName:@"y"].multiArrayValue;
    if (!y) ok = NO;
    if (ok) [y getBytesWithHandler:^(const void *bytes, NSInteger size) {
        (void)size;
        const half *p = bytes;
        size_t s0 = y.strides[0].unsignedLongLongValue, s1 = y.strides[1].unsignedLongLongValue;
        for (unsigned i = 0; i < B; ++i) {
            float sum = 0;
            for (unsigned j = 0; j < H; ++j) {
                float x = round_bf((float)p[i*s0+j*s1]);
                out[i*H+j] = x;
                sum += x*x;
            }
            float inv = 1/sqrtf(sum/H+1e-6f);
            for (unsigned j = 0; j < H; ++j) {
                out[i*H+j] *= inv*bf(final_norm[j]);
                if (!isfinite(out[i*H+j])) ok = NO;
            }
        }
    }];
    d->result = nil;
    if (ok) {
        memcpy(hidden,temp,sizeof(temp));
        d->end = d->pending;
    } else {
        d->profile.failures++;
        native_dspark_coreml_reset(d);
    }
    d->profile.output_seconds += now()-start;
    return ok;
}
void native_dspark_coreml_get_profile(native_dspark_coreml *d, native_dspark_coreml_profile *p) {
    if (d && p) *p = d->profile;
}
