#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include "native_dspark_markov.h"
#include <stdio.h>
#include <string.h>

@interface DSMarkovModel : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, strong) MLMultiArray *anchor;
@property(nonatomic, strong) MLMultiArray *hidden;
@property(nonatomic, strong) MLMultiArray *context;
@property(nonatomic, strong) MLDictionaryFeatureProvider *provider;
@property(nonatomic) size_t block;
@property(nonatomic) size_t vocab;
@end
@implementation DSMarkovModel
@end

static void message(char *error, size_t length, NSString *text) {
    if (error && length) snprintf(error, length, "%s", text.UTF8String ?: "Core ML error");
}

static BOOL valid(MLFeatureDescription *feature, NSArray *shape, MLMultiArrayDataType type) {
    return feature.type == MLFeatureTypeMultiArray &&
        feature.multiArrayConstraint.dataType == type &&
        [feature.multiArrayConstraint.shape isEqualToArray:shape];
}

native_dspark_markov *native_dspark_markov_open(
    const char *path, size_t block, size_t hidden, size_t vocab,
    int cpu_only, char *error, size_t length) {
    @autoreleasepool {
        @try {
            if (!path || block < 2 || block > 8 || !hidden || !vocab || vocab > INT32_MAX) {
                message(error, length, @"invalid Markov model arguments");
                return NULL;
            }
            NSError *err = nil;
            MLModelConfiguration *config = [MLModelConfiguration new];
            config.computeUnits = cpu_only ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;
            DSMarkovModel *m = [DSMarkovModel new];
            m.model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path)]
                                       configuration:config error:&err];
            if (!m.model) {
                message(error, length, err.localizedDescription);
                return NULL;
            }
            NSDictionary *inputs = m.model.modelDescription.inputDescriptionsByName;
            NSDictionary *outputs = m.model.modelDescription.outputDescriptionsByName;
            NSArray *hs = @[@(block), @(hidden)], *cs = @[@(hidden)];
            if (inputs.count != 3 || outputs.count != 1 ||
                !valid(inputs[@"anchor"], @[@1], MLMultiArrayDataTypeInt32) ||
                !valid(inputs[@"hidden"], hs, MLMultiArrayDataTypeFloat32) ||
                !valid(inputs[@"context"], cs, MLMultiArrayDataTypeFloat32) ||
                !valid(outputs[@"ids"], @[@(block)], MLMultiArrayDataTypeInt32)) {
                message(error, length, @"invalid Markov model signature");
                return NULL;
            }
            m.anchor = [[MLMultiArray alloc] initWithShape:@[@1] dataType:MLMultiArrayDataTypeInt32 error:&err];
            m.hidden = [[MLMultiArray alloc] initWithShape:hs dataType:MLMultiArrayDataTypeFloat32 error:&err];
            m.context = [[MLMultiArray alloc] initWithShape:cs dataType:MLMultiArrayDataTypeFloat32 error:&err];
            if (!m.anchor || !m.hidden || !m.context) {
                message(error, length, err.localizedDescription);
                return NULL;
            }
            m.provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"anchor": [MLFeatureValue featureValueWithMultiArray:m.anchor],
                @"hidden": [MLFeatureValue featureValueWithMultiArray:m.hidden],
                @"context": [MLFeatureValue featureValueWithMultiArray:m.context]} error:&err];
            if (!m.provider) {
                message(error, length, err.localizedDescription);
                return NULL;
            }
            m.block = block;
            m.vocab = vocab;
            return (__bridge_retained void *)m;
        } @catch (NSException *exc) {
            message(error, length, exc.reason);
            return NULL;
        }
    }
}

static void copy_float(MLMultiArray *array, const float *source) {
    [array getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *strides) {
        (void)size;
        float *data = bytes;
        size_t rows = array.shape.count == 2 ? array.shape[0].unsignedIntegerValue : 1;
        size_t cols = array.shape.lastObject.unsignedIntegerValue;
        size_t r = array.shape.count == 2 ? strides[0].unsignedIntegerValue : 0;
        size_t c = strides.lastObject.unsignedIntegerValue;
        for (size_t i = 0; i < rows; ++i) {
            if (c == 1) memcpy(data + i*r, source + i*cols, cols*sizeof(float));
            else for (size_t j = 0; j < cols; ++j) data[i*r+j*c] = source[i*cols+j];
        }
    }];
}

int native_dspark_markov_propose(native_dspark_markov *handle, int32_t anchor,
    const float *hidden, const float *context, int32_t *ids,
    char *error, size_t length) {
    @autoreleasepool {
        @try {
            DSMarkovModel *m = (__bridge DSMarkovModel *)handle;
            if (!m || !hidden || !context || !ids || anchor < 0 || (size_t)anchor >= m.vocab) {
                message(error, length, @"invalid Markov prediction arguments");
                return 0;
            }
            m.anchor[0] = @(anchor);
            copy_float(m.hidden, hidden);
            copy_float(m.context, context);
            NSError *err = nil;
            id<MLFeatureProvider> prediction = [m.model predictionFromFeatures:m.provider error:&err];
            if (!prediction) {
                message(error, length, err.localizedDescription);
                return 0;
            }
            MLMultiArray *result = [prediction featureValueForName:@"ids"].multiArrayValue;
            if (result.dataType != MLMultiArrayDataTypeInt32 ||
                ![result.shape isEqualToArray:@[@(m.block)]]) {
                message(error, length, @"invalid Markov prediction output");
                return 0;
            }
            int32_t tokens[8];
            for (size_t i = 0; i < m.block; ++i) {
                tokens[i] = result[i].intValue;
                if (tokens[i] < 0 || (size_t)tokens[i] >= m.vocab || (i == 0 && tokens[i] != anchor)) {
                    message(error, length, @"invalid Markov token ID");
                    return 0;
                }
            }
            memcpy(ids, tokens, m.block*sizeof(*ids));
            return 1;
        } @catch (NSException *exc) {
            message(error, length, exc.reason);
            return 0;
        }
    }
}

void native_dspark_markov_close(native_dspark_markov *handle) {
    @autoreleasepool { if (handle) (void)CFBridgingRelease(handle); }
}
