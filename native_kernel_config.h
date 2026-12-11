#ifndef NATIVE_KERNEL_CONFIG_H
#define NATIVE_KERNEL_CONFIG_H

#import <Foundation/Foundation.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include "native_build_features.h"

/* Named options use --name=value, preserving '=' inside the value. */
static inline NSDictionary *native_cli_options(int argc, char **argv, NSArray *allowed) {
    NSMutableDictionary *options = [NSMutableDictionary dictionary];
    for (int i = 1; i < argc; ++i) {
        NSString *arg = [NSString stringWithUTF8String:argv[i]];
        NSRange separator = [arg rangeOfString:@"="];
        if (!arg || ![arg hasPrefix:@"--"] || separator.location == NSNotFound ||
            separator.location <= 2 || separator.location + 1 >= arg.length) return nil;
        NSString *key = [arg substringWithRange:NSMakeRange(2, separator.location - 2)];
        if (![allowed containsObject:key] || options[key]) return nil;
        options[key] = [arg substringFromIndex:separator.location + 1];
    }
    return options;
}

static inline BOOL native_cli_integer(NSString *value, NSInteger *result) {
    NSScanner *scanner = [NSScanner scannerWithString:value ?: @""];
    scanner.charactersToBeSkipped = nil;
    return [scanner scanInteger:result] && scanner.isAtEnd;
}

static inline NSDictionary *native_kernel_read(NSString *path) {
    NSError *error = nil;
    NSData *data = [NSData dataWithContentsOfFile:path options:0 error:&error];
    id object = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&error] : nil;
    if (![object isKindOfClass:NSDictionary.class]) {
        fprintf(stderr, "Invalid kernel configuration %s: %s\n", path.fileSystemRepresentation,
                error ? error.localizedDescription.UTF8String : "expected JSON object");
        return nil;
    }
    return object;
}

/* Apply before opening the model: kernel constructors read process settings.
 * An explicit configuration overrides inherited kernel environment variables. */
static inline BOOL native_kernel_configure(NSString *directory, NSString *override) {
    NSString *basePath = [directory stringByAppendingPathComponent:@"native_kernel_config.json"];
    NSDictionary *base = native_kernel_read(basePath);
    if (!base) return NO;
    NSDictionary *overrides = override ? native_kernel_read(override) : @{};
    if (!overrides) return NO;
    NSMutableDictionary *settings = [base mutableCopy];
    for (NSString *name in overrides) {
        if (!base[name]) {
            fprintf(stderr, "Unknown kernel configuration option: %s\n", name.UTF8String);
            return NO;
        }
        settings[name] = overrides[name];
    }
    for (NSString *name in settings) {
        NSArray *allowed = @[@"0", @"1"];
        if ([name isEqualToString:@"NATIVE_DECODER_RMS_REGISTER_CACHE"])
            allowed = @[@"0", @"1", @"mlx"];
        else if ([name isEqualToString:@"NATIVE_METAL_MOE_ALIGNED_LOOKAHEAD"])
            allowed = @[@"0", @"1", @"2"];
        else if ([name isEqualToString:@"NATIVE_METAL_CONV_PROJECT_SIMD"])
            allowed = @[@"0", @"1", @"2", @"3"];
        if (![name hasPrefix:@"NATIVE_"] || ![allowed containsObject:settings[name]]) {
            fprintf(stderr, "Invalid kernel setting: %s\n", name.UTF8String);
            return NO;
        }
    }
    for (NSString *name in settings) {
        if (setenv(name.UTF8String, [settings[name] UTF8String], 1)) {
            perror("setenv kernel configuration");
            return NO;
        }
    }
#if !NATIVE_DISABLE_DEBUG
    fprintf(stderr, "Loaded %lu kernel settings from %s\n", (unsigned long)settings.count,
            (override ?: basePath).fileSystemRepresentation);
#endif
    return YES;
}

#endif
