#ifndef NATIVE_RUNTIME_CONFIG_H
#define NATIVE_RUNTIME_CONFIG_H
#include "native_kernel_config.h"
#include <CoreFoundation/CoreFoundation.h>

/* Optional runtime configuration is separate from arithmetic/kernel options.
 * Validate the entire object before touching the process environment. */
static inline BOOL native_runtime_bool(id value) {
    return value && CFGetTypeID((__bridge CFTypeRef)value)==CFBooleanGetTypeID();
}
static inline BOOL native_runtime_uint(id value, NSUInteger minimum, NSUInteger maximum) {
    if (![value isKindOfClass:NSNumber.class] || native_runtime_bool(value)) return NO;
    double number=[value doubleValue];
    return number>=minimum && number<=maximum && number==(double)[value unsignedIntegerValue];
}
static inline NSDictionary *native_runtime_configure(NSString *directory, NSString *path,
    NSDictionary *fixture, BOOL server) {
    NSDictionary *base=native_kernel_read(
        [directory stringByAppendingPathComponent:@"native_runtime_config.json"]);
    NSDictionary *overrides=path?native_kernel_read(path):@{};
    if (!base || !overrides) return nil;
    NSSet *keys=[NSSet setWithArray:@[@"ssd_directory",@"ssd_policy",@"ssd_prefetch",
        @"ssd_sink_tokens",@"ssd_recent_pages",@"ssd_read_workers",@"ssd_resident_recent",
        @"ssd_retain_sink",@"ssd_stream_chunk_pages",@"draft_background"]];
    NSMutableDictionary *config=[base mutableCopy];
    for (NSString *key in overrides) {
        if (![keys containsObject:key]) {
            fprintf(stderr,"Unknown runtime configuration option: %s\n",key.UTF8String);
            return nil;
        }
        config[key]=overrides[key];
    }
    if (config.count!=keys.count ||
        ![config[@"ssd_directory"] isKindOfClass:NSString.class] ||
        ![@[@"sink_recent",@"actual_query_ranked",@"stream_all"] containsObject:config[@"ssd_policy"]] ||
        ![@[@"none",@"window",@"feature"] containsObject:config[@"ssd_prefetch"]] ||
        !native_runtime_uint(config[@"ssd_sink_tokens"],0,UINT32_MAX) ||
        !native_runtime_uint(config[@"ssd_recent_pages"],1,UINT32_MAX) ||
        !native_runtime_uint(config[@"ssd_read_workers"],1,64) ||
        !native_runtime_uint(config[@"ssd_stream_chunk_pages"],1,256) ||
        !native_runtime_bool(config[@"ssd_resident_recent"]) ||
        !native_runtime_bool(config[@"ssd_retain_sink"]) ||
        !native_runtime_bool(config[@"draft_background"])) {
        fprintf(stderr,"Invalid native runtime configuration\n");
        return nil;
    }
    BOOL ranked=![config[@"ssd_policy"] isEqual:@"sink_recent"];
    BOOL stream=[config[@"ssd_policy"] isEqual:@"stream_all"];
    BOOL window=[config[@"ssd_prefetch"] isEqual:@"window"];
    BOOL feature=[config[@"ssd_prefetch"] isEqual:@"feature"];
    BOOL offload=[config[@"ssd_directory"] length]!=0;
    if ((ranked && ([config[@"ssd_resident_recent"] boolValue] ||
                    [config[@"ssd_retain_sink"] boolValue] ||
                    window)) ||
        ((!offload) && (ranked || window || feature)) ||
        (server && (ranked || window || feature || [config[@"draft_background"] boolValue]))) {
        fprintf(stderr,"Unsupported runtime policy combination (server supports sink_recent without drafting)\n");
        return nil;
    }
    NSDictionary *environment=@{
        @"NATIVE_SSD_DIR":config[@"ssd_directory"],
        @"NATIVE_SSD_SINK_TOKENS":[config[@"ssd_sink_tokens"] stringValue],
        @"NATIVE_SSD_RECENT_PAGES":[config[@"ssd_recent_pages"] stringValue],
        @"NATIVE_SSD_READ_WORKERS":[config[@"ssd_read_workers"] stringValue],
        @"NATIVE_SSD_RESIDENT_RECENT":[config[@"ssd_resident_recent"] boolValue]?@"1":@"0",
        @"NATIVE_SSD_RETAIN_SINK":[config[@"ssd_retain_sink"] boolValue]?@"1":@"0",
        @"NATIVE_SSD_ACTUAL_Q_RANKED":ranked?@"1":@"0"};
    for (NSString *key in environment)
        if (setenv(key.UTF8String,[environment[key] UTF8String],1)) { perror("runtime setenv"); return nil; }
    NSMutableDictionary *result=[fixture mutableCopy] ?: [NSMutableDictionary dictionary];
    result[@"ssd_actual_q_ranked"]=@(ranked);
    result[@"ssd_adaptive_stream"]=@(stream);
    result[@"ssd_speculative_prefetch"]=@(window);
    result[@"ssd_feature_prefetch"]=@(feature);
    result[@"draft_background"]=config[@"draft_background"];
    result[@"ssd_stream_chunk_pages"]=config[@"ssd_stream_chunk_pages"];
    result[@"runtime_configuration"]=config;
    return result;
}
#endif
