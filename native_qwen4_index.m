#import <Foundation/Foundation.h>
#include "native_qwen4_index.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

enum { Layers = 40, Experts = 256 };
struct native_qwen4_index {
    native_qwen4_archive archive;
    int fds[Layers];
    native_qwen4_cold_record records[Layers * Experts];
    native_qwen4_expert entries[Layers][Experts];
    uint32_t gu_disabled[Layers], dn_disabled[Layers];
    BOOL has_formats[Layers];
};

static BOOL number(id v, uint64_t expected) {
    return [v isKindOfClass:NSNumber.class] &&
        CFGetTypeID((__bridge CFTypeRef)v) == CFNumberGetTypeID() &&
        !CFNumberIsFloatType((__bridge CFNumberRef)v) &&
        [v isEqualToNumber:@(expected)];
}

/* Foundation collapses duplicate JSON keys. Compare the number of source
 * members (one unquoted colon each) with the entire decoded object tree. */
static NSUInteger members(id v) {
    NSUInteger n = 0;
    if ([v isKindOfClass:NSDictionary.class]) {
        for (id key in v) n += 1 + members(v[key]);
    } else if ([v isKindOfClass:NSArray.class]) {
        for (id child in v) n += members(child);
    }
    return n;
}

static NSDictionary *metadata(int dir, NSString *name) {
    int fd = openat(dir, name.UTF8String, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return nil;
    struct stat st;
    BOOL ok = !fstat(fd, &st) && S_ISREG(st.st_mode) &&
        st.st_size > 0 && st.st_size <= 8 * 1024 * 1024;
    NSMutableData *data = ok ? [NSMutableData dataWithLength:(NSUInteger)st.st_size] : nil;
    uint8_t *p = data.mutableBytes;
    for (NSUInteger i = 0; i < data.length;) {
        ssize_t n = read(fd, p + i, data.length - i);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ok = NO; break; }
        i += (NSUInteger)n;
    }
    close(fd);
    if (!ok) return nil;
    NSUInteger count = 0;
    BOOL quoted = NO;
    for (NSUInteger i = 0; i < data.length; ++i) {
        if (!p[i]) return nil;
        if (quoted && p[i] == '\\') ++i;
        else if (p[i] == '"') quoted = !quoted;
        else if (!quoted && p[i] == ':') ++count;
    }
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
    return [obj isKindOfClass:NSDictionary.class] && members(obj) == count ? obj : nil;
}

/* All dimensions come from the supported layout, never from JSON arithmetic. */
static BOOL part(id p, NSString *side, NSString *name, NSString *dtype,
                 size_t rows, size_t cols, size_t width, size_t *cursor,
                 native_qwen4_part *out) {
    if (![p isKindOfClass:NSDictionary.class] || ![p[@"side"] isEqual:side] ||
        ![p[@"name"] isEqual:name] || ![p[@"dtype"] isEqual:dtype]) return NO;
    NSArray *shape = p[@"shape"];
    size_t bytes = rows * (cols ? cols : 1) * width;
    if (![shape isKindOfClass:NSArray.class] || shape.count != (cols ? 2u : 1u) ||
        !number(shape[0], rows) || (cols && !number(shape[1], cols)) ||
        !number(p[@"nbytes"], bytes)) return NO;
    *out = (native_qwen4_part){*cursor, bytes};
    *cursor += bytes;
    return YES;
}

static BOOL projection(NSDictionary *r, BOOL dn, size_t *cursor, native_qwen4_packed_projection *out) {
    NSString *side = dn ? @"dn" : @"gu";
    id fmt = r[dn ? @"dn_fmt" : @"gu_fmt"];
    if ([fmt isEqual:@"rtr2"]) out->rtr_bits = 2;
    else if ([fmt isEqual:@"rtr3"]) out->rtr_bits = 3;
    else if (dn && [fmt isEqual:@"rtr4"]) out->rtr_bits = 4;
    else return NO;
    NSArray *p = r[@"parts"];
    size_t i = dn ? 3 : 0, rows = dn ? 2048 : 1024;
    size_t cols = (dn ? 16 : 64) * out->rtr_bits;
    return part(p[i], side, @"codes", @"int32", rows, cols, 4, cursor, &out->codes) &&
        part(p[i+1], side, @"scales", @"float16", rows, 0, 2, cursor, &out->scales) &&
        (!dn || part(p[i+2], side, @"s_in_bits", @"uint8", 64, 0, 1, cursor, &out->s_in_bits)) &&
        part(p[dn ? 6 : 2], side, @"s_out_bits", @"uint8", rows/8, 0, 1, cursor, &out->s_out_bits);
}

/* 0abf32d8cfdf codec.py:expert_slab_formats. Split tables may omit
 * cold-only formats; absent entries and list-form tables enable rotation.
 * This index supports only RTR, never the always-disabled nvfp4r. */
static BOOL disabled_mask(id formats, BOOL dn, uint32_t *out) {
    BOOL dict = [formats isKindOfClass:NSDictionary.class];
    if (!dict && ![formats isKindOfClass:NSArray.class]) return NO;
    uint32_t seen = 0, mask = 0;
    for (id name in formats) {
        uint32_t bit;
        if ([name isEqual:@"rtr2"]) bit = 1u << 4;
        else if ([name isEqual:@"rtr3"]) bit = 1u << 5;
        else if (dn && [name isEqual:@"rtr4"]) bit = 1u << 6;
        else return NO;
        if (seen & bit) return NO;
        seen |= bit;
        if (!dict) continue;
        NSDictionary *info = formats[name];
        if (![info isKindOfClass:NSDictionary.class]) return NO;
        id flag = info[@"out_rot"];
        if (flag == (__bridge id)kCFBooleanFalse) mask |= bit;
        else if (flag && flag != (__bridge id)kCFBooleanTrue) return NO;
    }
    *out = mask;
    return YES;
}

static BOOL load(native_qwen4_index *s, int dir, unsigned layer) {
    NSDictionary *m = metadata(dir, [NSString stringWithFormat:@"layer_%02u_meta.json", layer]);
    NSDictionary *e = m[@"experts"];
    NSString *file = [NSString stringWithFormat:@"layer_%02u_cold.bin", layer];
    if (!number(m[@"layer_idx"], layer) || m[@"is_split"] != (__bridge id)kCFBooleanTrue ||
        ![e isKindOfClass:NSDictionary.class] || ![e[@"cold_file"] isEqual:file] ||
        !number(e[@"hidden_size"], 2048) || !number(e[@"intermediate_size"], 512) ||
        !number(e[@"num_experts"], Experts)) return NO;
    if (e[@"gu_formats"] || e[@"dn_formats"]) {
        if (!disabled_mask(e[@"gu_formats"], NO, &s->gu_disabled[layer]) ||
            !disabled_mask(e[@"dn_formats"], YES, &s->dn_disabled[layer])) return NO;
        s->has_formats[layer] = YES;
    }
    NSDictionary *cold = e[@"cold_index"];
    if (![cold isKindOfClass:NSDictionary.class] || !cold.count || cold.count > Experts ||
        !number(e[@"cold_count"], cold.count) || !number(e[@"hot_count"], Experts-cold.count)) return NO;
    int fd = openat(dir, file.UTF8String, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return NO;
    s->fds[s->archive.files++] = fd;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) return NO;

    uint64_t offset = 0;
    size_t found = 0;
    for (unsigned idNum = 0; idNum < Experts; ++idNum) {
        NSDictionary *r = cold[@(idNum).stringValue];
        if (!r) continue;
        native_qwen4_expert *entry = &s->entries[layer][idNum];
        size_t size = 0;
        if (![r isKindOfClass:NSDictionary.class] || !number(r[@"offset"], offset) ||
            ![r[@"parts"] isKindOfClass:NSArray.class] || [r[@"parts"] count] != 7 ||
            !projection(r, NO, &size, &entry->gu) || !projection(r, YES, &size, &entry->dn) ||
            !number(r[@"nbytes"], size)) return NO;
        entry->key = (uint32_t)s->archive.count++;
        s->records[entry->key] = (native_qwen4_cold_record){layer, offset, size};
        offset += (size + 4095) & ~(size_t)4095;
        ++found;
    }
    return found == cold.count && offset == (uint64_t)st.st_size;
}

native_qwen4_index *native_qwen4_index_open(const char *root, size_t layers) {
    if (!root || !layers || layers > Layers) return NULL;
    int dir = open(root, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dir < 0) return NULL;
    native_qwen4_index *s = calloc(1, sizeof(*s));
    if (s) {
        s->archive.fds = s->fds;
        s->archive.records = s->records;
        for (unsigned i = 0; i < layers; ++i) @autoreleasepool {
            if (!load(s, dir, i)) {
                native_qwen4_index_destroy(s);
                s = NULL;
                break;
            }
        }
    }
    close(dir);
    return s;
}

const native_qwen4_archive *native_qwen4_index_archive(const native_qwen4_index *s) {
    return s ? &s->archive : NULL;
}

int native_qwen4_index_lookup(const native_qwen4_index *s, uint32_t layer,
                             uint32_t expert, native_qwen4_expert *out) {
    if (!s || !out || layer >= s->archive.files || expert >= Experts ||
        !s->entries[layer][expert].gu.rtr_bits) return 0;
    *out = s->entries[layer][expert];
    return 1;
}

int native_qwen4_index_rotation_masks(const native_qwen4_index *s, uint32_t layer,
    uint32_t *gu_disabled, uint32_t *dn_disabled) {
    if (!s || layer >= s->archive.files || !s->has_formats[layer] ||
        !gu_disabled || !dn_disabled || gu_disabled == dn_disabled) return 0;
    *gu_disabled = s->gu_disabled[layer];
    *dn_disabled = s->dn_disabled[layer];
    return 1;
}

void native_qwen4_index_destroy(native_qwen4_index *s) {
    if (!s) return;
    for (size_t i = 0; i < s->archive.files; ++i) close(s->fds[i]);
    free(s);
}
