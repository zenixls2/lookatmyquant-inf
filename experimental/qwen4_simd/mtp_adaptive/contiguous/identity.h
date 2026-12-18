#pragma once
#include "native_qwen4_index.h"
#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <errno.h>

// Local identity for immutable inputs. Include the ordered seven-span
// mapping as well as file identities so offset or length changes fail closed.
static int archive_identity(const native_qwen4_archive *a, size_t base,
                            unsigned char digest[CC_SHA256_DIGEST_LENGTH]) {
    if (!a || a->files != 80 || a->count != 40*256 || base >= a->count)
        return EINVAL;
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    for (size_t i = 40; i < a->files; ++i) {
        struct stat st;
        if (fstat(a->fds[i], &st)) return errno;
        if (!S_ISREG(st.st_mode)) return EINVAL;
        const uint64_t stamp[] = {
            st.st_dev, st.st_ino, st.st_size, st.st_mtimespec.tv_sec,
            st.st_mtimespec.tv_nsec, st.st_ctimespec.tv_sec, st.st_ctimespec.tv_nsec
        };
        CC_SHA256_Update(&ctx, stamp, sizeof(stamp));
    }
    for (size_t k = base; k < a->count; ++k) {
        const native_qwen4_cold_record *r = &a->records[k];
        if (r->file < 40 || r->file >= 80 || !r->bytes || r->bytes % 64 ||
            r->bytes > 2u*1024*1024) return EINVAL;
        size_t left = r->bytes;
        for (unsigned j = 0; j < 7; ++j) {
            if (!r->part_bytes[j] || r->part_bytes[j] > left ||
                r->part_offset[j] > INT64_MAX - r->part_bytes[j]) return EINVAL;
            left -= r->part_bytes[j];
        }
        if (left) return EINVAL;
        const uint64_t fields[] = {k, r->file, r->bytes};
        CC_SHA256_Update(&ctx, fields, sizeof(fields));
        CC_SHA256_Update(&ctx, r->part_offset, sizeof(r->part_offset));
        CC_SHA256_Update(&ctx, r->part_bytes, sizeof(r->part_bytes));
    }
    CC_SHA256_Final(digest, &ctx);
    return 0;
}
