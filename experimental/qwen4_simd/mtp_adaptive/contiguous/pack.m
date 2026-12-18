// Offline packer. Use the native model reader to derive every expert range.
#import <Foundation/Foundation.h>
#include "native_qwen4_hot_plan.h"
#include "identity.h"
#include <fcntl.h>
#include <unistd.h>

static int transfer(int fd, unsigned char *p, size_t bytes, off_t offset, int writing) {
    while (bytes) {
        ssize_t n = writing ? pwrite(fd, p, bytes, offset) : pread(fd, p, bytes, offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return n ? errno : EIO;
        p += n;
        offset += n;
        bytes -= (size_t)n;
    }
    return 0;
}

static int pack(const native_qwen4_archive *a, size_t base, int fd,
                unsigned char *source, unsigned char *copy) {
    unsigned char before[32], after[32], hash[32];
    int rc = archive_identity(a, base, before);
    if (rc) return rc;
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    off_t offset = 0;
    for (size_t k = base; k < a->count; ++k) {
        const native_qwen4_cold_record *r = &a->records[k];
        size_t done = 0;
        for (unsigned j = 0; j < 7; ++j) {
            rc = transfer(a->fds[r->file], source + done, r->part_bytes[j],
                          (off_t)r->part_offset[j], 0);
            if (rc) return rc;
            done += r->part_bytes[j];
        }
        if ((rc = transfer(fd, source, done, offset, 1))) return rc;
        if ((rc = transfer(fd, copy, done, offset, 0))) return rc;
        if (memcmp(source, copy, done)) return EIO;
        CC_SHA256_Update(&ctx, copy, (CC_LONG)done);
        offset += (off_t)done;
    }
    if (fchmod(fd, 0400) || fsync(fd)) return errno;
    if ((rc = archive_identity(a, base, after))) return rc;
    if (memcmp(before, after, sizeof(before))) return ESTALE;
    CC_SHA256_Final(hash, &ctx);
    printf("%zu %lld ", a->count - base, (long long)offset);
    for (unsigned i = 0; i < sizeof(hash); ++i) printf("%02x", hash[i]);
    putchar(' ');
    for (unsigned i = 0; i < sizeof(before); ++i) printf("%02x", before[i]);
    putchar('\n');
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) return 2;
        native_qwen4_index *index = native_qwen4_index_open(argv[1], 40);
        native_qwen4_hot_index *hot = native_qwen4_hot_index_open(argv[1], 40);
        if (!index || !hot) return 1;
        const native_qwen4_archive *a = native_qwen4_index_archive(index);
        size_t base = a->count;
        int rc = native_qwen4_index_gather(index, hot);
        if (rc) return 1;
        int fd = open(argv[2], O_CREAT|O_EXCL|O_RDWR|O_NOFOLLOW|O_CLOEXEC, 0600);
        if (fd < 0) { perror("create expert pack"); return 1; }
        unsigned char *memory = malloc(4u << 20);
        rc = memory ? pack(a, base, fd, memory, memory + (2u << 20)) : ENOMEM;
        free(memory);
        if (close(fd) && !rc) rc = errno;
        native_qwen4_hot_index_destroy(hot);
        native_qwen4_index_destroy(index);
        if (rc) {
            unlink(argv[2]);
            fprintf(stderr, "packing experts failed: %s\n", strerror(rc));
            return 1;
        }
        return 0;
    }
}
