#include "identity.h"
#include "expert_seal.h"
#include <dlfcn.h>
#include <limits.h>

// Called once at index creation. Retain the original 80 file numbers because
// the staged reader uses file % 40 to select each expert's layer bank.
static int bind_contiguous(native_qwen4_index *s, size_t base) {
    unsigned char source[32];
    int rc = archive_identity(&s->archive, base, source);
    if (rc) return rc;
    if (memcmp(source, expert_source, sizeof(source))) return ESTALE;

    Dl_info info;
    if (!dladdr((const void *)&bind_contiguous, &info) || !info.dli_fname) return EINVAL;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash || slash - info.dli_fname >= PATH_MAX) return EINVAL;
    char path[PATH_MAX];
    int n = snprintf(path, sizeof(path), "%.*s/../experts.bin",
                     (int)(slash - info.dli_fname), info.dli_fname);
    if (n < 0 || (size_t)n >= sizeof(path)) return ENAMETOOLONG;
    int fd = open(path, O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if (fd < 0) return errno;
    struct stat st;
    if (fstat(fd, &st)) { rc = errno; close(fd); return rc; }
    const uint64_t stamp[] = {
        st.st_dev, st.st_ino, st.st_size, st.st_mtimespec.tv_sec,
        st.st_mtimespec.tv_nsec, st.st_ctimespec.tv_sec, st.st_ctimespec.tv_nsec
    };
    if (!S_ISREG(st.st_mode) || memcmp(stamp, expert_stamp, sizeof(stamp))) {
        close(fd);
        return ESTALE;
    }
    uint64_t offset = 0;
    for (size_t k = base; k < s->archive.count; ++k) {
        native_qwen4_cold_record *r = &s->records[k];
        if (r->bytes > (uint64_t)st.st_size - offset) { close(fd); return EINVAL; }
        *r = (native_qwen4_cold_record){.file=r->file, .offset=offset, .bytes=r->bytes};
        offset += r->bytes;
    }
    if (offset != (uint64_t)st.st_size) { close(fd); return EINVAL; }
    for (unsigned i = Layers; i < 2*Layers; ++i) {
        int copy = fcntl(fd, F_DUPFD_CLOEXEC, 0);
        if (copy < 0) { rc = errno; close(fd); return rc; }
        close(s->fds[i]);
        s->fds[i] = copy;
    }
    close(fd);
    fprintf(stderr, "q4contiguous %zu %llu\n", s->archive.count - base,
            (unsigned long long)offset);
    return 0;
}
