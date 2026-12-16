#pragma once
/* Direct child of the GPU supervisor. Both arms use the reduction-tail ABI. */
#include "native_qwen4_model.h"
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { Prompt = 64, Rows = 40, Vocab = 248320, Capacity = 192 };
static pid_t supervisor;

static void *watch(void *unused) {
    (void)unused;
    while (getppid() == supervisor) usleep(100000);
    _exit(125);
}

static int guarded(void) {
    const char *pid = getenv("QWEN4_MEMORY_GUARD_PID"), *fd = getenv("QWEN4_LOCK_FD");
    const char *home = getenv("HOME");
    char expected[32], path[PATH_MAX], *end;
    supervisor = getppid();
    snprintf(expected, sizeof expected, "%d", supervisor);
    if (supervisor <= 1 || !pid || strcmp(pid, expected) || !fd || !home) return 0;
    long lock = strtol(fd, &end, 10);
    int n = snprintf(path, sizeof path, "%s/.qwen4-gpu.lock", home);
    struct stat a, b;
    if (*end || lock < 3 || lock > INT_MAX || n <= 0 || (size_t)n >= sizeof path ||
        fstat((int)lock, &a) || stat(path, &b) || !S_ISREG(a.st_mode) ||
        a.st_dev != b.st_dev || a.st_ino != b.st_ino ||
        flock((int)lock, LOCK_EX | LOCK_NB)) return 0;
    pthread_t thread;
    return !pthread_create(&thread, NULL, watch, NULL) && getppid() == supervisor;
}

static void *verified_library(const char *path, const char *sha) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    struct stat st;
    if (fd < 0) return NULL;
    void *lib = NULL;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 && st.st_size <= UINT32_MAX) {
        void *data = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (data != MAP_FAILED) {
            unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
            char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
            CC_SHA256(data, (CC_LONG)st.st_size, bytes);
            munmap(data, st.st_size);
            for (size_t i = 0; i < sizeof bytes; ++i)
                snprintf(hex + 2*i, 3, "%02x", (unsigned)bytes[i]);
            if (!strcmp(hex, sha)) lib = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
        }
    }
    close(fd);
    return lib;
}

