/* Generic numeric NPY/NPZ validation and extraction; no model dependencies. */
#include <archive.h>
#include <archive_entry.h>
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tensor_store.h"

static int take(const char **p, const char *s) {
    while (**p == ' ') ++*p;
    size_t n = strlen(s);
    if (strncmp(*p, s, n)) return 0;
    *p += n;
    return 1;
}

static int number(const char **p, size_t *v) {
    while (**p == ' ') ++*p;
    if (!isdigit((unsigned char)**p)) return 0;
    *v = 0;
    while (isdigit((unsigned char)**p)) {
        unsigned d = (unsigned)(*(*p)++ - '0');
        if (*v > (SIZE_MAX - d)/10) return 0;
        *v = *v * 10 + d;
    }
    return 1;
}

/* Accept canonical NumPy numeric scalar dtype headers, not object/record arrays. */
static int payload_size(const char *p, tensor *out) {
    size_t width, count = 1, dim;
    if (!take(&p, "{'descr':") || !take(&p, "'")) return 0;
    char endian = *p;
    if (!*p || !strchr("<>|=", *p++)) return 0;
    char kind = *p++;
    if (!kind || !strchr("biufc", kind) || !number(&p, &width)) return 0;
    if (!((kind == 'b' && width == 1) ||
          ((kind == 'i' || kind == 'u') && (width == 1 || width == 2 || width == 4 || width == 8)) ||
          (kind == 'f' && (width == 2 || width == 4 || width == 8)) ||
          (kind == 'c' && (width == 8 || width == 16)))) return 0;
    if (!take(&p, "',") || !take(&p, "'fortran_order':")) return 0;
    snprintf(out->dtype, sizeof(out->dtype), "%c%c%zu", endian, kind, width);
    out->fortran_order = take(&p, "True");
    if (!out->fortran_order && !take(&p, "False")) return 0;
    if (!take(&p, ",") || !take(&p, "'shape':") || !take(&p, "(")) return 0;
    if (!take(&p, ")")) {
        for (;;) {
            if (!number(&p, &dim) || (dim && count > SIZE_MAX/dim)) return 0;
            if (out->rank == TENSOR_MAX_RANK) return 0;
            out->shape[out->rank++] = dim;
            count *= dim;
            if (!take(&p, ",")) {
                if (!take(&p, ")")) return 0;
                break;
            }
            if (take(&p, ")")) break;
        }
    }
    if (!take(&p, ",") || !take(&p, "}")) return 0;
    while (*p == ' ') ++p;
    if (strcmp(p, "\n") || count > SIZE_MAX/width) return 0;
    out->bytes = count * width;
    return 1;
}

int npy_read_header(const unsigned char *raw, size_t size, tensor *out, size_t *offset) {
    if (size < 10 || memcmp(raw, "\x93NUMPY", 6) ||
        raw[6] < 1 || raw[6] > 3 || raw[7]) return 0;
    unsigned w = raw[6] == 1 ? 2 : 4;
    if (size < 8+w) return 0;
    size_t n = 0;
    for (unsigned i = 0; i < w; ++i) n |= (size_t)raw[8+i] << (8*i);
    if (!n || n > 1024*1024 || n > size-8-w) return 0;
    char *h = malloc(n+1);
    if (!h) return 0;
    memcpy(h, raw+8+w, n);
    h[n] = 0;
    int ok = !memchr(h, 0, n) && payload_size(h, out);
    free(h);
    *offset = 8+w+n;
    return ok && out->bytes == size-*offset;
}

#ifndef TENSOR_LIBRARY
static int validate(FILE *f) {
    unsigned char magic[8], len[4] = {0};
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "\x93NUMPY", 6) ||
        magic[6] < 1 || magic[6] > 3 || magic[7]) return 0;
    unsigned w = magic[6] == 1 ? 2 : 4;
    if (fread(len, 1, w, f) != w) return 0;
    size_t n = 0;
    for (unsigned i = 0; i < w; ++i) n |= (size_t)len[i] << (8*i);
    if (!n || n > 1024*1024) return 0;
    char *h = malloc(n+1);
    if (!h) return 0;
    tensor t = {0};
    int ok = fread(h, 1, n, f) == n;
    h[n] = 0;
    ok = ok && !memchr(h, 0, n) && payload_size(h, &t);
    free(h);
    if (!ok) return 0;
    long start = ftell(f);
    if (start < 0 || fseek(f, 0, SEEK_END)) return 0;
    long end = ftell(f);
    return end >= start && (size_t)(end-start) == t.bytes && !fseek(f, 0, SEEK_SET);
}
static int extract(const char *path, const char *member, FILE *out) {
    struct archive *a = archive_read_new();
    if (!a) return 0;
    archive_read_support_format_zip(a);
    int ok = 0, status;
    if (archive_read_open_filename(a, path, 65536) != ARCHIVE_OK) goto done;
    struct archive_entry *e;
    while ((status = archive_read_next_header(a, &e)) == ARCHIVE_OK) {
        if (strcmp(archive_entry_pathname(e), member)) continue;
        if (archive_entry_filetype(e) != AE_IFREG) break;
        char buf[65536];
        la_ssize_t n;
        while ((n = archive_read_data(a, buf, sizeof(buf))) > 0)
            if (fwrite(buf, 1, (size_t)n, out) != (size_t)n) goto done;
        ok = n == 0 && !fflush(out) && !fseek(out, 0, SEEK_SET);
        break;
    }
done:
    archive_read_free(a);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s FILE.npy | FILE.npz MEMBER.npy\n", argv[0]);
        return 2;
    }
    FILE *f = argc == 2 ? fopen(argv[1], "rb") : tmpfile();
    if (!f) return 1;
    int ok = (argc == 2 || extract(argv[1], argv[2], f)) && validate(f);
    if (ok) {
        char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) != 0)
            if (fwrite(buf, 1, n, stdout) != n) { ok = 0; break; }
        ok = ok && !ferror(f) && !fflush(stdout);
    }
    fclose(f);
    if (!ok) fprintf(stderr, "invalid or unsupported array/container\n");
    return ok ? 0 : 1;
}
#endif
