#ifndef Q4_EMBED_ROW_H
#define Q4_EMBED_ROW_H
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { Q4Header=3816, Q4Bytes=190833318, Q4Vocab=248320, Q4Page=16384,
       Q4Pages=(Q4Bytes+Q4Page-1)/Q4Page, Q4Map=172156416,
       Q4End=173803966, Q4Buckets=190581182 };
typedef struct {
    int fd;
    unsigned char hashes[Q4Pages][CC_SHA256_DIGEST_LENGTH];
    unsigned char meta[Q4End-Q4Map], buckets[Q4Vocab];
} q4_archive;

typedef struct {
    uint32_t bucket,scale;
    unsigned char codes[2048];
    // Quantized rows use signs. Dense rows use the upper 1024 BF16s.
    unsigned char extra[2048];
} q4_row;

typedef struct {
    uint32_t codes,scales,signs,bits,count;
} q4_slice;
static const q4_slice q4_slices[]={
    {173149696,         0,         0, 0,33},
    {173803966, 173284864, 173781438, 8,256},
    {174328254, 173650878, 173787582, 8,256},
    {174852542, 173651390, 173789630, 8,512},
    {175901118, 173652414, 173791678, 8,1024},
    {177998270, 173654462, 173793726, 8,2048},
    {182192574, 173658558, 173795774, 8,4096},
    {111109632, 173666750, 173797822, 5,8192},
    {121628160, 173683134, 173799870, 4,16384},
    {138470912, 173715902, 173801918, 4,32768},
    {     1156, 173285376, 173783486, 3,65536},
    { 50594948, 173416448, 173785534, 2,117215}
};

static inline int q4_read_at(int fd,void *dest,size_t bytes,off_t off) {
    while (bytes) {
        ssize_t n=pread(fd,dest,bytes,off);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return n?errno:EIO;
        bytes-=n;
        off+=n;
        dest=(unsigned char *)dest+n;
    }
    return 0;
}

static inline void q4_copy_span(unsigned char *dst,size_t start,size_t n,
                                const unsigned char *page,size_t offset,size_t bytes) {
    size_t lo=start>offset?start:offset;
    size_t hi=start+n<offset+bytes?start+n:offset+bytes;
    if (lo<hi) memcpy(dst+(lo-start),page+(lo-offset),hi-lo);
}

static inline void q4_close_archive(q4_archive *a) {
    if (a) { close(a->fd); free(a); }
}

// Hash the entire original pack as it streams past. Metadata and page
// digests are derived from exactly the bytes included in the root hash.
static inline int q4_open_archive(int dir,q4_archive **out) {
    int fd=openat(dir,"embed_packed.safetensors",O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC);
    if (fd<0) return errno;
    struct stat st;
    int rc=fstat(fd,&st)?errno:0;
    if (!rc && (!S_ISREG(st.st_mode) || st.st_size!=Q4Bytes)) rc=EINVAL;
    if (rc) { close(fd); return rc; }
    q4_archive *a=calloc(1,sizeof(*a));
    if (!a) { close(fd); return ENOMEM; }
    a->fd=fd;
    unsigned char buf[Q4Page],hash[32];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    for (unsigned i=0;i<Q4Pages;++i) {
        size_t offset=i*Q4Page, bytes=Q4Bytes-offset;
        if (bytes>Q4Page) bytes=Q4Page;
        rc=q4_read_at(fd,buf,bytes,offset);
        if (rc) { q4_close_archive(a); return rc; }
        CC_SHA256_Update(&ctx,buf,(CC_LONG)bytes);
        CC_SHA256(buf,(CC_LONG)bytes,a->hashes[i]);
        q4_copy_span(a->meta,Q4Header+Q4Map,sizeof(a->meta),buf,offset,bytes);
        q4_copy_span(a->buckets,Q4Header+Q4Buckets,sizeof(a->buckets),buf,offset,bytes);
    }
    CC_SHA256_Final(hash,&ctx);
    static const unsigned char expected[32]={
        0x9e,0x37,0x7b,0x2f,0x41,0x74,0xa6,0x9a,0xe2,0xa3,0x3d,0xb9,0xcb,0xca,0x81,0xd4,
        0xc4,0xf8,0x6f,0xa9,0x0f,0x79,0x04,0x03,0x07,0xed,0xc5,0x43,0xac,0xd7,0x58,0x79};
    if (memcmp(hash,expected,sizeof(hash))) { q4_close_archive(a); return EINVAL; }
    *out=a;
    return 0;
}

static inline int q4_fetch(const q4_archive *a,unsigned token,q4_row *out) {
    if (!a || !out || token>=Q4Vocab) return EINVAL;
    unsigned b=a->buckets[token];
    if (b>=12) return EINVAL;
    const q4_slice *d=&q4_slices[b];
    uint32_t row;
    memcpy(&row,a->meta+4*token,4);
    if (row>=d->count) return EINVAL;
    out->bucket=b;
    out->scale=0;
    if (!b) {
        const unsigned char *raw=a->meta+(d->codes-Q4Map)+4096*row;
        memcpy(out->codes,raw,2048);
        memcpy(out->extra,raw+2048,2048);
        return 0;
    }
    size_t width=d->bits*256;
    size_t start=Q4Header+d->codes+row*width;
    if (start>Q4Bytes-width) return EINVAL;
    memcpy(&out->scale,a->meta+(d->scales-Q4Map)+row*2,2);
    memcpy(out->extra,a->meta+(d->signs-Q4Map),2048);
    for (size_t i=start/Q4Page; i*Q4Page<start+width; ++i) {
        size_t offset=i*Q4Page,bytes=Q4Bytes-offset;
        unsigned char buf[Q4Page],hash[32];
        if (bytes>Q4Page) bytes=Q4Page;
        int rc=q4_read_at(a->fd,buf,bytes,offset);
        if (rc) return rc;
        CC_SHA256(buf,(CC_LONG)bytes,hash);
        if (memcmp(hash,a->hashes[i],sizeof(hash))) return EIO;
        q4_copy_span(out->codes,start,width,buf,offset,bytes);
    }
    return 0;
}
#endif
