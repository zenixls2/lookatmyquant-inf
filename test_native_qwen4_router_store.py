"""Synthetic payloads, mock Metal, optional installed header only."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
GATE = 1 << 20
PREFIX = "split.routers.stock.layer_"

DRIVER = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <errno.h>
#include <unistd.h>
#include "native_qwen4_router_store.h"

static unsigned live, allocations, payloads, fail_at;
static BOOL allow_payload, untracked;
static uint64_t header_end;
static ssize_t checked_read(int fd,void *p,size_t n,off_t off) {
    if (!off) {
        assert(n==8);
        ssize_t got=pread(fd,p,n,off);
        if (got==8) header_end=8+*(uint64_t *)p;
        return got;
    }
    if ((uint64_t)off>=header_end) {
        assert(allow_payload && n==NATIVE_QWEN4_GATE_BYTES);
        ++payloads;
    } else assert(n<=header_end-off);
    return pread(fd,p,n,off);
}
#define pread checked_read
#include "native_qwen4_router_store.m"
#undef pread

@interface Buffer : NSObject
@property(nonatomic,weak) id device;
@property NSUInteger length;
@property void *contents;
@property MTLStorageMode storageMode;
@property MTLHazardTrackingMode hazardTrackingMode;
@end
@implementation Buffer
- (void)dealloc { --live; free(_contents); }
@end
@interface Device : NSObject
@property NSUInteger maxBufferLength;
@end
@implementation Device
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    assert(n==NATIVE_QWEN4_GATE_BYTES);
    assert(o==(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked));
    if (++allocations==fail_at) return nil;
    Buffer *b=[Buffer new];
    ++live;
    b.device=self;
    b.length=n;
    b.contents=malloc(n);
    b.storageMode=MTLStorageModeShared;
    b.hazardTrackingMode=untracked ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
    return b;
}
@end

int main(int argc,char **argv) {
    assert(argc==3);
    const char *root=argv[1];
    if (!strcmp(argv[2],"reject")) {
        assert(!native_qwen4_router_store_check(root));
        return 0;
    }
    assert(native_qwen4_router_store_check(root));
    assert(!native_qwen4_router_store_check_mode(root,"other"));
    assert(!native_qwen4_router_store_check_mode(root,NULL));
    if (!strcmp(argv[2],"missing_fast")) {
        assert(!native_qwen4_router_store_check_mode(root,"fast"));
        return 0;
    }
    if (!strcmp(argv[2],"installed")) {
        assert(native_qwen4_router_store_check_mode(root,"fast"));
        return 0;
    }
    @autoreleasepool {
        Device *d=[Device new];
        void *dev=(__bridge void *)d;
        size_t n=NATIVE_QWEN4_GATE_BYTES;
        uint64_t last=UINT64_C(1)<<39,mask=last|1;
#define CREATE(m,b) native_qwen4_router_store_create(dev,root,m,b)
        assert(!CREATE(mask,SIZE_MAX) && errno==EFBIG);
        d.maxBufferLength=n;
        assert(!CREATE(0,n) && !CREATE(last<<1,SIZE_MAX));
        assert(!CREATE(mask,2*n-1) && errno==EFBIG && !allocations);
        untracked=YES;
        assert(!CREATE(1,n) && !live);
        untracked=NO;
        allow_payload=YES;
        fail_at=allocations+2;
        assert(!CREATE(mask,2*n) && errno==ENOMEM && !live && payloads==1);
        native_qwen4_router_store *s=CREATE(last,n);
        assert(s && !native_qwen4_router_store_layer(s,0) && live==1 && payloads==2);
        native_qwen4_router_store_destroy(s);
        assert(!live);
        s=CREATE(mask,2*n);
        assert(s && live==2 && payloads==4 && allocations==6);
        allow_payload=NO;
        assert(!native_qwen4_router_store_layer(s,1) && !native_qwen4_router_store_layer(s,40));
        for (unsigned i=0;i<40;i+=39) {
            void *p=native_qwen4_router_store_layer(s,i);
            assert(p);
            uint8_t *src=[(__bridge Buffer *)p contents];
            assert(src[0]==i+1 && src[n-1]==i+1);
            for (unsigned j=0;j<100;++j) assert(native_qwen4_router_store_layer(s,i)==p);
        }
        native_qwen4_router_store_destroy(s);
        assert(!live && allocations==6);
        if (!strcmp(argv[2],"both")) {
            assert(native_qwen4_router_store_check_mode(root,"fast"));
            assert(!native_qwen4_router_store_create_mode(dev,root,"fast",mask,2*n-1) && errno==EFBIG);
            assert(!native_qwen4_router_store_create_mode(dev,root,"other",mask,2*n) && errno==EINVAL);
            allow_payload=YES;
            s=native_qwen4_router_store_create_mode(dev,root,"fast",mask,2*n);
            assert(s && live==2 && payloads==6 && allocations==8);
            for (unsigned i=0;i<40;i+=39) {
                void *p=native_qwen4_router_store_layer(s,i);
                assert(p);
                uint8_t *src=[(__bridge Buffer *)p contents];
                assert(src[0]==i+100 && src[n-1]==i+100);
            }
            native_qwen4_router_store_destroy(s);
            assert(!live);
        }
    }
    return 0;
}
'''


class RouterStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.exe = cls.root / "store"
        subprocess.run(["clang", "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                        "-framework", "Foundation", "-framework", "Metal",
                        "-x", "objective-c", "-", "-o", cls.exe],
                       input=DRIVER, text=True, cwd=ROOT, check=True)

    def setUp(self):
        # Physical order differs from layer number.
        self.directory = {PREFIX + f"{39-i:02}": dict(dtype="BF16", shape=[256, 2048],
                                                     data_offsets=[i*GATE, (i+1)*GATE])
                          for i in range(40)}
        self.directory["other"] = dict(dtype="I64", shape=[1],
                                       data_offsets=[40*GATE, 40*GATE+8])

    def fixture(self, directory, mode="reject", delta=0):
        raw = directory if isinstance(directory, bytes) else json.dumps(directory).encode()
        raw += b" " * (-len(raw) % 8)
        with (self.root / "steering.safetensors").open("wb") as f:
            f.write(len(raw).to_bytes(8, "little") + raw)
            start = f.tell()
            count = 80 if isinstance(directory, dict) and len(directory) == 81 else 40
            f.truncate(start + count*GATE + 8 + delta)
            if mode in ("mock", "both"):
                for i in (0, 39):
                    f.seek(start + (39-i)*GATE)
                    f.write(bytes([i+1])*GATE)
                    if mode == "both":
                        f.seek(start + 40*GATE + 8 + i*GATE)
                        f.write(bytes([i+100])*GATE)
        subprocess.run([self.exe, self.root, mode], check=True)

    def test_selected_layers_and_budget(self):
        self.fixture(self.directory, "mock")

    def test_fast_gate_selection_and_validation(self):
        self.fixture(self.directory, "missing_fast")
        prefix = "split.routers.fast.layer_"
        for i in range(40):
            offset = (40+i)*GATE + 8
            self.directory[prefix+f"{i:02}"] = dict(dtype="BF16", shape=[256, 2048],
                                                   data_offsets=[offset, offset+GATE])
        self.fixture(self.directory, "both")
        for field, value in (("dtype", "F16"), ("shape", [2048, 256])):
            h = copy.deepcopy(self.directory)
            h[prefix+"38"][field] = value
            self.fixture(h, "missing_fast")
        self.directory[prefix+"40"] = self.directory.pop(prefix+"39")
        self.fixture(self.directory, "missing_fast")

    def test_invalid_directory(self):
        for field, value in (("shape", [2048, 256]), ("shape", [256.0, 2048]),
                             ("shape", [2**63, 2048]), ("dtype", "F16"),
                             ("data_offsets", [False, GATE]), ("data_offsets", [-1, GATE-1]),
                             ("data_offsets", [GATE, GATE*2]), ("data_offsets", [0, 2**64])):
            with self.subTest(field=field, value=value):
                h = copy.deepcopy(self.directory)
                h[PREFIX+"39"][field] = value
                self.fixture(h)
        h = copy.deepcopy(self.directory)
        h["other"]["data_offsets"] = [0, 8]
        self.fixture(h)
        h = dict(self.directory)
        h[PREFIX+"0"] = h.pop(PREFIX+"00")
        self.fixture(h)
        raw = json.dumps(self.directory).encode()
        self.fixture(raw.replace(b'"dtype":', b'"dtype":"BF16","dtype":', 1))
        for delta in (-1, 1):
            self.fixture(self.directory, delta=delta)
        (self.root / "steering.safetensors").write_bytes(b"\xff"*8)
        subprocess.run([self.exe, self.root, "reject"], check=True)

    @unittest.skipUnless(os.getenv("QWEN4_SPLIT_MODEL"), "installed header optional")
    def test_installed_header(self):
        subprocess.run([self.exe, os.environ["QWEN4_SPLIT_MODEL"], "installed"], check=True)
