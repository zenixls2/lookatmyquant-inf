"""Build and validate a local, immutable Qwen4 expert pack on Apple Silicon."""

import hashlib
from pathlib import Path
import shutil
import stat
import subprocess

from build_port import HERE, digest

FOLDER = HERE / "mtp_adaptive/contiguous"


def inputs(recipe):
    files = [
        Path(__file__),
        *(FOLDER / n for n in ("bind.inc", "identity.h", "pack.m")),
    ]
    return {**recipe, **{str(p.relative_to(HERE)): digest(p) for p in files}}


def validate(enabled, pressure):
    if type(enabled) is not bool or (enabled and pressure is not True):
        raise ValueError("Contiguous experts require pressure overlap")


def stamp(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_mode & 0o222:
        raise ValueError("Expected a read-only regular expert file")
    return [
        st.st_dev,
        st.st_ino,
        st.st_size,
        *divmod(st.st_mtime_ns, 10**9),
        *divmod(st.st_ctime_ns, 10**9),
    ]


def seal(meta):
    for field in ("source", "sha256"):
        value = meta.get(field)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or bytes.fromhex(value).hex() != value
        ):
            raise ValueError("Bad expert digest")
    source = bytes.fromhex(meta["source"])
    fields = ", ".join(str(n) + "ULL" for n in meta["stamp"])
    values = ", ".join(map(str, source))
    return (
        f"// {meta['records']} records, SHA-256 {meta['sha256']}\n"
        f"static const uint64_t expert_stamp[7] = {{{fields}}};\n"
        f"static const unsigned char expert_source[32] = {{{values}}};\n"
    )


def check(root, meta, sources, *, full=False):
    path = root / "experts.bin"
    if (
        not isinstance(meta, dict)
        or type(meta.get("records")) is not int
        or not 0 < meta["records"] <= 10240
        or stamp(path) != meta.get("stamp")
        or meta.get("bytes") != path.stat().st_size
        or hashlib.sha256(seal(meta).encode()).hexdigest()
        != sources.get("expert_seal.h")
    ):
        raise ValueError("Changed expert pack or source identity")
    if full:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != meta["sha256"] or stamp(path) != meta["stamp"]:
            raise ValueError("Expert checksum mismatch")


def install(src, result, model):
    binary = src.parent / "pack_experts"
    path = result / "experts.bin"
    units = [
        src / ("native_qwen4_" + n) for n in ("index.m", "hot_index.m", "hot_plan.c")
    ]
    subprocess.run(
        [
            "xcrun",
            "clang",
            "-O3",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            src,
            *units,
            FOLDER / "pack.m",
            "-framework",
            "Foundation",
            "-o",
            binary,
        ],
        check=True,
    )
    report = subprocess.check_output([binary, model, path], text=True)
    count, size, sha, source = report.split()
    meta = dict(
        records=int(count),
        bytes=int(size),
        sha256=sha,
        source=source,
        stamp=stamp(path),
    )
    shutil.copy2(FOLDER / "identity.h", src / "identity.h")
    shutil.copy2(FOLDER / "bind.inc", src / "bind_contiguous.inc")
    (src / "expert_seal.h").write_text(seal(meta))
    index = units[0]
    text = index.read_text()
    edits = {
        "int native_qwen4_index_gather(": '#include "bind_contiguous.inc"\n\nint native_qwen4_index_gather(',
        "    for (unsigned l=0;l<s->layers;++l) {\n        native_qwen4_hot_plan *plan=": "    const size_t base=s->archive.count;\n    for (unsigned l=0;l<s->layers;++l) {\n        native_qwen4_hot_plan *plan=",
        "    return s->archive.count==s->layers*Experts ? 0 : EINVAL;": "    return bind_contiguous(s,base);",
    }
    for before, after in edits.items():
        if text.count(before) != 1:
            raise ValueError("Unexpected native expert index")
        text = text.replace(before, after)
    index.write_text(text)
    return meta
