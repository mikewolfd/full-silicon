"""Seekable text frame store (`FSTX0001` v1 & v2) with `deflate-raw`, `zstd-19`, and zero-WASM `deflate-raw-zdict`.

Matches the frozen Wave-0 / Wave-2 container contract (`8B magic + <Q JSON len + JSON + 64B-aligned sections`):
  - Magic: `b"FSTX0001"`
  - `schemaVersion`:
    * `"1"`: v1 single-file (`frameCodec` in `{"deflate-raw", "zstd-19"}`, `offsetEncoding="u64"`).
    * `"2"`: v2 (`fs-wjvp` Part A) adding zero-WASM RFC-1951 `frameCodec="deflate-raw-zdict"` with
      `"dictSection": "zdict_32k"`, `"dictBytes"` (`1..=32768`), default `docsPerFrame=8` (plus
      optional `docsPerFrame=1` O(1) mode), optional `"offsetEncoding": "chunked_u32_u16"`
      (`chunk_base_u64` + `frame_lens_u16` every `chunkFrames=64` frames), and optional split-file
      `text.meta.bin` + `text.frames.bin` emission for static-CDN `Range` bundles.

Zero-WASM Browser Decode Protocol (`deflate-raw-zdict`, `0 B` WASM, Safari `16.4+` / Chrome / Node v22):
  1. Prepend the 5-byte RFC-1951 stored-block header (`0x00, n_lo, n_hi, ~n_lo, ~n_hi`) + `zdict_32k`.
  2. Stream `prefix || frame_bytes` into `new DecompressionStream("deflate-raw")` and slice `[zdict.length:]`.
"""

from __future__ import annotations

import collections
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import hashlib
import mmap as mmap_mod
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import tempfile
import threading
from typing import Any, Literal
import zlib

import numpy as np

from .archive_seal import coerce_public_texts
from .codecs.adaptive_rescore import close_handles
from .bm25_wire import (
    compress_zstd_cli,
    decompress_zstd_cli,
    encode_vbyte,
    find_cli_binary,
    open_regular_file_nofollow,
    pack_bit_flags,
    read_sectioned_container_header,
    require_header_nonneg_int,
    require_strict_int,
    resolve_doc_order_for_header,
    unpack_bit_flag,
    validate_doc_id_perm,
    write_sectioned_container,
)

FSTX_V1_MAGIC: bytes = b"FSTX0001"
FSTG_V1_MAGIC: bytes = b"FSTG0001"
FSTG_V1_SCHEMA_VERSION: str = "1"
FSTX_V1_SCHEMA_VERSION: str = "1"
FSTX_V2_SCHEMA_VERSION: str = "2"
DEFAULT_DOCS_PER_FRAME: int = 64
DEFAULT_ZDICT_DOCS_PER_FRAME: int = 8
DEFAULT_ZDICT_BYTES: int = 32768
MAX_ZDICT_BYTES: int = 32768
DEFAULT_CHUNK_FRAMES: int = 64
ZDICT_SECTION_NAME: str = "zdict_32k"
FRAME_CRC32_SECTION_NAME: str = "frame_crc32_u32"
_ITER_DOC_BLOCK: int = 4096

FrameCodec = Literal["deflate-raw", "deflate-raw-zdict", "zstd-19"]
OffsetEncoding = Literal["u64", "chunked_u32_u16"]
DictTrainer = Literal["auto", "zstd", "python"]
TextDocOrder = Literal["identity", "rgp", "bp", "custom"]

_WORD_TOKEN_RE = re.compile(rb"[A-Za-z0-9_'$-]{2,24}|[^A-Za-z0-9_'$-]{1,4}")

_FSTX_LIBZ_LOCK = threading.Lock()
_FSTX_LIBZ_LOADED: bool = False
_FSTX_LIBZ_LIB: ctypes.CDLL | None = None
_FSTX_TLS = threading.local()
_FSTX_OUT_BUF_INIT_BYTES: int = 262144

_FSTX_LIBZ_BATCH_CPP = r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include <zlib.h>

namespace {

struct FstxInflator {
    z_stream strm{};
    bool initialized = false;

    ~FstxInflator() {
        if (initialized) {
            inflateEnd(&strm);
            initialized = false;
        }
    }
};

struct FstxOverflowGuard {
    uint8_t* ptr = nullptr;

    ~FstxOverflowGuard() {
        if (ptr != nullptr) {
            std::free(ptr);
            ptr = nullptr;
        }
    }
};

struct FstxReq {
    uint32_t frame_idx;
    uint32_t slot;
    uint32_t req_idx;
};

struct FstxSlotSpan {
    size_t start;
    size_t len;
};

}  // namespace

extern "C" {

void fstx_free_buffer(void* ptr) {
    std::free(ptr);
}

int fstx_inflate_batch(
    const uint8_t* frames_buf,
    size_t frames_len,
    const uint64_t* frame_offsets,
    uint32_t num_frames,
    const uint32_t* frame_crc32,
    const uint8_t* zdict,
    uint32_t zdict_len,
    uint32_t docs_per_frame,
    uint32_t num_docs,
    const uint32_t* internal_ids,
    uint32_t n_req,
    uint8_t* out_buf,
    size_t out_cap,
    uint64_t* out_starts,
    uint64_t* out_lens,
    uint64_t* total_out_bytes,
    void** overflow_buf_out,
    uint32_t* err_frame_out
) {
    if (overflow_buf_out != nullptr) {
        *overflow_buf_out = nullptr;
    }
    if (total_out_bytes != nullptr) {
        *total_out_bytes = 0;
    }
    if (err_frame_out != nullptr) {
        *err_frame_out = 0;
    }
    if (n_req == 0) {
        return 0;
    }
    if (docs_per_frame == 0 || frame_offsets == nullptr || internal_ids == nullptr
        || out_starts == nullptr || out_lens == nullptr || total_out_bytes == nullptr) {
        return -3;
    }

    FstxReq stack_reqs[64];
    std::vector<FstxReq> heap_reqs;
    FstxReq* reqs = stack_reqs;
    if (n_req > 64) {
        try {
            heap_reqs.resize(n_req);
        } catch (...) {
            return -2;
        }
        reqs = heap_reqs.data();
    }

    bool already_sorted = true;
    uint32_t prev_fi = 0;
    for (uint32_t qi = 0; qi < n_req; ++qi) {
        const uint32_t iid = internal_ids[qi];
        if (iid >= num_docs) {
            return -3;
        }
        const uint32_t fi = iid / docs_per_frame;
        if (fi >= num_frames) {
            return -3;
        }
        const uint32_t slot = iid - fi * docs_per_frame;
        reqs[qi] = FstxReq{fi, slot, qi};
        if (qi > 0 && fi < prev_fi) {
            already_sorted = false;
        }
        prev_fi = fi;
    }
    if (!already_sorted) {
        std::sort(reqs, reqs + n_req, [](const FstxReq& a, const FstxReq& b) {
            if (a.frame_idx != b.frame_idx) {
                return a.frame_idx < b.frame_idx;
            }
            return a.req_idx < b.req_idx;
        });
    }

    FstxInflator inf;
    if (inflateInit2(&inf.strm, -15) != Z_OK) {
        return -1;
    }
    inf.initialized = true;

    uint8_t stack_scratch[32768];
    std::vector<uint8_t> heap_scratch;
    FstxSlotSpan stack_spans[64];
    std::vector<FstxSlotSpan> heap_spans;

    FstxOverflowGuard overflow_guard;
    uint8_t* dst = out_buf;
    size_t dst_cap = out_cap;
    size_t out_pos = 0;

    auto append_output = [&](const uint8_t* src, size_t len) -> bool {
        if (len > std::numeric_limits<size_t>::max() - out_pos) {
            return false;
        }
        const size_t need = out_pos + len;
        if (need > dst_cap) {
            size_t new_cap = dst_cap > 0 ? dst_cap : 65536u;
            while (new_cap < need) {
                if (new_cap > std::numeric_limits<size_t>::max() / 2) {
                    new_cap = need;
                    break;
                }
                new_cap *= 2;
            }
            if (overflow_guard.ptr == nullptr) {
                uint8_t* heap = static_cast<uint8_t*>(std::malloc(new_cap));
                if (heap == nullptr) {
                    return false;
                }
                if (out_pos > 0) {
                    std::memcpy(heap, out_buf, out_pos);
                }
                overflow_guard.ptr = heap;
                dst = heap;
                dst_cap = new_cap;
            } else {
                uint8_t* heap = static_cast<uint8_t*>(std::realloc(overflow_guard.ptr, new_cap));
                if (heap == nullptr) {
                    return false;
                }
                overflow_guard.ptr = heap;
                dst = heap;
                dst_cap = new_cap;
            }
        }
        if (len > 0) {
            std::memcpy(dst + out_pos, src, len);
            out_pos += len;
        }
        return true;
    };

    constexpr size_t kMaxZlibChunk = 0x40000000u;

    size_t idx = 0;
    while (idx < n_req) {
        const uint32_t fi = reqs[idx].frame_idx;
        size_t group_end = idx + 1;
        while (group_end < n_req && reqs[group_end].frame_idx == fi) {
            ++group_end;
        }

        const uint64_t s0 = frame_offsets[fi];
        const uint64_t s1 = frame_offsets[fi + 1];
        if (s0 > s1 || s1 > static_cast<uint64_t>(frames_len)) {
            if (err_frame_out != nullptr) *err_frame_out = fi;
            return -11;
        }
        const size_t comp_len = static_cast<size_t>(s1 - s0);
        if (comp_len > 0 && frames_buf == nullptr) {
            if (err_frame_out != nullptr) *err_frame_out = fi;
            return -11;
        }

        if (inflateReset(&inf.strm) != Z_OK) {
            if (err_frame_out != nullptr) *err_frame_out = fi;
            return -4;
        }
        if (zdict != nullptr && zdict_len > 0) {
            if (inflateSetDictionary(&inf.strm, zdict, static_cast<uInt>(zdict_len)) != Z_OK) {
                if (err_frame_out != nullptr) *err_frame_out = fi;
                return -5;
            }
        }

        const uint8_t* in_ptr = (frames_buf != nullptr) ? (frames_buf + s0) : nullptr;
        size_t in_rem = comp_len;
        size_t raw_len = 0;
        uint8_t* cur_scratch = stack_scratch;
        size_t cur_cap = sizeof(stack_scratch);
        bool using_heap_scratch = false;

        for (;;) {
            if (raw_len == cur_cap) {
                const size_t next_cap = cur_cap <= (std::numeric_limits<size_t>::max() / 2)
                    ? cur_cap * 2
                    : std::numeric_limits<size_t>::max();
                if (next_cap <= cur_cap) {
                    return -2;
                }
                try {
                    if (!using_heap_scratch) {
                        heap_scratch.resize(next_cap);
                        std::memcpy(heap_scratch.data(), stack_scratch, raw_len);
                        using_heap_scratch = true;
                    } else {
                        heap_scratch.resize(next_cap);
                    }
                } catch (...) {
                    return -2;
                }
                cur_scratch = heap_scratch.data();
                cur_cap = heap_scratch.size();
            }

            const size_t in_chunk = in_rem < kMaxZlibChunk ? in_rem : kMaxZlibChunk;
            const size_t out_avail = cur_cap - raw_len;
            const size_t out_chunk = out_avail < kMaxZlibChunk ? out_avail : kMaxZlibChunk;

            inf.strm.next_in = const_cast<Bytef*>(in_ptr);
            inf.strm.avail_in = static_cast<uInt>(in_chunk);
            inf.strm.next_out = cur_scratch + raw_len;
            inf.strm.avail_out = static_cast<uInt>(out_chunk);

            const int flush_mode = (in_rem == in_chunk) ? Z_FINISH : Z_NO_FLUSH;
            const int rc = inflate(&inf.strm, flush_mode);
            const size_t consumed = in_chunk - static_cast<size_t>(inf.strm.avail_in);
            const size_t produced = out_chunk - static_cast<size_t>(inf.strm.avail_out);
            in_ptr += consumed;
            in_rem -= consumed;
            raw_len += produced;

            if (rc == Z_STREAM_END) {
                if (in_rem != 0) {
                    if (err_frame_out != nullptr) *err_frame_out = fi;
                    return -6;
                }
                break;
            }
            if (rc == Z_OK) {
                if (consumed == 0 && produced == 0 && inf.strm.avail_out > 0) {
                    if (err_frame_out != nullptr) *err_frame_out = fi;
                    return -6;
                }
                continue;
            }
            if (rc == Z_BUF_ERROR) {
                if (inf.strm.avail_out == 0) {
                    continue;
                }
                if (err_frame_out != nullptr) *err_frame_out = fi;
                return -6;
            }
            if (err_frame_out != nullptr) *err_frame_out = fi;
            return -7;
        }

        if (frame_crc32 != nullptr) {
            uLong c = crc32(0L, Z_NULL, 0);
            size_t off = 0;
            while (off < raw_len) {
                const size_t chunk = (raw_len - off) < kMaxZlibChunk ? (raw_len - off) : kMaxZlibChunk;
                c = crc32(c, cur_scratch + off, static_cast<uInt>(chunk));
                off += chunk;
            }
            if (static_cast<uint32_t>(c) != frame_crc32[fi]) {
                if (err_frame_out != nullptr) *err_frame_out = fi;
                return -8;
            }
        }

        const uint32_t rem_docs = num_docs - fi * docs_per_frame;
        const uint32_t expected_count = rem_docs < docs_per_frame ? rem_docs : docs_per_frame;
        FstxSlotSpan* spans = stack_spans;
        if (expected_count > 64) {
            try {
                heap_spans.resize(expected_count);
            } catch (...) {
                return -2;
            }
            spans = heap_spans.data();
        }

        size_t pos = 0;
        uint32_t count = 0;
        while (pos < raw_len) {
            if (pos + 4 > raw_len) {
                if (err_frame_out != nullptr) *err_frame_out = fi;
                return -9;
            }
            const uint32_t slen = static_cast<uint32_t>(cur_scratch[pos])
                | (static_cast<uint32_t>(cur_scratch[pos + 1]) << 8)
                | (static_cast<uint32_t>(cur_scratch[pos + 2]) << 16)
                | (static_cast<uint32_t>(cur_scratch[pos + 3]) << 24);
            pos += 4;
            if (static_cast<size_t>(slen) > raw_len - pos) {
                if (err_frame_out != nullptr) *err_frame_out = fi;
                return -9;
            }
            if (count < expected_count) {
                spans[count].start = pos;
                spans[count].len = static_cast<size_t>(slen);
            }
            ++count;
            pos += static_cast<size_t>(slen);
        }
        if (count != expected_count) {
            if (err_frame_out != nullptr) *err_frame_out = fi;
            return -9;
        }

        for (size_t g = idx; g < group_end; ++g) {
            const uint32_t slot = reqs[g].slot;
            const uint32_t qi = reqs[g].req_idx;
            if (slot >= expected_count) {
                if (err_frame_out != nullptr) *err_frame_out = fi;
                return -9;
            }
            const size_t s_start = spans[slot].start;
            const size_t s_len = spans[slot].len;
            out_starts[qi] = static_cast<uint64_t>(out_pos);
            out_lens[qi] = static_cast<uint64_t>(s_len);
            if (!append_output(cur_scratch + s_start, s_len)) {
                return -2;
            }
        }
        idx = group_end;
    }

    *total_out_bytes = static_cast<uint64_t>(out_pos);
    if (overflow_guard.ptr != nullptr) {
        if (overflow_buf_out == nullptr) {
            return -2;
        }
        *overflow_buf_out = overflow_guard.ptr;
        overflow_guard.ptr = nullptr;
        return 1;
    }
    return 0;
}

}  // extern "C"
"""


def _bind_fstx_libz(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fstx_free_buffer.argtypes = [ctypes.c_void_p]
    lib.fstx_free_buffer.restype = None
    lib.fstx_inflate_batch.argtypes = [
        ctypes.c_void_p,  # frames_buf
        ctypes.c_size_t,  # frames_len
        ctypes.c_void_p,  # frame_offsets
        ctypes.c_uint32,  # num_frames
        ctypes.c_void_p,  # frame_crc32
        ctypes.c_void_p,  # zdict
        ctypes.c_uint32,  # zdict_len
        ctypes.c_uint32,  # docs_per_frame
        ctypes.c_uint32,  # num_docs
        ctypes.c_void_p,  # internal_ids
        ctypes.c_uint32,  # n_req
        ctypes.c_void_p,  # out_buf
        ctypes.c_size_t,  # out_cap
        ctypes.c_void_p,  # out_starts
        ctypes.c_void_p,  # out_lens
        ctypes.POINTER(ctypes.c_uint64),  # total_out_bytes
        ctypes.POINTER(ctypes.c_void_p),  # overflow_buf_out
        ctypes.POINTER(ctypes.c_uint32),  # err_frame_out
    ]
    lib.fstx_inflate_batch.restype = ctypes.c_int
    return lib


def _compile_fstx_libz_lib(cache_dir: Path | str | None = None) -> ctypes.CDLL | None:
    """Compile (or load cached) GIL-free C++17 system `-lz` batch helper; returns `None` on failure."""
    from .backends.isa import _compiler_fingerprint, _default_cache_dir, _find_cxx_compiler

    cxx_path = _find_cxx_compiler()
    if not cxx_path:
        return None
    sys_name = platform.system()
    arch_name = platform.machine().lower()
    flags: list[str] = ["-O3", "-std=c++17", "-Wall", "-Wextra"]
    if sys_name == "Darwin":
        darwin_arch = (
            "arm64"
            if arch_name in ("arm64", "aarch64")
            else ("x86_64" if arch_name in ("x86_64", "amd64") else arch_name)
        )
        flags.extend(["-dynamiclib", "-arch", darwin_arch])
    else:
        flags.extend(["-shared", "-fPIC"])
        if sys_name == "Linux":
            flags.append("-pthread")

    compiler_tag, compiler_abi = _compiler_fingerprint(cxx_path)
    digest = hashlib.sha256(
        f"fstx_libz_batch|{sys_name}|{arch_name}|{compiler_abi}|{' '.join(flags)}|{_FSTX_LIBZ_BATCH_CPP}".encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    resolved_cache = _default_cache_dir(cache_dir)
    resolved_cache.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys_name == "Darwin" else ".so"
    lib_path = resolved_cache / f"libfast_fstx_libz_{sys_name.lower()}_{arch_name}_{compiler_tag}_{digest}{ext}"
    if not lib_path.is_file():
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".cpp", dir=str(resolved_cache), delete=False, encoding="utf-8"
        ) as tf:
            tf.write(_FSTX_LIBZ_BATCH_CPP)
            src_path = Path(tf.name)
        tmp_lib = resolved_cache / f".tmp_fstx_libz_{os.getpid()}_{threading.get_ident()}_{digest}{ext}"
        link_id_flags = (
            [f"-Wl,-install_name,{lib_path}"]
            if sys_name == "Darwin"
            else ([f"-Wl,-soname,{lib_path.name}"] if sys_name == "Linux" else [])
        )
        try:
            # Place -lz AFTER src_path so GNU ld (--as-needed) links zlib cleanly on Linux.
            subprocess.run(
                [cxx_path, *flags, *link_id_flags, str(src_path), "-o", str(tmp_lib), "-lz"],
                check=True,
                capture_output=True,
                timeout=120,
            )
            os.replace(tmp_lib, lib_path)
        finally:
            src_path.unlink(missing_ok=True)
            tmp_lib.unlink(missing_ok=True)
    return _bind_fstx_libz(ctypes.CDLL(str(lib_path)))


def get_fstx_libz_batch_lib() -> ctypes.CDLL | None:
    """Return the cached GIL-free native `libz` batch helper, or `None` to fall back to Python `zlib`."""
    global _FSTX_LIBZ_LOADED, _FSTX_LIBZ_LIB
    if os.environ.get("FAST_SEARCH_DISABLE_NATIVE_LIBZ") == "1":
        return None
    if _FSTX_LIBZ_LOADED:
        return _FSTX_LIBZ_LIB
    with _FSTX_LIBZ_LOCK:
        if _FSTX_LIBZ_LOADED:
            return _FSTX_LIBZ_LIB
        try:
            lib = _compile_fstx_libz_lib()
        except Exception:
            lib = None
        _FSTX_LIBZ_LIB = lib
        _FSTX_LIBZ_LOADED = True
        return _FSTX_LIBZ_LIB


def _get_fstx_tls_buffers(n_req: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return reusable per-thread scratch buffers for native batch hydration."""
    bufs = getattr(_FSTX_TLS, "bufs", None)
    if bufs is None or bufs[0].size < n_req:
        cap = max(64, n_req)
        ids_buf = np.empty(cap, dtype=np.uint32)
        starts_buf = np.empty(cap, dtype=np.uint64)
        lens_buf = np.empty(cap, dtype=np.uint64)
        out_buf = bufs[3] if bufs is not None else np.empty(_FSTX_OUT_BUF_INIT_BYTES, dtype=np.uint8)
        bufs = (ids_buf, starts_buf, lens_buf, out_buf)
        _FSTX_TLS.bufs = bufs
    return bufs


@dataclass
class SeekableTextBuildStats:
    """Compression statistics returned by `pack_seekable_text_store` / `pack_seekable_text_split`."""

    num_docs: int
    num_frames: int
    docs_per_frame: int
    frame_codec: FrameCodec
    doc_order: TextDocOrder
    raw_utf8_bytes: int
    raw_framed_bytes: int
    compressed_frames_bytes: int
    total_file_bytes: int
    mean_frame_bytes: float
    compression_ratio: float
    schema_version: str = FSTX_V1_SCHEMA_VERSION
    dict_bytes: int = 0
    dict_trainer_used: str = "none"
    offset_encoding: OffsetEncoding = "u64"
    meta_file_bytes: int = 0


def rfc1951_stored_block_prefix(zdict: bytes | memoryview) -> bytes:
    """Build 5B RFC-1951 stored-block header (`BFINAL=0, BTYPE=00`) + raw `zdict` (`1..=32768 B`).

    Prepending this prefix to any `zlib(wbits=-15, zdict=zdict)` frame enables 100% bit-exact
    decoding via standard browser WHATWG `DecompressionStream("deflate-raw")` with `0 B` WASM:
    simply discard the first `len(zdict)` decompressed bytes.
    """
    raw = bytes(zdict)
    n = len(raw)
    if n < 1 or n > MAX_ZDICT_BYTES:
        raise ValueError(f"zdict length must be in 1..{MAX_ZDICT_BYTES}, got {n}")
    nlen = (~n) & 0xFFFF
    return struct.pack("<BHH", 0x00, n, nlen) + raw


def train_deflate_zdict_python(
    docs_utf8: Sequence[bytes],
    *,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    max_sample_docs: int = 4000,
) -> bytes:
    """Zero-dependency pure-Python frequency-sorted `<= 32 KiB` DEFLATE preset dictionary trainer.

    Places highest-value repeated bigrams/words at the END of the buffer so RFC-1951 LZ77
    back-reference distance codes are minimal (distance 1 = end of preset dictionary).
    """
    ds = require_strict_int(dict_size, "dict_size")
    if ds < 1 or ds > MAX_ZDICT_BYTES:
        raise ValueError(f"dict_size must be in 1..{MAX_ZDICT_BYTES}, got {ds}")
    if not docs_utf8:
        return b" "

    step = max(1, len(docs_utf8) // max(1, int(max_sample_docs)))
    sample = docs_utf8[::step]
    word_counts: collections.Counter[bytes] = collections.Counter()
    bigram_counts: collections.Counter[bytes] = collections.Counter()
    for d in sample:
        if not d:
            continue
        toks = _WORD_TOKEN_RE.findall(d)
        for tok in toks:
            if len(tok) >= 3:
                word_counts[tok] += 1
        for a, b in zip(toks, toks[1:]):
            bg = a + b
            if 5 <= len(bg) <= 28:
                bigram_counts[bg] += 1

    candidates: list[tuple[int, bytes]] = []
    seen: set[bytes] = set()
    for gram, cnt in bigram_counts.most_common(4000):
        if cnt >= 2 and gram not in seen:
            seen.add(gram)
            candidates.append((cnt * (len(gram) - 2), gram))
    for w, cnt in word_counts.most_common(6000):
        if cnt >= 2 and w not in seen:
            seen.add(w)
            candidates.append((cnt * (len(w) - 2), w))

    # Deterministic tie-break: (-score, token_bytes) so dictionary is reproducible across runs
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[bytes] = []
    total = 0
    for _, tok in candidates:
        tlen = len(tok)
        if total + tlen > ds:
            continue
        chosen.append(tok)
        total += tlen
        if total >= ds - 8:
            break
    # Highest-frequency tokens go LAST (closest to distance 1 in LZ77 window!)
    chosen.reverse()
    buf = b"".join(chosen)
    if len(buf) < ds:
        need = ds - len(buf)
        pad_parts: list[bytes] = []
        pad_len = 0
        for d in sample:
            if not d:
                continue
            pad_parts.append(d)
            pad_len += len(d) + 1
            if pad_len >= need:
                break
        pad = b" ".join(pad_parts)[:need]
        buf = pad + buf
    out = buf[-ds:]
    return out if out else b" "


def train_deflate_zdict_zstd_cli(
    docs_utf8: Sequence[bytes],
    *,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    max_sample_docs: int = 2500,
) -> bytes | None:
    """Train a `<= 32 KiB` raw preset dictionary via optional `zstd --train` CLI (returns `None` if unavailable)."""
    ds = require_strict_int(dict_size, "dict_size")
    if ds < 1 or ds > MAX_ZDICT_BYTES:
        raise ValueError(f"dict_size must be in 1..{MAX_ZDICT_BYTES}, got {ds}")
    zstd_bin = find_cli_binary("zstd")
    if zstd_bin is None:
        return None
    step = max(1, len(docs_utf8) // max(1, int(max_sample_docs)))
    usable = [d for d in docs_utf8[::step][:max_sample_docs] if len(d) >= 32]
    if len(usable) < 16 or sum(len(d) for d in usable) < 4096:
        return None

    with tempfile.TemporaryDirectory(prefix="fstx_zdict_") as td:
        td_p = Path(td)
        sample_dir = td_p / "samples"
        sample_dir.mkdir()
        for idx, d in enumerate(usable):
            (sample_dir / f"d{idx:05d}.txt").write_bytes(d)
        dict_path = td_p / "corpus.zdict"
        res = subprocess.run(
            [zstd_bin, "--train", f"--maxdict={ds}", "-r", str(sample_dir), "-o", str(dict_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not dict_path.is_file():
            return None
        raw = dict_path.read_bytes()
        if not raw:
            return None
        # Zstd dictionary stores raw frequency-ordered corpus tail at the end of the buffer
        tail = raw[-ds:] if len(raw) >= ds else raw
        return tail if tail else None


def train_deflate_zdict(
    texts: Sequence[str],
    *,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    trainer: DictTrainer = "auto",
) -> tuple[bytes, str]:
    """Train a `1..=32768 B` preset dictionary for `deflate-raw-zdict`, returning `(zdict_bytes, trainer_used)`."""
    if trainer not in ("auto", "zstd", "python"):
        raise ValueError(f"Unsupported dict trainer={trainer!r}; expected 'auto', 'zstd', or 'python'")
    ds = require_strict_int(dict_size, "dict_size")
    if ds < 1 or ds > MAX_ZDICT_BYTES:
        raise ValueError(f"dict_size must be in 1..{MAX_ZDICT_BYTES}, got {ds}")

    docs_utf8 = [str(t).encode("utf-8") for t in texts]
    if trainer == "zstd":
        zd = train_deflate_zdict_zstd_cli(docs_utf8, dict_size=ds)
        if zd is None:
            raise RuntimeError("zstd --train failed or zstd CLI unavailable (or corpus too small)")
        return zd, "zstd"
    if trainer == "auto":
        zd = train_deflate_zdict_zstd_cli(docs_utf8, dict_size=ds)
        if zd is not None:
            return zd, "zstd"
    return train_deflate_zdict_python(docs_utf8, dict_size=ds), "python"


def encode_text_frame_payload(texts: Sequence[str]) -> bytes:
    """Encode `<= docsPerFrame` UTF-8 strings as length-prefixed `<I len + utf8_bytes`."""
    parts: list[bytes] = []
    for text in texts:
        raw = str(text).encode("utf-8")
        parts.append(struct.pack("<I", len(raw)))
        parts.append(raw)
    return b"".join(parts)


def decode_text_frame_payload(payload: bytes | memoryview, expected_count: int | None = None) -> list[str]:
    """Decode length-prefixed `<I len + utf8_bytes` strings from a decompressed frame."""
    buf = bytes(payload)
    n = len(buf)
    pos = 0
    out: list[str] = []
    while pos < n:
        if pos + 4 > n:
            raise ValueError(f"Truncated string length header at byte {pos} of frame ({n} B)")
        slen = int(struct.unpack_from("<I", buf, pos)[0])
        pos += 4
        end = pos + slen
        if end > n:
            raise ValueError(f"Truncated string payload at byte {pos} (need {slen} B, have {n - pos} B)")
        out.append(buf[pos:end].decode("utf-8"))
        pos = end
    if expected_count is not None and len(out) != expected_count:
        raise ValueError(f"Frame doc count mismatch: expected {expected_count}, decoded {len(out)}")
    return out


def _decode_frame_slot(payload: bytes, slot: int, expected_count: int) -> str:
    """Decode string ``slot`` of a frame after checking every length prefix and the doc count."""
    n = len(payload)
    pos = count = 0
    span: tuple[int, int] | None = None
    while pos < n:
        if pos + 4 > n:
            raise ValueError(f"Truncated string length header at byte {pos} of frame ({n} B)")
        end = pos + 4 + int(struct.unpack_from("<I", payload, pos)[0])
        if end > n:
            raise ValueError(f"Truncated string payload at byte {pos + 4} (frame has {n} B)")
        if count == slot:
            span = (pos + 4, end)
        count += 1
        pos = end
    if count != expected_count or span is None:
        raise ValueError(f"Frame doc count mismatch: expected {expected_count}, decoded {count}")
    return payload[span[0] : span[1]].decode("utf-8")


def compress_frame_bytes(
    raw: bytes,
    frame_codec: FrameCodec,
    *,
    deflate_level: int = 9,
    zdict: bytes | None = None,
) -> bytes:
    """Compress a single frame payload with `deflate-raw`, `deflate-raw-zdict`, or `zstd-19`."""
    if frame_codec == "deflate-raw":
        comp = zlib.compressobj(level=int(deflate_level), method=zlib.DEFLATED, wbits=-15)
        return comp.compress(raw) + comp.flush()
    if frame_codec == "deflate-raw-zdict":
        if zdict is None or not (1 <= len(zdict) <= MAX_ZDICT_BYTES):
            raise ValueError(
                f"frame_codec='deflate-raw-zdict' requires zdict of 1..{MAX_ZDICT_BYTES} bytes"
            )
        comp = zlib.compressobj(level=int(deflate_level), method=zlib.DEFLATED, wbits=-15, zdict=zdict)
        return comp.compress(raw) + comp.flush()
    if frame_codec == "zstd-19":
        return compress_zstd_cli(raw, level=19, threads=1)
    raise ValueError(
        f"Unsupported frame_codec={frame_codec!r}; expected 'deflate-raw', 'deflate-raw-zdict', or 'zstd-19'"
    )


def _inflate_raw_frame(comp: bytes | memoryview, zdict: bytes | None) -> bytes:
    """Inflate exactly one raw-DEFLATE stream; a truncated stream or trailing bytes is corruption."""
    dec = zlib.decompressobj(wbits=-15) if zdict is None else zlib.decompressobj(wbits=-15, zdict=zdict)
    try:
        out = dec.decompress(comp) + dec.flush()
    except zlib.error as exc:
        raise ValueError(f"Corrupt deflate frame: {exc}") from exc
    if not dec.eof or dec.unused_data:
        raise ValueError("Corrupt deflate frame: truncated stream or trailing bytes")
    return out


def decompress_frame_bytes(
    comp: bytes | memoryview,
    frame_codec: FrameCodec,
    *,
    zdict: bytes | None = None,
) -> bytes:
    """Decompress a single frame payload with `deflate-raw`, `deflate-raw-zdict`, or `zstd-19`."""
    if frame_codec == "deflate-raw":
        return _inflate_raw_frame(comp, None)
    if frame_codec == "deflate-raw-zdict":
        if zdict is None or not (1 <= len(zdict) <= MAX_ZDICT_BYTES):
            raise ValueError(
                f"frame_codec='deflate-raw-zdict' requires zdict of 1..{MAX_ZDICT_BYTES} bytes"
            )
        return _inflate_raw_frame(comp, zdict)
    if frame_codec == "zstd-19":
        return decompress_zstd_cli(bytes(comp))
    raise ValueError(
        f"Unsupported frame_codec={frame_codec!r}; expected 'deflate-raw', 'deflate-raw-zdict', or 'zstd-19'"
    )


def _encode_chunked_u32_u16_offsets(
    frame_lens: Sequence[int],
    *,
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode per-frame lengths as `(chunk_base_u64, frame_lens_u16)` every `chunk_frames` frames."""
    cf = require_strict_int(chunk_frames, "chunk_frames")
    if cf <= 0:
        raise ValueError(f"chunk_frames must be positive, got {cf}")
    num_frames = len(frame_lens)
    max_len = max(frame_lens, default=0)
    if max_len > 0xFFFF:
        raise ValueError(
            f"offset_encoding='chunked_u32_u16' cannot encode frame of {max_len} B (> 65535 B); use 'u64'"
        )
    lens_u16 = np.asarray(frame_lens, dtype="<u2")
    num_chunks = (num_frames + cf - 1) // cf if num_frames > 0 else 0
    chunk_base = np.zeros(num_chunks + 1, dtype="<u8")
    cursor = 0
    for ci in range(num_chunks):
        s0 = ci * cf
        s1 = min(num_frames, s0 + cf)
        cursor += int(np.sum(lens_u16[s0:s1], dtype=np.uint64))
        chunk_base[ci + 1] = cursor
    return chunk_base, lens_u16


def _reconstruct_offsets_from_chunked(
    chunk_base_u64: np.ndarray,
    frame_lens_u16: np.ndarray,
    *,
    num_frames: int,
    chunk_frames: int,
) -> np.ndarray:
    """Expand `(chunk_base_u64, frame_lens_u16)` into contiguous `frame_offsets_u64[num_frames + 1]`."""
    out = np.zeros(num_frames + 1, dtype=np.uint64)
    if num_frames == 0:
        return out
    num_chunks = (num_frames + chunk_frames - 1) // chunk_frames
    if chunk_base_u64.size != num_chunks + 1:
        raise ValueError(
            f"chunk_base_u64 length {chunk_base_u64.size} != expected {num_chunks + 1}"
        )
    if frame_lens_u16.size != num_frames:
        raise ValueError(f"frame_lens_u16 length {frame_lens_u16.size} != expected {num_frames}")
    if int(chunk_base_u64[0]) != 0:
        raise ValueError("Corrupt chunk_base_u64: first element must be 0")
    for ci in range(num_chunks):
        s0 = ci * chunk_frames
        s1 = min(num_frames, s0 + chunk_frames)
        base = int(chunk_base_u64[ci])
        csum = np.cumsum(frame_lens_u16[s0:s1].astype(np.uint64))
        out[s0 + 1 : s1 + 1] = np.uint64(base) + csum
        if int(out[s1]) != int(chunk_base_u64[ci + 1]):
            raise ValueError(
                f"Corrupt chunk_base_u64 at chunk {ci}: cumulative {int(out[s1])} != {int(chunk_base_u64[ci + 1])}"
            )
    return out


def _prepare_text_frames_and_metadata(
    texts: Sequence[str],
    *,
    frame_codec: FrameCodec,
    docs_per_frame: int | None,
    doc_order: TextDocOrder,
    doc_id_perm: np.ndarray | None,
    deflate_level: int,
    max_workers: int,
    zdict: bytes | None,
    dict_size: int,
    dict_trainer: DictTrainer,
    offset_encoding: OffsetEncoding,
    chunk_frames: int,
    frame_checksums: bool = False,
) -> tuple[dict[str, Any], dict[str, bytes | np.ndarray], bytes, dict[str, Any]]:
    """Shared encoder producing `(base_header, meta_sections, frames_blob, build_metrics)`."""
    if frame_codec not in ("deflate-raw", "deflate-raw-zdict", "zstd-19"):
        raise ValueError(f"Unsupported frame_codec={frame_codec!r}")
    if doc_order not in ("identity", "rgp", "bp", "custom"):
        raise ValueError(f"Unsupported doc_order={doc_order!r}")
    if offset_encoding not in ("u64", "chunked_u32_u16"):
        raise ValueError(f"Unsupported offset_encoding={offset_encoding!r}")

    eff_dpf = (
        DEFAULT_ZDICT_DOCS_PER_FRAME
        if (docs_per_frame is None and frame_codec == "deflate-raw-zdict")
        else (DEFAULT_DOCS_PER_FRAME if docs_per_frame is None else docs_per_frame)
    )
    dpf = require_strict_int(eff_dpf, "docs_per_frame")
    if dpf <= 0:
        raise ValueError(f"docs_per_frame must be positive, got {docs_per_frame}")
    cf = require_strict_int(chunk_frames, "chunk_frames")
    if cf <= 0:
        raise ValueError(f"chunk_frames must be positive, got {chunk_frames}")

    num_docs = len(texts)
    perm: np.ndarray | None = None
    if doc_id_perm is not None:
        perm = validate_doc_id_perm(doc_id_perm, num_docs)
    elif doc_order != "identity" and num_docs > 0:
        raise ValueError(f"doc_order={doc_order!r} requires an explicit doc_id_perm")
    eff_doc_order = resolve_doc_order_for_header(doc_order, perm, num_docs)

    ordered_texts = [str(texts[int(i)]) for i in perm.tolist()] if perm is not None else [str(t) for t in texts]
    num_frames = (num_docs + dpf - 1) // dpf if num_docs > 0 else 0

    eff_zdict: bytes | None = None
    trainer_used = "none"
    if frame_codec == "deflate-raw-zdict":
        if zdict is not None:
            eff_zdict = bytes(zdict)
            if not (1 <= len(eff_zdict) <= MAX_ZDICT_BYTES):
                raise ValueError(
                    f"Explicit zdict must be 1..{MAX_ZDICT_BYTES} bytes, got {len(eff_zdict)}"
                )
            trainer_used = "explicit"
        else:
            eff_zdict, trainer_used = train_deflate_zdict(
                ordered_texts, dict_size=dict_size, trainer=dict_trainer
            )

    raw_frames: list[bytes] = []
    raw_utf8_bytes = 0
    for fi in range(num_frames):
        chunk = ordered_texts[fi * dpf : (fi + 1) * dpf]
        raw_utf8_bytes += sum(len(s.encode("utf-8")) for s in chunk)
        raw_frames.append(encode_text_frame_payload(chunk))
    raw_framed_bytes = sum(len(f) for f in raw_frames)

    if num_frames == 0:
        comp_frames: list[bytes] = []
    elif int(max_workers) > 1 and num_frames >= 8:
        def _comp_one(raw: bytes) -> bytes:
            return compress_frame_bytes(raw, frame_codec, deflate_level=deflate_level, zdict=eff_zdict)

        with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            comp_frames = list(pool.map(_comp_one, raw_frames))
    else:
        comp_frames = [
            compress_frame_bytes(raw, frame_codec, deflate_level=deflate_level, zdict=eff_zdict)
            for raw in raw_frames
        ]

    frame_lens = [len(cf_bytes) for cf_bytes in comp_frames]
    frames_blob = b"".join(comp_frames)

    use_v2 = frame_codec == "deflate-raw-zdict" or offset_encoding != "u64"
    schema_version = FSTX_V2_SCHEMA_VERSION if use_v2 else FSTX_V1_SCHEMA_VERSION

    meta_sections: dict[str, bytes | np.ndarray] = {}
    if eff_zdict is not None:
        meta_sections[ZDICT_SECTION_NAME] = eff_zdict
    if offset_encoding == "chunked_u32_u16":
        chunk_base_u64, frame_lens_u16 = _encode_chunked_u32_u16_offsets(frame_lens, chunk_frames=cf)
        meta_sections["chunk_base_u64"] = chunk_base_u64
        meta_sections["frame_lens_u16"] = frame_lens_u16
    else:
        frame_offsets = np.zeros(num_frames + 1, dtype="<u8")
        cursor = 0
        for fi, flen in enumerate(frame_lens):
            cursor += flen
            frame_offsets[fi + 1] = cursor
        meta_sections["frame_offsets_u64"] = frame_offsets
    if perm is not None:
        meta_sections["doc_id_perm_u32"] = perm.astype("<u4", copy=False)
    if frame_checksums:
        meta_sections[FRAME_CRC32_SECTION_NAME] = np.asarray(
            [zlib.crc32(raw) for raw in raw_frames], dtype="<u4"
        )

    base_header: dict[str, Any] = {
        "schemaVersion": schema_version,
        "frameCodec": frame_codec,
        "docsPerFrame": dpf,
        "numDocs": num_docs,
        "numFrames": num_frames,
        "docOrder": eff_doc_order,
    }
    if use_v2:
        base_header["offsetEncoding"] = offset_encoding
        if offset_encoding == "chunked_u32_u16":
            base_header["chunkFrames"] = cf
    if eff_zdict is not None:
        base_header["dictSection"] = ZDICT_SECTION_NAME
        base_header["dictBytes"] = len(eff_zdict)
    if frame_checksums:
        # Optional, additive keys: older readers ignore them; this reader verifies them.
        base_header["frameChecksum"] = "crc32"
        if eff_zdict is not None:
            base_header["dictCrc32"] = zlib.crc32(eff_zdict)

    metrics = {
        "num_docs": num_docs,
        "num_frames": num_frames,
        "docs_per_frame": dpf,
        "doc_order": eff_doc_order,
        "raw_utf8_bytes": raw_utf8_bytes,
        "raw_framed_bytes": raw_framed_bytes,
        "compressed_frames_bytes": len(frames_blob),
        "schema_version": schema_version,
        "dict_bytes": len(eff_zdict) if eff_zdict is not None else 0,
        "dict_trainer_used": trainer_used,
        "offset_encoding": offset_encoding,
    }
    return base_header, meta_sections, frames_blob, metrics


def pack_seekable_text_store(
    texts: Sequence[str] | Sequence[Mapping[str, Any]],
    out_path: str | Path,
    *,
    frame_codec: FrameCodec = "deflate-raw",
    docs_per_frame: int | None = None,
    doc_order: TextDocOrder = "identity",
    doc_id_perm: np.ndarray | None = None,
    deflate_level: int = 9,
    max_workers: int = 1,
    zdict: bytes | None = None,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    dict_trainer: DictTrainer = "auto",
    offset_encoding: OffsetEncoding = "u64",
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
    frame_checksums: bool = False,
    allowed_public_columns: Sequence[str] | None = None,
    private_enclave: bool = False,
) -> SeekableTextBuildStats:
    """Pack documents into a single-file `FSTX0001` (v1 or v2) seekable frame container.

    Parameters
    ----------
    texts:
        External-ID-ordered document strings (`texts[external_doc_id]`), or records (mappings) rendered
        from `allowed_public_columns` only; PII-like columns are refused unless `private_enclave`.
    frame_codec:
        `"deflate-raw"` (v1, default 64 docs/frame), `"deflate-raw-zdict"` (v2, default 8 docs/frame
        with 32 KiB RFC-1951 preset dictionary, `0 B` WASM), or `"zstd-19"` (v1).
    docs_per_frame:
        Documents per compressed frame. Defaults to `8` for `"deflate-raw-zdict"` and `64` otherwise.
    offset_encoding:
        `"u64"` (default) or `"chunked_u32_u16"` (v2 compact offsets for `docs_per_frame=1`).
    frame_checksums:
        Add a `frame_crc32_u32` section (CRC-32 of each decompressed frame) and, with a preset
        dictionary, a `dictCrc32` header key. Raw DEFLATE carries no checksum, so without these a
        damaged dictionary can inflate to wrong text silently. Off by default to keep existing
        artifacts byte-identical.
    """
    texts, _ = coerce_public_texts(
        texts, allowed_public_columns=allowed_public_columns, private_enclave=private_enclave
    )
    base_header, meta_sections, frames_blob, m = _prepare_text_frames_and_metadata(
        texts,
        frame_codec=frame_codec,
        docs_per_frame=docs_per_frame,
        doc_order=doc_order,
        doc_id_perm=doc_id_perm,
        deflate_level=deflate_level,
        max_workers=max_workers,
        zdict=zdict,
        dict_size=dict_size,
        dict_trainer=dict_trainer,
        offset_encoding=offset_encoding,
        chunk_frames=chunk_frames,
        frame_checksums=frame_checksums,
    )
    sections: dict[str, bytes | np.ndarray] = dict(meta_sections)
    sections["frames"] = frames_blob

    out_file = write_sectioned_container(out_path, FSTX_V1_MAGIC, base_header, sections)
    total_file_bytes = out_file.stat().st_size
    comp_bytes = int(m["compressed_frames_bytes"])
    num_frames = int(m["num_frames"])
    mean_frame = (comp_bytes / float(num_frames)) if num_frames > 0 else 0.0
    ratio = (int(m["raw_utf8_bytes"]) / float(comp_bytes)) if comp_bytes > 0 else 0.0
    return SeekableTextBuildStats(
        num_docs=int(m["num_docs"]),
        num_frames=num_frames,
        docs_per_frame=int(m["docs_per_frame"]),
        frame_codec=frame_codec,
        doc_order=m["doc_order"],
        raw_utf8_bytes=int(m["raw_utf8_bytes"]),
        raw_framed_bytes=int(m["raw_framed_bytes"]),
        compressed_frames_bytes=comp_bytes,
        total_file_bytes=total_file_bytes,
        mean_frame_bytes=mean_frame,
        compression_ratio=ratio,
        schema_version=str(m["schema_version"]),
        dict_bytes=int(m["dict_bytes"]),
        dict_trainer_used=str(m["dict_trainer_used"]),
        offset_encoding=m["offset_encoding"],
        meta_file_bytes=total_file_bytes - comp_bytes,
    )


def pack_seekable_text_split(
    texts: Sequence[str] | Sequence[Mapping[str, Any]],
    meta_out_path: str | Path,
    frames_out_path: str | Path,
    *,
    frame_codec: FrameCodec = "deflate-raw-zdict",
    docs_per_frame: int | None = None,
    doc_order: TextDocOrder = "identity",
    doc_id_perm: np.ndarray | None = None,
    deflate_level: int = 9,
    max_workers: int = 1,
    zdict: bytes | None = None,
    dict_size: int = DEFAULT_ZDICT_BYTES,
    dict_trainer: DictTrainer = "auto",
    offset_encoding: OffsetEncoding = "u64",
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
    frame_checksums: bool = False,
    allowed_public_columns: Sequence[str] | None = None,
    private_enclave: bool = False,
) -> SeekableTextBuildStats:
    """Pack a split static-CDN `FSTX0001 v2` pair (`text.meta.bin` whole-GET + `text.frames.bin` HTTP Range).

    Records are accepted as for `pack_seekable_text_store` (fail-closed public column projection).
    """
    texts, _ = coerce_public_texts(
        texts, allowed_public_columns=allowed_public_columns, private_enclave=private_enclave
    )
    base_header, meta_sections, frames_blob, m = _prepare_text_frames_and_metadata(
        texts,
        frame_codec=frame_codec,
        docs_per_frame=docs_per_frame,
        doc_order=doc_order,
        doc_id_perm=doc_id_perm,
        deflate_level=deflate_level,
        max_workers=max_workers,
        zdict=zdict,
        dict_size=dict_size,
        dict_trainer=dict_trainer,
        offset_encoding=offset_encoding,
        chunk_frames=chunk_frames,
        frame_checksums=frame_checksums,
    )
    frames_target = Path(frames_out_path)
    frames_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{frames_target.name}.", dir=str(frames_target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(frames_blob)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, frames_target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    base_header["schemaVersion"] = FSTX_V2_SCHEMA_VERSION
    base_header["offsetEncoding"] = offset_encoding
    base_header["framesExternal"] = frames_target.name
    base_header["externalFramesBytes"] = len(frames_blob)
    meta_sections_out: dict[str, bytes | np.ndarray] = dict(meta_sections)
    meta_sections_out["frames"] = b""

    meta_file = write_sectioned_container(meta_out_path, FSTX_V1_MAGIC, base_header, meta_sections_out)
    meta_bytes = meta_file.stat().st_size
    comp_bytes = len(frames_blob)
    total_file_bytes = meta_bytes + comp_bytes
    num_frames = int(m["num_frames"])
    mean_frame = (comp_bytes / float(num_frames)) if num_frames > 0 else 0.0
    ratio = (int(m["raw_utf8_bytes"]) / float(comp_bytes)) if comp_bytes > 0 else 0.0
    return SeekableTextBuildStats(
        num_docs=int(m["num_docs"]),
        num_frames=num_frames,
        docs_per_frame=int(m["docs_per_frame"]),
        frame_codec=frame_codec,
        doc_order=m["doc_order"],
        raw_utf8_bytes=int(m["raw_utf8_bytes"]),
        raw_framed_bytes=int(m["raw_framed_bytes"]),
        compressed_frames_bytes=comp_bytes,
        total_file_bytes=total_file_bytes,
        mean_frame_bytes=mean_frame,
        compression_ratio=ratio,
        schema_version=FSTX_V2_SCHEMA_VERSION,
        dict_bytes=int(m["dict_bytes"]),
        dict_trainer_used=str(m["dict_trainer_used"]),
        offset_encoding=m["offset_encoding"],
        meta_file_bytes=meta_bytes,
    )


class SeekableTextStore(Sequence[str]):
    """Random-access reader for `FSTX0001` (v1 & v2) seekable text frame stores (single or split).

    Also a lazy ``Sequence[str]`` over external doc ids: ``store[i]`` inflates only the frame
    holding ``i``, so it can replace `MmapTextStore` as `HybridRetrievalPipeline` ``doc_texts``.
    """

    def __init__(
        self,
        *,
        header: dict[str, Any],
        frame_offsets: np.ndarray,
        frames_buf: bytes | memoryview,
        doc_id_perm: np.ndarray | None,
        zdict: bytes | None = None,
        frame_crc32: np.ndarray | None = None,
        frames_base_offset: int = 0,
        _mm: mmap_mod.mmap | None = None,
        _file: Any | None = None,
        _frames_mm: mmap_mod.mmap | None = None,
        _frames_file: Any | None = None,
    ) -> None:
        self.header = header
        self.schema_version: str = str(header["schemaVersion"])
        self.frame_codec: FrameCodec = header["frameCodec"]
        self.docs_per_frame: int = int(header["docsPerFrame"])
        self.num_docs: int = int(header["numDocs"])
        self.num_frames: int = int(header["numFrames"])
        self.doc_order: str = str(header["docOrder"])
        self.offset_encoding: OffsetEncoding = header.get("offsetEncoding", "u64")
        self.zdict: bytes | None = zdict
        self._zdict_arr: np.ndarray | None = (
            np.frombuffer(zdict, dtype=np.uint8) if zdict is not None else None
        )
        self.frame_crc32: np.ndarray | None = (
            np.ascontiguousarray(frame_crc32, dtype=np.uint32) if frame_crc32 is not None else None
        )
        self.frame_offsets = np.ascontiguousarray(frame_offsets, dtype=np.uint64)
        self._frames_buf = frames_buf
        self._frames_base_offset: int = int(frames_base_offset)
        self.doc_id_perm = doc_id_perm
        self._ext_to_internal: np.ndarray | None = None
        if doc_id_perm is not None and self.num_docs > 0:
            inv = np.empty(self.num_docs, dtype=np.uint32)
            inv[doc_id_perm] = np.arange(self.num_docs, dtype=np.uint32)
            self._ext_to_internal = inv
        self._mm = _mm
        self._file = _file
        self._frames_mm = _frames_mm
        self._frames_file = _frames_file
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Close views, mappings and files; idempotent, and safe to retry after an interrupted close."""
        self._closed = True
        close_handles(self._frames_buf, self._frames_mm, self._frames_file, self._mm, self._file)
        self._frames_buf = b""
        self._frames_mm = self._frames_file = self._mm = self._file = None

    def __enter__(self) -> SeekableTextStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def stored_block_prefix(self) -> bytes:
        """Return 5B RFC-1951 stored-block header + `zdict` for browser `DecompressionStream('deflate-raw')`."""
        if self.zdict is None:
            raise ValueError(f"Store with frameCodec={self.frame_codec!r} does not carry a preset zdict")
        return rfc1951_stored_block_prefix(self.zdict)

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        frames_path: str | Path | None = None,
        mmap: bool = True,
    ) -> SeekableTextStore:
        """Open a `FSTX0001` (v1 or v2) seekable text store with strict header and section validation."""
        in_path = Path(path)
        _, header, _ = read_sectioned_container_header(in_path, expected_magic=FSTX_V1_MAGIC)
        schema_ver = header.get("schemaVersion")
        if schema_ver not in (FSTX_V1_SCHEMA_VERSION, FSTX_V2_SCHEMA_VERSION):
            raise ValueError(f"Unsupported FSTX0001 schemaVersion={schema_ver!r} in {in_path}")
        frame_codec = header.get("frameCodec")
        if frame_codec not in ("deflate-raw", "deflate-raw-zdict", "zstd-19"):
            raise ValueError(f"Unsupported FSTX0001 frameCodec={frame_codec!r} in {in_path}")
        if frame_codec == "deflate-raw-zdict" and schema_ver != FSTX_V2_SCHEMA_VERSION:
            raise ValueError(
                f"frameCodec='deflate-raw-zdict' requires schemaVersion='2', got {schema_ver!r} in {in_path}"
            )
        doc_order = header.get("docOrder")
        if doc_order not in ("identity", "rgp", "bp", "custom"):
            raise ValueError(f"Unsupported FSTX0001 docOrder={doc_order!r} in {in_path}")
        dpf = require_header_nonneg_int(header, "docsPerFrame")
        if dpf <= 0:
            raise ValueError(f"FSTX0001 docsPerFrame must be > 0, got {dpf} in {in_path}")
        num_docs = require_header_nonneg_int(header, "numDocs")
        num_frames = require_header_nonneg_int(header, "numFrames")
        expected_frames = (num_docs + dpf - 1) // dpf if num_docs > 0 else 0
        if num_frames != expected_frames:
            raise ValueError(
                f"FSTX0001 numFrames={num_frames} != expected {expected_frames} for numDocs={num_docs}, docsPerFrame={dpf}"
            )
        offset_enc = header.get("offsetEncoding", "u64")
        if offset_enc not in ("u64", "chunked_u32_u16"):
            raise ValueError(f"Unsupported FSTX0001 offsetEncoding={offset_enc!r} in {in_path}")
        if offset_enc == "chunked_u32_u16" and schema_ver != FSTX_V2_SCHEMA_VERSION:
            raise ValueError(
                f"offsetEncoding='chunked_u32_u16' requires schemaVersion='2', got {schema_ver!r} in {in_path}"
            )
        chunk_frames = DEFAULT_CHUNK_FRAMES
        if offset_enc == "chunked_u32_u16":
            chunk_frames = require_header_nonneg_int(header, "chunkFrames")
            if chunk_frames <= 0:
                raise ValueError(f"FSTX0001 chunkFrames must be > 0, got {chunk_frames} in {in_path}")

        secs = header["sections"]
        if offset_enc == "u64":
            req_secs: tuple[str, ...] = ("frame_offsets_u64", "frames")
        else:
            req_secs = ("chunk_base_u64", "frame_lens_u16", "frames")
        for req_name in req_secs:
            if req_name not in secs:
                raise ValueError(f"Missing required FSTX0001 section {req_name!r} in {in_path}")

        dict_sec_name: str | None = None
        expected_dict_bytes = 0
        if frame_codec == "deflate-raw-zdict":
            dict_sec_name = header.get("dictSection")
            if dict_sec_name != ZDICT_SECTION_NAME or dict_sec_name not in secs:
                raise ValueError(
                    f"FSTX0001 deflate-raw-zdict requires dictSection={ZDICT_SECTION_NAME!r}, got {dict_sec_name!r} in {in_path}"
                )
            expected_dict_bytes = require_header_nonneg_int(header, "dictBytes")
            if expected_dict_bytes < 1 or expected_dict_bytes > MAX_ZDICT_BYTES:
                raise ValueError(
                    f"FSTX0001 dictBytes must be in 1..{MAX_ZDICT_BYTES}, got {expected_dict_bytes} in {in_path}"
                )
        frame_checksum = header.get("frameChecksum")
        if frame_checksum not in (None, "crc32"):
            raise ValueError(f"Unsupported FSTX0001 frameChecksum={frame_checksum!r} in {in_path}")
        if frame_checksum is not None and FRAME_CRC32_SECTION_NAME not in secs:
            raise ValueError(f"Missing required FSTX0001 section {FRAME_CRC32_SECTION_NAME!r} in {in_path}")
        expected_dict_crc = (
            require_header_nonneg_int(header, "dictCrc32") if "dictCrc32" in header else None
        )

        ext_frames_name = header.get("framesExternal")
        if ext_frames_name is not None and schema_ver != FSTX_V2_SCHEMA_VERSION:
            raise ValueError(
                f"framesExternal requires schemaVersion='2', got {schema_ver!r} in {in_path}"
            )
        ext_frames_path: Path | None = None
        if frames_path is not None:
            ext_frames_path = Path(frames_path)
        elif isinstance(ext_frames_name, str) and ext_frames_name:
            if "/" in ext_frames_name or "\\" in ext_frames_name or ext_frames_name in (".", ".."):
                raise ValueError(f"Unsafe framesExternal name {ext_frames_name!r} in {in_path}")
            ext_frames_path = in_path.parent / ext_frames_name
        elif ext_frames_name is not None:
            raise ValueError(f"Invalid framesExternal value {ext_frames_name!r} in {in_path}")

        mm: mmap_mod.mmap | None = None
        fp: Any | None = None
        fp_handle: Any | None = None
        f_mm: mmap_mod.mmap | None = None
        f_fp: Any | None = None
        ext_fp: Any | None = None
        raw_mv: memoryview | None = None
        held_views: list[memoryview] = []
        try:
            fp_handle, file_size = open_regular_file_nofollow(in_path)
            for sname, meta in secs.items():
                if int(meta["offset"]) + int(meta["nbytes"]) > file_size:
                    raise ValueError(f"Section {sname!r} exceeds file size in {in_path}")
            if mmap and file_size > 0:
                fp = fp_handle
                mm = mmap_mod.mmap(fp.fileno(), 0, access=mmap_mod.ACCESS_READ)
                raw_mv = memoryview(mm)
                raw_buf: bytes | memoryview = raw_mv
            else:
                try:
                    raw_buf = fp_handle.read()
                finally:
                    fp_handle.close()

            def slice_sec(name: str) -> memoryview:
                if name not in secs:
                    raise ValueError(f"Missing FSTX0001 section {name!r} in {in_path}")
                m = secs[name]
                off, nb = int(m["offset"]), int(m["nbytes"])
                return memoryview(raw_buf)[off : off + nb]

            def arr_sec(name: str, dtype: Any, expected_count: int | None = None) -> np.ndarray:
                dt = np.dtype(dtype)
                mv = slice_sec(name)
                try:
                    if len(mv) % dt.itemsize != 0:
                        raise ValueError(
                            f"Section {name!r} byte length {len(mv)} not divisible by {dt.itemsize}"
                        )
                    arr = np.frombuffer(mv, dtype=dt).copy()
                finally:
                    mv.release()
                if expected_count is not None and arr.size != expected_count:
                    raise ValueError(
                        f"Section {name!r} length {arr.size} != expected {expected_count} in {in_path}"
                    )
                return arr

            if offset_enc == "u64":
                frame_offsets = arr_sec("frame_offsets_u64", "<u8", expected_count=num_frames + 1)
            else:
                num_chunks = (num_frames + chunk_frames - 1) // chunk_frames if num_frames > 0 else 0
                chunk_base = arr_sec("chunk_base_u64", "<u8", expected_count=num_chunks + 1)
                frame_lens = arr_sec("frame_lens_u16", "<u2", expected_count=num_frames)
                frame_offsets = _reconstruct_offsets_from_chunked(
                    chunk_base, frame_lens, num_frames=num_frames, chunk_frames=chunk_frames
                )

            zdict_bytes: bytes | None = None
            if dict_sec_name is not None:
                d_mv = slice_sec(dict_sec_name)
                try:
                    if len(d_mv) != expected_dict_bytes:
                        raise ValueError(
                            f"Section {dict_sec_name!r} length {len(d_mv)} != dictBytes={expected_dict_bytes}"
                        )
                    zdict_bytes = bytes(d_mv)
                finally:
                    d_mv.release()
                if expected_dict_crc is not None and zlib.crc32(zdict_bytes) != expected_dict_crc:
                    raise ValueError(f"FSTX0001 {dict_sec_name!r} checksum mismatch in {in_path}")

            frame_crc32 = (
                arr_sec(FRAME_CRC32_SECTION_NAME, "<u4", expected_count=num_frames)
                if frame_checksum is not None
                else None
            )

            doc_id_perm = (
                validate_doc_id_perm(arr_sec("doc_id_perm_u32", "<u4", expected_count=num_docs), num_docs)
                if "doc_id_perm_u32" in secs
                else None
            )

            if ext_frames_path is not None:
                ext_fp, ext_size = open_regular_file_nofollow(ext_frames_path)
                try:
                    if "externalFramesBytes" in header:
                        expected_ext_bytes = require_header_nonneg_int(header, "externalFramesBytes")
                        if ext_size != expected_ext_bytes:
                            raise ValueError(
                                f"FSTX0001 externalFramesBytes={expected_ext_bytes} != actual {ext_size} for {ext_frames_path}"
                            )
                    if mmap and ext_size > 0:
                        f_fp = ext_fp
                        f_mm = mmap_mod.mmap(f_fp.fileno(), 0, access=mmap_mod.ACCESS_READ)
                        f_mv = memoryview(f_mm)
                        held_views.append(f_mv)
                        frames_buf: bytes | memoryview = f_mv
                    else:
                        frames_buf = ext_fp.read()
                        ext_fp.close()
                except BaseException:
                    if f_fp is None and not ext_fp.closed:
                        ext_fp.close()
                    raise
                frames_len = ext_size
                frames_base_offset = 0
                # Release meta mmap if no view points into it anymore
                if raw_mv is not None:
                    raw_mv.release()
                    raw_mv = None
                if mm is not None:
                    mm.close()
                    mm = None
                if fp is not None:
                    fp.close()
                    fp = None
            else:
                f_mv = slice_sec("frames")
                held_views.append(f_mv)
                frames_len = len(f_mv)
                frames_base_offset = int(secs["frames"]["offset"])
                if mmap:
                    frames_buf = f_mv
                else:
                    frames_buf = bytes(f_mv)
                    f_mv.release()
                    held_views.clear()

            if (
                int(frame_offsets[0]) != 0
                or int(frame_offsets[-1]) > frames_len
                or (num_frames > 0 and bool(np.any(frame_offsets[1:] < frame_offsets[:-1])))
            ):
                raise ValueError(f"Corrupt FSTX0001 frame offsets in {in_path}")

            if raw_mv is not None:
                raw_mv.release()
                raw_mv = None

            return cls(
                header=header,
                frame_offsets=frame_offsets,
                frames_buf=frames_buf,
                doc_id_perm=doc_id_perm,
                zdict=zdict_bytes,
                frame_crc32=frame_crc32,
                frames_base_offset=frames_base_offset,
                _mm=mm,
                _file=fp,
                _frames_mm=f_mm,
                _frames_file=f_fp,
            )
        except BaseException:
            close_handles(*held_views, raw_mv, f_mm, f_fp, ext_fp, mm, fp_handle)
            raise

    def frame_byte_range(self, frame_idx: int) -> tuple[int, int]:
        """Return exact file byte range `(start, end)` for HTTP `206` Range fetch of `frame_idx`."""
        fi = int(frame_idx)
        if fi < 0 or fi >= self.num_frames:
            raise IndexError(f"frame_idx {fi} out of range [0, {self.num_frames})")
        base = self._frames_base_offset
        return base + int(self.frame_offsets[fi]), base + int(self.frame_offsets[fi + 1])

    def doc_frame_range(self, doc_id: int) -> tuple[int, int, int]:
        """Return `(frame_idx, file_byte_start, file_byte_end)` for external `doc_id`."""
        did = int(doc_id)
        if did < 0 or did >= self.num_docs:
            raise IndexError(f"doc_id {did} out of range [0, {self.num_docs})")
        internal_id = int(self._ext_to_internal[did]) if self._ext_to_internal is not None else did
        fi = internal_id // self.docs_per_frame
        b0, b1 = self.frame_byte_range(fi)
        return fi, b0, b1

    def _inflate_frame(self, frame_idx: int) -> tuple[bytes, int]:
        """Return `(payload, doc_count)` for `frame_idx`, verified against its CRC-32 when stored."""
        if self._closed:
            raise ValueError("I/O operation on closed SeekableTextStore")
        fi = int(frame_idx)
        if fi < 0 or fi >= self.num_frames:
            raise IndexError(f"frame_idx {fi} out of range [0, {self.num_frames})")
        s0 = int(self.frame_offsets[fi])
        s1 = int(self.frame_offsets[fi + 1])
        raw = decompress_frame_bytes(self._frames_buf[s0:s1], self.frame_codec, zdict=self.zdict)
        if self.frame_crc32 is not None and zlib.crc32(raw) != int(self.frame_crc32[fi]):
            raise ValueError(f"FSTX0001 frame {fi} checksum mismatch")
        return raw, min(self.docs_per_frame, self.num_docs - fi * self.docs_per_frame)

    def read_frame(self, frame_idx: int) -> list[str]:
        """Decompress and decode all strings inside `frame_idx`."""
        raw, expected = self._inflate_frame(frame_idx)
        return decode_text_frame_payload(raw, expected_count=expected)

    def get_doc(self, doc_id: int) -> str:
        """Retrieve a single document by external `doc_id`, inflating only its frame and decoding one slot."""
        if self._closed:
            raise ValueError("I/O operation on closed SeekableTextStore")
        did = int(doc_id)
        if did < 0 or did >= self.num_docs:
            raise IndexError(f"doc_id {did} out of range [0, {self.num_docs})")
        internal_id = int(self._ext_to_internal[did]) if self._ext_to_internal is not None else did
        fi = internal_id // self.docs_per_frame
        raw, expected = self._inflate_frame(fi)
        return _decode_frame_slot(raw, internal_id - fi * self.docs_per_frame, expected)

    def _get_docs_python(self, internal_ids: Sequence[int]) -> list[str]:
        """Pure-Python slot-only batch hydration caching raw inflated frame bytes per touched frame."""
        raw_cache: dict[int, tuple[bytes, int]] = {}
        out: list[str] = []
        dpf = self.docs_per_frame
        for internal_id in internal_ids:
            fi = internal_id // dpf
            slot = internal_id - fi * dpf
            entry = raw_cache.get(fi)
            if entry is None:
                entry = self._inflate_frame(fi)
                raw_cache[fi] = entry
            out.append(_decode_frame_slot(entry[0], slot, entry[1]))
        return out

    def _get_docs_native(self, lib: ctypes.CDLL, internal_ids: Sequence[int]) -> list[str]:
        """GIL-free single-call native `libz` batch hydration with automatic overflow handling."""
        n = len(internal_ids)
        ids_buf, starts_buf, lens_buf, out_buf = _get_fstx_tls_buffers(n)
        ids_buf[:n] = internal_ids
        frames_buf = self._frames_buf
        frames_arr = np.frombuffer(frames_buf, dtype=np.uint8)
        total_out = ctypes.c_uint64(0)
        overflow_ptr = ctypes.c_void_p(0)
        err_frame = ctypes.c_uint32(0)
        try:
            frames_ptr = int(frames_arr.ctypes.data) if frames_arr.size > 0 else 0
            offsets_ptr = int(self.frame_offsets.ctypes.data)
            crc_ptr = int(self.frame_crc32.ctypes.data) if self.frame_crc32 is not None else 0
            zdict_arr = self._zdict_arr
            zdict_ptr = int(zdict_arr.ctypes.data) if (zdict_arr is not None and zdict_arr.size > 0) else 0
            zdict_len = int(zdict_arr.size) if zdict_arr is not None else 0

            rc = int(
                lib.fstx_inflate_batch(
                    frames_ptr,
                    int(frames_arr.size),
                    offsets_ptr,
                    int(self.num_frames),
                    crc_ptr,
                    zdict_ptr,
                    zdict_len,
                    int(self.docs_per_frame),
                    int(self.num_docs),
                    int(ids_buf.ctypes.data),
                    n,
                    int(out_buf.ctypes.data),
                    int(out_buf.nbytes),
                    int(starts_buf.ctypes.data),
                    int(lens_buf.ctypes.data),
                    ctypes.byref(total_out),
                    ctypes.byref(overflow_ptr),
                    ctypes.byref(err_frame),
                )
            )
            if rc < 0:
                fi = int(err_frame.value)
                if rc == -8:
                    raise ValueError(f"FSTX0001 frame {fi} checksum mismatch")
                if rc == -6:
                    raise ValueError("Corrupt deflate frame: truncated stream or trailing bytes")
                if rc in (-4, -5, -7):
                    raise ValueError(f"Corrupt deflate frame: native libz inflate failed (rc={rc}, frame={fi})")
                if rc == -9:
                    raise ValueError(f"Corrupt FSTX0001 frame payload in frame {fi}")
                if rc == -11:
                    raise ValueError(f"Corrupt FSTX0001 frame offsets in frame {fi}")
                if rc == -3:
                    raise IndexError("doc_id out of range during batch hydration")
                raise MemoryError(f"Native libz batch hydration failed (rc={rc})")

            total = int(total_out.value)
            if rc == 1:
                raw_bytes = ctypes.string_at(overflow_ptr.value, total)
            else:
                raw_bytes = out_buf[:total].tobytes()
        finally:
            del frames_arr
            if overflow_ptr.value:
                lib.fstx_free_buffer(overflow_ptr)

        starts_l = starts_buf[:n].tolist()
        lens_l = lens_buf[:n].tolist()
        return [raw_bytes[s : s + ln].decode("utf-8") for s, ln in zip(starts_l, lens_l)]

    def get_docs(self, doc_ids: Sequence[int]) -> list[str]:
        """Retrieve multiple documents by external `doc_id`, decompressing each touched frame once."""
        if self._closed:
            raise ValueError("I/O operation on closed SeekableTextStore")
        n = len(doc_ids)
        if n == 0:
            return []
        num_docs = self.num_docs
        ext_map = self._ext_to_internal
        internal_ids: list[int] = []
        if ext_map is None:
            for raw_id in doc_ids:
                did = int(raw_id)
                if did < 0 or did >= num_docs:
                    raise IndexError(f"doc_id {did} out of range [0, {num_docs})")
                internal_ids.append(did)
        else:
            for raw_id in doc_ids:
                did = int(raw_id)
                if did < 0 or did >= num_docs:
                    raise IndexError(f"doc_id {did} out of range [0, {num_docs})")
                internal_ids.append(int(ext_map[did]))

        if (
            self.frame_codec in ("deflate-raw", "deflate-raw-zdict")
            and type(self)._inflate_frame is _DEFAULT_INFLATE_FRAME
        ):
            lib = get_fstx_libz_batch_lib()
            if lib is not None:
                return self._get_docs_native(lib, internal_ids)
        return self._get_docs_python(internal_ids)

    def __len__(self) -> int:
        return self.num_docs

    def __getitem__(self, idx: Any) -> Any:
        if self._closed:
            raise ValueError("I/O operation on closed SeekableTextStore")
        if isinstance(idx, slice):
            return self.get_docs(range(*idx.indices(self.num_docs)))
        if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)):
            raise TypeError(
                f"SeekableTextStore indices must be integers or slices, got {type(idx).__name__}"
            )
        i = int(idx)
        return self.get_doc(i + self.num_docs if i < 0 else i)

    def _iter_docs(self) -> Iterator[str]:
        if self._ext_to_internal is None:
            for fi in range(self.num_frames):
                yield from self.read_frame(fi)
            return
        for start in range(0, self.num_docs, _ITER_DOC_BLOCK):
            yield from self.get_docs(range(start, min(self.num_docs, start + _ITER_DOC_BLOCK)))

    def __iter__(self) -> Iterator[str]:
        """Yield documents in external-id order, inflating each frame once without a permutation."""
        if self._closed:
            raise ValueError("I/O operation on closed SeekableTextStore")
        return self._iter_docs()


_DEFAULT_INFLATE_FRAME = SeekableTextStore._inflate_frame


def open_seekable_text_store(
    path: str | Path,
    *,
    frames_path: str | Path | None = None,
    mmap: bool = True,
) -> SeekableTextStore:
    """Convenience loader for `FSTX0001` (v1 or v2, single-file or split-CDN)."""
    return SeekableTextStore.open(path, frames_path=frames_path, mmap=mmap)


def _extract_unique_trigrams_u32(raw: bytes) -> np.ndarray:
    """Return sorted unique collision-free 24-bit trigrams `(b0<<16)|(b1<<8)|b2` from UTF-8 bytes."""
    if len(raw) < 3:
        return np.empty(0, dtype=np.uint32)
    arr = np.frombuffer(raw, dtype=np.uint8)
    tri = (
        (arr[:-2].astype(np.uint32) << np.uint32(16))
        | (arr[1:-1].astype(np.uint32) << np.uint32(8))
        | arr[2:].astype(np.uint32)
    )
    return np.unique(tri)


def _decode_vbyte_delta_slice(buf: bytes | memoryview, s0: int, s1: int) -> np.ndarray:
    """Decode delta-encoded VByte `uint32` frame IDs from `buf[s0:s1]`."""
    if s1 <= s0:
        return np.empty(0, dtype=np.uint32)
    chunk = np.frombuffer(buf, dtype=np.uint8, count=s1 - s0, offset=s0)
    if not bool(np.any(chunk & np.uint8(0x80))):
        return np.cumsum(chunk, dtype=np.uint32)
    out: list[int] = []
    acc = 0
    pos = s0
    while pos < s1:
        val = 0
        shift = 0
        while True:
            if pos >= s1:
                raise ValueError("Truncated VByte trigram posting list")
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
            if shift > 35:
                raise ValueError("Corrupt VByte trigram posting list (>35 bit shift)")
        acc += val
        out.append(acc)
    return np.asarray(out, dtype=np.uint32)


def _perm_crc32(perm: np.ndarray | None) -> int:
    if perm is None or perm.size == 0:
        return 0
    return int(zlib.crc32(np.ascontiguousarray(perm, dtype="<u4").tobytes()) & 0xFFFFFFFF)


class FrameTrigramFilter:
    """Opt-in collision-free 24-bit frame-aligned trigram substring filter for `SeekableTextStore`.

    Each unique 3-byte UTF-8 trigram stores its sorted frame list as whichever representation is
    smaller: delta-encoded VByte (sparse) or a `ceil(num_frames / 8)`-byte dense bitset. Guarantees
    100% zero-FN recall: queries `< 3` UTF-8 bytes fall back explicitly to scanning all frames, and
    all candidate frames are verified with exact substring matching after frame hydration.
    """

    def __init__(
        self,
        *,
        num_docs: int,
        num_frames: int,
        docs_per_frame: int,
        perm_crc32: int,
        keys: np.ndarray,
        posting_offsets: np.ndarray,
        is_bitset_bits: bytes,
        postings_blob: bytes,
    ) -> None:
        self.num_docs = int(num_docs)
        self.num_frames = int(num_frames)
        self.docs_per_frame = int(docs_per_frame)
        self.perm_crc32 = int(perm_crc32)
        self.keys = np.ascontiguousarray(keys, dtype=np.uint32)
        self.posting_offsets = np.ascontiguousarray(posting_offsets, dtype=np.uint64)
        self._is_bitset_bits = bytes(is_bitset_bits)
        self._postings_blob = bytes(postings_blob)
        self._bitset_bytes = (self.num_frames + 7) // 8

    @property
    def num_keys(self) -> int:
        return int(self.keys.size)

    @property
    def index_bytes(self) -> int:
        """Compact binary footprint (keys + offsets + bitset flags + hybrid postings)."""
        off_width = 4 if len(self._postings_blob) <= 0xFFFFFFFF else 8
        return (
            int(self.keys.size) * 4
            + int(self.posting_offsets.size) * off_width
            + len(self._is_bitset_bits)
            + len(self._postings_blob)
        )

    @classmethod
    def build(
        cls,
        source: SeekableTextStore | Sequence[str],
        *,
        docs_per_frame: int | None = None,
    ) -> FrameTrigramFilter:
        """Build an exact frame-aligned 24-bit trigram filter from a `SeekableTextStore` or texts."""
        if isinstance(source, SeekableTextStore):
            if source.closed:
                raise ValueError("I/O operation on closed SeekableTextStore")
            num_docs = source.num_docs
            num_frames = source.num_frames
            dpf = source.docs_per_frame
            perm_crc = _perm_crc32(source.doc_id_perm)
            frame_iter = (source.read_frame(fi) for fi in range(num_frames))
        else:
            dpf = require_strict_int(
                DEFAULT_ZDICT_DOCS_PER_FRAME if docs_per_frame is None else docs_per_frame,
                "docs_per_frame",
            )
            if dpf <= 0:
                raise ValueError(f"docs_per_frame must be positive, got {dpf}")
            num_docs = len(source)
            num_frames = (num_docs + dpf - 1) // dpf if num_docs > 0 else 0
            perm_crc = 0
            frame_iter = (
                [str(t) for t in source[fi * dpf : (fi + 1) * dpf]] for fi in range(num_frames)
            )

        all_k: list[np.ndarray] = []
        all_f: list[np.ndarray] = []
        for fi, frame_docs in enumerate(frame_iter):
            per_doc: list[np.ndarray] = []
            for doc in frame_docs:
                ut = _extract_unique_trigrams_u32(doc.encode("utf-8"))
                if ut.size:
                    per_doc.append(ut)
            if per_doc:
                merged = per_doc[0] if len(per_doc) == 1 else np.unique(np.concatenate(per_doc))
                all_k.append(merged)
                all_f.append(np.full(merged.size, fi, dtype=np.uint32))

        if not all_k:
            return cls(
                num_docs=num_docs,
                num_frames=num_frames,
                docs_per_frame=dpf,
                perm_crc32=perm_crc,
                keys=np.empty(0, dtype=np.uint32),
                posting_offsets=np.zeros(1, dtype=np.uint64),
                is_bitset_bits=b"",
                postings_blob=b"",
            )

        k = np.concatenate(all_k)
        f = np.concatenate(all_f)
        order = np.lexsort((f, k))
        k = k[order]
        f = f[order]

        first = np.ones(len(k), dtype=np.bool_)
        first[1:] = k[1:] != k[:-1]
        starts = np.flatnonzero(first)
        ukeys = np.ascontiguousarray(k[starts], dtype=np.uint32)
        ends = np.append(starts[1:], len(k))

        bitset_bytes = (num_frames + 7) // 8
        postings_out = bytearray()
        offsets = np.zeros(len(ukeys) + 1, dtype=np.uint64)
        bitset_flags: list[int] = []

        for idx in range(len(ukeys)):
            s0, s1 = int(starts[idx]), int(ends[idx])
            frames_slice = f[s0:s1]
            deltas = np.empty(frames_slice.size, dtype=np.uint32)
            deltas[0] = frames_slice[0]
            if frames_slice.size > 1:
                deltas[1:] = frames_slice[1:] - frames_slice[:-1]
            vb = encode_vbyte(deltas)
            if bitset_bytes > 0 and len(vb) > bitset_bytes:
                bs = np.zeros(bitset_bytes, dtype=np.uint8)
                np.bitwise_or.at(
                    bs,
                    frames_slice >> np.uint32(3),
                    (np.uint8(1) << (frames_slice & np.uint32(7))).astype(np.uint8),
                )
                postings_out.extend(bs.tobytes())
                bitset_flags.append(1)
            else:
                postings_out.extend(vb)
                bitset_flags.append(0)
            offsets[idx + 1] = len(postings_out)

        return cls(
            num_docs=num_docs,
            num_frames=num_frames,
            docs_per_frame=dpf,
            perm_crc32=perm_crc,
            keys=ukeys,
            posting_offsets=offsets,
            is_bitset_bits=pack_bit_flags(bitset_flags),
            postings_blob=bytes(postings_out),
        )

    def candidate_frames(self, needle: str | bytes) -> np.ndarray | None:
        """Return sorted candidate `uint32` frame indices, or `None` when `len(needle) < 3` UTF-8 bytes."""
        needle_b = needle.encode("utf-8") if isinstance(needle, str) else bytes(needle)
        if len(needle_b) < 3:
            return None
        if self.num_frames == 0 or self.keys.size == 0:
            return np.empty(0, dtype=np.uint32)

        q_tris = _extract_unique_trigrams_u32(needle_b)
        sparse_entries: list[tuple[int, int, int]] = []
        dense_entries: list[tuple[int, int]] = []
        for tri in q_tris.tolist():
            pos = int(np.searchsorted(self.keys, np.uint32(tri)))
            if pos >= self.keys.size or int(self.keys[pos]) != tri:
                return np.empty(0, dtype=np.uint32)
            s0 = int(self.posting_offsets[pos])
            s1 = int(self.posting_offsets[pos + 1])
            if unpack_bit_flag(self._is_bitset_bits, pos):
                dense_entries.append((s0, s1))
            else:
                sparse_entries.append((s1 - s0, s0, s1))

        blob = self._postings_blob
        if sparse_entries:
            sparse_entries.sort(key=lambda item: item[0])
            cand = _decode_vbyte_delta_slice(blob, sparse_entries[0][1], sparse_entries[0][2])
            for _, s0, s1 in sparse_entries[1:]:
                if cand.size == 0:
                    return cand
                nxt = _decode_vbyte_delta_slice(blob, s0, s1)
                cand = np.intersect1d(cand, nxt, assume_unique=True).astype(np.uint32, copy=False)
            for s0, s1 in dense_entries:
                if cand.size == 0:
                    return cand
                bs = np.frombuffer(blob, dtype=np.uint8, count=s1 - s0, offset=s0)
                mask = ((bs[cand >> np.uint32(3)] >> (cand & np.uint32(7))) & np.uint8(1)) != 0
                cand = cand[mask]
            return cand

        # All query trigrams are dense bitsets: bitwise-AND then unpack set frame bits.
        s0, s1 = dense_entries[0]
        acc = np.frombuffer(blob, dtype=np.uint8, count=s1 - s0, offset=s0).copy()
        for d0, d1 in dense_entries[1:]:
            acc &= np.frombuffer(blob, dtype=np.uint8, count=d1 - d0, offset=d0)
            if not bool(acc.any()):
                return np.empty(0, dtype=np.uint32)
        bits = np.unpackbits(acc, bitorder="little")[: self.num_frames]
        return np.flatnonzero(bits).astype(np.uint32, copy=False)

    def search_store(
        self,
        store: SeekableTextStore,
        needle: str | bytes,
        *,
        max_hits: int | None = None,
    ) -> list[int]:
        """Exact zero-FN literal substring search over `store`, inflating only candidate frames."""
        if store.closed:
            raise ValueError("I/O operation on closed SeekableTextStore")
        if (
            store.num_docs != self.num_docs
            or store.num_frames != self.num_frames
            or store.docs_per_frame != self.docs_per_frame
            or _perm_crc32(store.doc_id_perm) != self.perm_crc32
        ):
            raise ValueError("FrameTrigramFilter does not match SeekableTextStore layout/permutation")
        if max_hits is not None and int(max_hits) <= 0:
            return []

        is_str = isinstance(needle, str)
        needle_b = needle.encode("utf-8") if is_str else bytes(needle)
        if len(needle_b) == 0:
            all_ids = list(range(store.num_docs))
            return all_ids if max_hits is None else all_ids[: int(max_hits)]

        cand = self.candidate_frames(needle_b)
        if cand is None:
            frame_list = range(store.num_frames)
        else:
            if cand.size == 0:
                return []
            frame_list = cand.tolist()

        dpf = store.docs_per_frame
        num_docs = store.num_docs
        perm = store.doc_id_perm
        req_ext_ids: list[int] = []
        for fi in frame_list:
            start_iid = int(fi) * dpf
            end_iid = min(num_docs, start_iid + dpf)
            if perm is None:
                req_ext_ids.extend(range(start_iid, end_iid))
            else:
                req_ext_ids.extend(int(perm[iid]) for iid in range(start_iid, end_iid))

        if not req_ext_ids:
            return []

        hydrated = store.get_docs(req_ext_ids)
        if is_str:
            assert isinstance(needle, str)
            hits = [did for did, txt in zip(req_ext_ids, hydrated) if needle in txt]
        else:
            hits = [did for did, txt in zip(req_ext_ids, hydrated) if needle_b in txt.encode("utf-8")]
        hits.sort()
        return hits if max_hits is None else hits[: int(max_hits)]

    def save(self, out_path: str | Path) -> Path:
        """Persist this `FSTG0001` trigram filter sidecar using the sectioned container contract."""
        use_u32_offs = len(self._postings_blob) <= 0xFFFFFFFF
        off_sec = (
            self.posting_offsets.astype("<u4", copy=False)
            if use_u32_offs
            else self.posting_offsets.astype("<u8", copy=False)
        )
        header: dict[str, Any] = {
            "schemaVersion": FSTG_V1_SCHEMA_VERSION,
            "numDocs": self.num_docs,
            "numFrames": self.num_frames,
            "docsPerFrame": self.docs_per_frame,
            "numKeys": self.num_keys,
            "permCrc32": self.perm_crc32,
            "offsetWidth": 4 if use_u32_offs else 8,
        }
        sections: dict[str, bytes | np.ndarray] = {
            "keys_u32": self.keys.astype("<u4", copy=False),
            "posting_offsets": off_sec,
            "is_bitset_bits": self._is_bitset_bits,
            "postings": self._postings_blob,
        }
        return write_sectioned_container(out_path, FSTG_V1_MAGIC, header, sections)

    @classmethod
    def open(cls, path: str | Path) -> FrameTrigramFilter:
        """Load a saved `FSTG0001` trigram filter sidecar with strict header and section validation."""
        in_path = Path(path)
        _, header, _ = read_sectioned_container_header(in_path, expected_magic=FSTG_V1_MAGIC)
        if header.get("schemaVersion") != FSTG_V1_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FSTG0001 schemaVersion={header.get('schemaVersion')!r} in {in_path}"
            )
        num_docs = require_header_nonneg_int(header, "numDocs")
        num_frames = require_header_nonneg_int(header, "numFrames")
        dpf = require_header_nonneg_int(header, "docsPerFrame")
        if dpf <= 0:
            raise ValueError(f"FSTG0001 docsPerFrame must be > 0, got {dpf} in {in_path}")
        expected_frames = (num_docs + dpf - 1) // dpf if num_docs > 0 else 0
        if num_frames != expected_frames:
            raise ValueError(
                f"FSTG0001 numFrames={num_frames} != expected {expected_frames} in {in_path}"
            )
        num_keys = require_header_nonneg_int(header, "numKeys")
        perm_crc = require_header_nonneg_int(header, "permCrc32")
        off_width = require_header_nonneg_int(header, "offsetWidth")
        if off_width not in (4, 8):
            raise ValueError(f"Invalid FSTG0001 offsetWidth={off_width} in {in_path}")

        secs = header["sections"]
        for req in ("keys_u32", "posting_offsets", "is_bitset_bits", "postings"):
            if req not in secs:
                raise ValueError(f"Missing required FSTG0001 section {req!r} in {in_path}")

        fp, file_size = open_regular_file_nofollow(in_path)
        with fp:
            for sname, meta in secs.items():
                if int(meta["offset"]) + int(meta["nbytes"]) > file_size:
                    raise ValueError(f"Section {sname!r} exceeds file size in {in_path}")
            raw = fp.read()

        def _sec(name: str) -> bytes:
            m = secs[name]
            off, nb = int(m["offset"]), int(m["nbytes"])
            return raw[off : off + nb]

        keys_b = _sec("keys_u32")
        if len(keys_b) != num_keys * 4:
            raise ValueError(f"FSTG0001 keys_u32 size mismatch in {in_path}")
        keys = np.frombuffer(keys_b, dtype="<u4").astype(np.uint32, copy=True)

        offs_b = _sec("posting_offsets")
        if len(offs_b) != (num_keys + 1) * off_width:
            raise ValueError(f"FSTG0001 posting_offsets size mismatch in {in_path}")
        offs_dt = "<u4" if off_width == 4 else "<u8"
        posting_offsets = np.frombuffer(offs_b, dtype=offs_dt).astype(np.uint64, copy=True)

        is_bitset_bits = _sec("is_bitset_bits")
        if len(is_bitset_bits) < (num_keys + 7) // 8:
            raise ValueError(f"Truncated FSTG0001 is_bitset_bits in {in_path}")
        postings_blob = _sec("postings")

        if (
            int(posting_offsets[0]) != 0
            or int(posting_offsets[-1]) > len(postings_blob)
            or (num_keys > 0 and bool(np.any(posting_offsets[1:] < posting_offsets[:-1])))
        ):
            raise ValueError(f"Corrupt FSTG0001 posting offsets in {in_path}")
        if num_keys > 1 and bool(np.any(keys[1:] <= keys[:-1])):
            raise ValueError(f"Corrupt FSTG0001 unsorted or duplicate keys in {in_path}")
        if num_keys > 0:
            expected_bs = (num_frames + 7) // 8
            flags = np.unpackbits(
                np.frombuffer(is_bitset_bits, dtype=np.uint8), bitorder="little"
            )[:num_keys]
            lens = posting_offsets[1:] - posting_offsets[:-1]
            if bool(np.any((flags == 1) & (lens != expected_bs))):
                raise ValueError(f"Corrupt FSTG0001 dense bitset length in {in_path}")

        return cls(
            num_docs=num_docs,
            num_frames=num_frames,
            docs_per_frame=dpf,
            perm_crc32=perm_crc,
            keys=keys,
            posting_offsets=posting_offsets,
            is_bitset_bits=is_bitset_bits,
            postings_blob=postings_blob,
        )


__all__ = [
    "DEFAULT_CHUNK_FRAMES",
    "DEFAULT_DOCS_PER_FRAME",
    "DEFAULT_ZDICT_BYTES",
    "DEFAULT_ZDICT_DOCS_PER_FRAME",
    "FRAME_CRC32_SECTION_NAME",
    "FSTG_V1_MAGIC",
    "FSTG_V1_SCHEMA_VERSION",
    "FSTX_V1_MAGIC",
    "FSTX_V1_SCHEMA_VERSION",
    "FSTX_V2_SCHEMA_VERSION",
    "MAX_ZDICT_BYTES",
    "ZDICT_SECTION_NAME",
    "FrameTrigramFilter",
    "SeekableTextBuildStats",
    "SeekableTextStore",
    "compress_frame_bytes",
    "decode_text_frame_payload",
    "decompress_frame_bytes",
    "encode_text_frame_payload",
    "get_fstx_libz_batch_lib",
    "open_seekable_text_store",
    "pack_seekable_text_split",
    "pack_seekable_text_store",
    "rfc1951_stored_block_prefix",
    "train_deflate_zdict",
    "train_deflate_zdict_python",
    "train_deflate_zdict_zstd_cli",
]
