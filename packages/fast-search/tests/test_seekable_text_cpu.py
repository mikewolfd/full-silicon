"""Pure-CPU tests for `fast_search.seekable_text` (`FSTX0001` 64-doc deflate-raw & zstd-19 store)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import numpy as np
import pytest

from fast_search.bm25_wire import find_cli_binary, read_sectioned_container_header
from fast_search.seekable_text import (
    FSTX_V1_MAGIC,
    SeekableTextStore,
    decode_text_frame_payload,
    encode_text_frame_payload,
    open_seekable_text_store,
    pack_seekable_text_store,
)


def _sample_docs(n: int = 200) -> list[str]:
    out = []
    for i in range(n):
        if i == 0:
            out.append("")  # empty string edge case
        elif i == 1:
            out.append("Line1\nLine2\twith\x00nul & café 🚀 日本語")
        else:
            topic = ("finance", "mortgage", "retirement", "investing")[i % 4]
            out.append(
                f"Document #{i} on {topic}: index funds, compound interest, tax-advantaged accounts, "
                f"and diversified asset allocation over long horizons ({i * 17})."
            )
    return out


def test_frame_payload_encoding_handles_empty_unicode_and_nul() -> None:
    docs = ["", "hello\nworld", "café 🚀\x00end", "plain"]
    raw = encode_text_frame_payload(docs)
    assert decode_text_frame_payload(raw, expected_count=len(docs)) == docs


def test_fstx0001_deflate_raw_roundtrip_range_and_rgp_perm(tmp_path: Path) -> None:
    docs = _sample_docs(200)
    rng = np.random.default_rng(77)
    perm = rng.permutation(len(docs)).astype(np.uint32)

    p = tmp_path / "docs_rgp_deflate.fstx"
    st = pack_seekable_text_store(
        docs,
        p,
        frame_codec="deflate-raw",
        docs_per_frame=64,
        doc_order="rgp",
        doc_id_perm=perm,
    )
    assert p.read_bytes()[:8] == FSTX_V1_MAGIC
    assert st.num_docs == 200 and st.num_frames == 4 and st.docs_per_frame == 64
    assert st.compression_ratio > 1.5

    raw_file = p.read_bytes()
    for mmap_flag in (True, False):
        with open_seekable_text_store(p, mmap=mmap_flag) as store:
            assert store.frame_codec == "deflate-raw"
            assert store.doc_order == "rgp"
            # Verify EVERY document round-trips losslessly by external docID
            for i in range(len(docs)):
                assert store.get_doc(i) == docs[i]
            assert store.get_docs([199, 0, 1, 64, 127]) == [docs[i] for i in (199, 0, 1, 64, 127)]

            # Verify HTTP 206 Range direct slice decodes with raw stdlib zlib(-15)
            # (exact browser DecompressionStream("deflate-raw") contract!)
            fi, b0, b1 = store.doc_frame_range(1)
            raw_frame = zlib.decompress(raw_file[b0:b1], -15)
            frame_docs = decode_text_frame_payload(raw_frame)
            assert docs[1] in frame_docs
            assert store.read_frame(fi) == frame_docs


def test_fstx0001_empty_corpus_and_invalid_perm(tmp_path: Path) -> None:
    p_empty = tmp_path / "empty.fstx"
    st = pack_seekable_text_store([], p_empty, frame_codec="deflate-raw")
    assert st.num_docs == 0 and st.num_frames == 0
    with open_seekable_text_store(p_empty) as store:
        assert store.num_docs == 0 and store.num_frames == 0
        with pytest.raises(IndexError):
            store.get_doc(0)

    # Duplicate docID in permutation must be rejected
    with pytest.raises(ValueError, match="bijection"):
        pack_seekable_text_store(
            ["a", "b", "c"],
            tmp_path / "bad.fstx",
            doc_order="rgp",
            doc_id_perm=np.array([0, 0, 1], dtype=np.uint32),
        )


def test_fstx0001_zstd19_roundtrip_and_deflate_ratio(tmp_path: Path) -> None:
    if find_cli_binary("zstd") is None:
        pytest.skip("zstd CLI unavailable in environment")
    docs = _sample_docs(256)
    p_z = tmp_path / "docs_z19.fstx"
    p_d = tmp_path / "docs_deflate.fstx"
    st_z = pack_seekable_text_store(docs, p_z, frame_codec="zstd-19", docs_per_frame=64, max_workers=2)
    st_d = pack_seekable_text_store(docs, p_d, frame_codec="deflate-raw", docs_per_frame=64, max_workers=2)
    with open_seekable_text_store(p_z) as store:
        assert store.get_docs([0, 1, 63, 64, 255]) == [docs[i] for i in (0, 1, 63, 64, 255)]
    ratio = st_d.compressed_frames_bytes / float(st_z.compressed_frames_bytes)
    assert ratio <= 1.30


def _mut_fstx_header(src: Path, dst: Path, fn) -> Path:
    raw = bytearray(src.read_bytes())
    hdr_len = int(struct.unpack("<Q", raw[8:16])[0])
    hdr = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
    fn(hdr)
    first_off = min((int(m["offset"]) for m in hdr.get("sections", {}).values()), default=64)
    new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if 16 + len(new_hdr) <= first_off:
        out = bytes(raw[:8]) + struct.pack("<Q", len(new_hdr)) + new_hdr
        out += b"\x00" * (first_off - len(out)) + bytes(raw[first_off:])
    else:
        new_first = (16 + len(new_hdr) + 63) & ~63
        delta = new_first - first_off
        for m in hdr.get("sections", {}).values():
            if isinstance(m, dict) and isinstance(m.get("offset"), int) and not isinstance(m.get("offset"), bool):
                m["offset"] = int(m["offset"]) + delta
        new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
        new_first = (16 + len(new_hdr) + 63) & ~63
        out = bytes(raw[:8]) + struct.pack("<Q", len(new_hdr)) + new_hdr
        out += b"\x00" * (new_first - len(out)) + bytes(raw[first_off:])
    dst.write_bytes(out)
    return dst


def test_fstx0001_container_safety_symlinks_corrupt_custom_order_and_no_fd_leak(tmp_path: Path) -> None:
    docs = _sample_docs(16)
    perm = np.arange(16, dtype=np.uint32)[::-1]
    p = tmp_path / "custom.fstx"
    st = pack_seekable_text_store(
        docs, p, frame_codec="deflate-raw", docs_per_frame=8, doc_order="identity", doc_id_perm=perm
    )
    # P2-2: explicit non-identity perm with doc_order='identity' -> 'custom', chmod 0o644
    assert st.doc_order == "custom"
    assert (p.stat().st_mode & 0o777) == 0o644
    with open_seekable_text_store(p) as store:
        assert store.doc_order == "custom"
        assert store.get_docs(list(range(16))) == docs

    # P1-1: reject symlink & directory
    sym = tmp_path / "sym.fstx"
    sym.symlink_to(p)
    with pytest.raises(ValueError, match="symlink"):
        SeekableTextStore.open(sym)
    with pytest.raises(ValueError, match="non-regular"):
        SeekableTextStore.open(tmp_path)

    # P1-1: corrupt headers / missing sections / bad docsPerFrame / bad numFrames / non-bijection perm
    bad_cases = [
        _mut_fstx_header(p, tmp_path / "v.fstx", lambda h: h.__setitem__("schemaVersion", "9")),
        _mut_fstx_header(p, tmp_path / "c.fstx", lambda h: h.__setitem__("frameCodec", "lz4")),
        _mut_fstx_header(p, tmp_path / "dpf.fstx", lambda h: h.__setitem__("docsPerFrame", 0)),
        _mut_fstx_header(p, tmp_path / "nf.fstx", lambda h: h.__setitem__("numFrames", 99)),
        _mut_fstx_header(p, tmp_path / "miss.fstx", lambda h: h["sections"].pop("frames")),
        _mut_fstx_header(p, tmp_path / "bool.fstx", lambda h: h.__setitem__("numDocs", True)),
    ]
    for bp in bad_cases:
        with pytest.raises(ValueError):
            SeekableTextStore.open(bp, mmap=True)

    # Corrupt doc_id_perm inside file + verify zero fd leak on repeated mmap open failures
    _, hdr, _ = read_sectioned_container_header(p, expected_magic=FSTX_V1_MAGIC)
    pm = hdr["sections"]["doc_id_perm_u32"]
    corrupt_bytes = bytearray(p.read_bytes())
    corrupt_bytes[pm["offset"] : pm["offset"] + pm["nbytes"]] = np.zeros(16, dtype="<u4").tobytes()
    p_corrupt = tmp_path / "corrupt_perm.fstx"
    p_corrupt.write_bytes(bytes(corrupt_bytes))

    fd_dir = Path("/dev/fd")
    before_fds = len(list(fd_dir.iterdir())) if fd_dir.exists() else 0
    for _ in range(16):
        with pytest.raises(ValueError, match="bijection"):
            SeekableTextStore.open(p_corrupt, mmap=True)
    if fd_dir.exists():
        assert len(list(fd_dir.iterdir())) <= before_fds + 1


def test_seekable_text_zero_heavy_imports() -> None:
    code = (
        "import sys\n"
        "for b in ('mlx', 'fast_shared', 'tokenizers', 'zstandard', 'brotli', 'torch'):\n"
        "    sys.modules[b] = None\n"
        "import fast_search.seekable_text as st\n"
        "assert st.FSTX_V1_MAGIC == b'FSTX0001'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
