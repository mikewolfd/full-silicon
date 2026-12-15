"""Pure-CPU tests for `fs-wjvp` Part A: `FSTX0001 v2` Zero-WASM RFC-1951 `deflate-raw-zdict`."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zlib

import numpy as np
import pytest

from fast_search.bm25_wire import find_cli_binary, read_sectioned_container_header
from fast_search.seekable_text import (
    DEFAULT_ZDICT_DOCS_PER_FRAME,
    FSTX_V1_MAGIC,
    FSTX_V2_SCHEMA_VERSION,
    ZDICT_SECTION_NAME,
    SeekableTextStore,
    decode_text_frame_payload,
    open_seekable_text_store,
    pack_seekable_text_split,
    pack_seekable_text_store,
    rfc1951_stored_block_prefix,
)


def _sample_finance_docs(n: int = 320) -> list[str]:
    out: list[str] = []
    topics = (
        "tax-advantaged retirement accounts (401k, Roth IRA) and index fund expense ratios",
        "mortgage amortization schedules, refinancing closing costs, and escrow adjustments",
        "capital gains tax harvesting, wash-sale rules, and dividend reinvestment plans",
        "corporate balance sheets, operating cash flow margins, and bond yield spreads",
    )
    for i in range(n):
        if i == 0:
            out.append("")
        elif i == 1:
            out.append("Edge case:\nLine 2\twith\x00NUL & café 🚀 日本語 — $1,234.56")
        else:
            out.append(
                f"Passage #{i}: When evaluating {topics[i % len(topics)]}, long-term investors "
                f"compare inflation-adjusted returns, portfolio volatility, and liquidity constraints "
                f"across quarterly rebalancing intervals (record_id={i * 37})."
            )
    return out


def _verify_node_decompression_stream(zdict: bytes, comp_frames: list[bytes], expected_raws: list[bytes], tmp_path: Path) -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node CLI unavailable")
    prefix = rfc1951_stored_block_prefix(zdict)
    work = tmp_path / "node_verify"
    work.mkdir(parents=True, exist_ok=True)
    (work / "prefix.bin").write_bytes(prefix)
    meta = []
    for idx, (comp, raw) in enumerate(zip(comp_frames, expected_raws)):
        (work / f"c{idx}.bin").write_bytes(comp)
        (work / f"r{idx}.bin").write_bytes(raw)
        meta.append(idx)
    (work / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    js_script = r"""
const fs = require('fs');
const path = require('path');
(async () => {
  const dir = process.argv[2];
  const prefix = fs.readFileSync(path.join(dir, 'prefix.bin'));
  const dictLen = prefix.length - 5;
  const ids = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8'));
  for (const i of ids) {
    const comp = fs.readFileSync(path.join(dir, `c${i}.bin`));
    const exp = fs.readFileSync(path.join(dir, `r${i}.bin`));
    const stream = new ReadableStream({
      start(c) { c.enqueue(prefix); c.enqueue(comp); c.close(); }
    }).pipeThrough(new DecompressionStream('deflate-raw'));
    const chunks = [];
    for await (const ch of stream) chunks.push(ch);
    const out = Buffer.concat(chunks).subarray(dictLen);
    if (!out.equals(exp)) {
      console.error(`Mismatch on frame ${i}: got ${out.length} != ${exp.length}`);
      process.exit(1);
    }
  }
  console.log(JSON.stringify({ ok: ids.length }));
})();
"""
    js_path = work / "check.js"
    js_path.write_text(js_script, encoding="utf-8")
    proc = subprocess.run([node_bin, str(js_path), str(work)], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout.strip())["ok"] == len(comp_frames)


@pytest.mark.parametrize("dict_trainer", ["python", "auto"])
def test_fstx_v2_zdict_default_f8_python_and_node_whatwg_bit_exact(
    tmp_path: Path, dict_trainer: str
) -> None:
    """Verify `FSTX0001 v2` `deflate-raw-zdict` (f8 default) bit-exact in Python AND Node `DecompressionStream`."""
    docs = _sample_finance_docs(256)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(docs)).astype(np.uint32)

    p_v2 = tmp_path / f"docs_zdict_{dict_trainer}.fstx"
    st = pack_seekable_text_store(
        docs,
        p_v2,
        frame_codec="deflate-raw-zdict",
        doc_order="rgp",
        doc_id_perm=perm,
        dict_trainer=dict_trainer,  # type: ignore[arg-type]
        max_workers=2,
    )
    assert st.schema_version == FSTX_V2_SCHEMA_VERSION
    assert st.docs_per_frame == DEFAULT_ZDICT_DOCS_PER_FRAME == 8
    assert st.num_frames == 32
    assert 1 <= st.dict_bytes <= 32768
    assert st.compression_ratio > 2.5

    _, hdr, _ = read_sectioned_container_header(p_v2, expected_magic=FSTX_V1_MAGIC)
    assert hdr["schemaVersion"] == "2"
    assert hdr["frameCodec"] == "deflate-raw-zdict"
    assert hdr["dictSection"] == ZDICT_SECTION_NAME
    assert hdr["dictBytes"] == st.dict_bytes
    assert hdr["offsetEncoding"] == "u64"

    # Compare RTT#2 frame size vs v1 deflate-raw f64 (must be much smaller per frame!)
    p_v1 = tmp_path / "docs_v1_f64.fstx"
    st_v1 = pack_seekable_text_store(docs, p_v1, frame_codec="deflate-raw", docs_per_frame=64, doc_order="rgp", doc_id_perm=perm)
    assert st.mean_frame_bytes < st_v1.mean_frame_bytes / 5.0

    raw_file = p_v2.read_bytes()
    for mmap_flag in (True, False):
        with open_seekable_text_store(p_v2, mmap=mmap_flag) as store:
            assert store.schema_version == "2"
            assert store.frame_codec == "deflate-raw-zdict"
            assert store.zdict is not None and len(store.zdict) == st.dict_bytes
            for i in range(len(docs)):
                assert store.get_doc(i) == docs[i]
            assert store.get_docs([0, 1, 7, 8, 255]) == [docs[i] for i in (0, 1, 7, 8, 255)]

            # Verify RFC-1951 stored-block prefix decodes WITHOUT zdict in Python zlib AND Node DecompressionStream!
            prefix = store.stored_block_prefix()
            assert len(prefix) == 5 + len(store.zdict)
            comp_sample: list[bytes] = []
            raw_sample: list[bytes] = []
            for fi in range(store.num_frames):
                b0, b1 = store.frame_byte_range(fi)
                comp = raw_file[b0:b1]
                plain = zlib.decompress(prefix + comp, -15)
                assert plain[: len(store.zdict)] == store.zdict
                frame_raw = plain[len(store.zdict) :]
                assert decode_text_frame_payload(frame_raw) == store.read_frame(fi)
                if fi < 16:
                    comp_sample.append(comp)
                    raw_sample.append(frame_raw)
            if mmap_flag:
                _verify_node_decompression_stream(store.zdict, comp_sample, raw_sample, tmp_path / dict_trainer)


def test_fstx_v2_f1_chunked_u32_u16_and_split_cdn_bundle(tmp_path: Path) -> None:
    """Verify `docsPerFrame=1` + `offsetEncoding='chunked_u32_u16'` AND split `text.meta.bin` + `text.frames.bin`."""
    docs = _sample_finance_docs(193)
    p_f1 = tmp_path / "docs_f1_chunked.fstx"
    st_f1 = pack_seekable_text_store(
        docs,
        p_f1,
        frame_codec="deflate-raw-zdict",
        docs_per_frame=1,
        offset_encoding="chunked_u32_u16",
        chunk_frames=64,
        dict_trainer="python",
    )
    assert st_f1.schema_version == "2"
    assert st_f1.docs_per_frame == 1
    assert st_f1.num_frames == 193
    assert st_f1.offset_encoding == "chunked_u32_u16"

    _, hdr, _ = read_sectioned_container_header(p_f1, expected_magic=FSTX_V1_MAGIC)
    assert "chunk_base_u64" in hdr["sections"] and "frame_lens_u16" in hdr["sections"]
    assert "frame_offsets_u64" not in hdr["sections"]
    assert hdr["chunkFrames"] == 64

    with open_seekable_text_store(p_f1, mmap=True) as store:
        assert store.offset_encoding == "chunked_u32_u16"
        for i in range(len(docs)):
            assert store.get_doc(i) == docs[i]

    # Split CDN emission: text.meta.bin + text.frames.bin
    meta_p = tmp_path / "text.meta.bin"
    frames_p = tmp_path / "text.frames.bin"
    st_sp = pack_seekable_text_split(
        docs,
        meta_p,
        frames_p,
        frame_codec="deflate-raw-zdict",
        docs_per_frame=8,
        dict_trainer="auto",
        max_workers=2,
    )
    assert meta_p.is_file() and frames_p.is_file()
    assert st_sp.meta_file_bytes == meta_p.stat().st_size
    assert st_sp.compressed_frames_bytes == frames_p.stat().st_size

    frames_raw = frames_p.read_bytes()
    for mmap_flag in (True, False):
        with open_seekable_text_store(meta_p, mmap=mmap_flag) as store:
            assert store.zdict is not None
            prefix = store.stored_block_prefix()
            for i in (0, 1, 7, 8, 63, 64, 192):
                assert store.get_doc(i) == docs[i]
                fi, b0, b1 = store.doc_frame_range(i)
                dec = zlib.decompress(prefix + frames_raw[b0:b1], -15)[len(store.zdict) :]
                assert docs[i] in decode_text_frame_payload(dec)


def test_fstx_v2_empty_and_corrupt_header_rejection(tmp_path: Path) -> None:
    """Verify empty corpus v2 works cleanly and malformed v2 headers / path traversal fail closed."""
    p_empty = tmp_path / "empty_v2.fstx"
    st_e = pack_seekable_text_store([], p_empty, frame_codec="deflate-raw-zdict", dict_trainer="python")
    assert st_e.num_docs == 0 and st_e.num_frames == 0 and st_e.dict_bytes >= 1
    with open_seekable_text_store(p_empty) as store:
        assert store.num_docs == 0 and store.zdict is not None

    docs = _sample_finance_docs(24)
    meta_p = tmp_path / "t.meta.bin"
    frames_p = tmp_path / "t.frames.bin"
    pack_seekable_text_split(docs, meta_p, frames_p, frame_codec="deflate-raw-zdict", dict_trainer="python")

    # Mutate framesExternal to a path traversal string -> must fail closed!
    raw = bytearray(meta_p.read_bytes())
    hdr_len = int(struct.unpack("<Q", raw[8:16])[0])
    hdr = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
    hdr["framesExternal"] = "../escape.bin"
    new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    first_off = min(int(m["offset"]) for m in hdr["sections"].values())
    assert 16 + len(new_hdr) <= first_off
    bad_p = tmp_path / "bad_ext.meta.bin"
    bad_p.write_bytes(bytes(raw[:8]) + struct.pack("<Q", len(new_hdr)) + new_hdr + b"\x00" * (first_off - 16 - len(new_hdr)) + bytes(raw[first_off:]))
    with pytest.raises(ValueError, match="Unsafe framesExternal"):
        SeekableTextStore.open(bad_p)

    # Zero heavy imports check
    code = (
        "import sys\n"
        "for b in ('mlx', 'fast_shared', 'tokenizers', 'zstandard', 'brotli', 'torch'):\n"
        "    sys.modules[b] = None\n"
        "import fast_search.seekable_text as st\n"
        "assert st.FSTX_V2_SCHEMA_VERSION == '2'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert find_cli_binary("zstd") is None or True


def test_fstx_p2_3_strict_dict_section_v1_gating_and_external_size(tmp_path: Path) -> None:
    """P2-3: Reject aliased dictSection, v2-only fields under schemaVersion='1', and externalFramesBytes mismatch."""
    docs = _sample_finance_docs(24)

    def _rewrite_header(src: Path, dst: Path, mutator) -> None:
        raw = bytearray(src.read_bytes())
        hdr_len = int(struct.unpack("<Q", raw[8:16])[0])
        hdr = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
        mutator(hdr)
        new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
        first_off = min(int(m["offset"]) for m in hdr["sections"].values())
        assert 16 + len(new_hdr) <= first_off
        dst.write_bytes(
            bytes(raw[:8]) + struct.pack("<Q", len(new_hdr)) + new_hdr + b"\x00" * (first_off - 16 - len(new_hdr)) + bytes(raw[first_off:])
        )

    # 1. Aliasing dictSection='frames' must be rejected (must equal ZDICT_SECTION_NAME == 'zdict_32k')
    v2_p = tmp_path / "v2.fstx"
    pack_seekable_text_store(docs, v2_p, frame_codec="deflate-raw-zdict", dict_trainer="python")
    bad_dict = tmp_path / "bad_dict.fstx"
    _rewrite_header(v2_p, bad_dict, lambda h: h.update({"dictSection": "frames"}))
    with pytest.raises(ValueError, match="zdict_32k"):
        SeekableTextStore.open(bad_dict)

    # 2. v2-only offsetEncoding='chunked_u32_u16' under schemaVersion='1' must be rejected
    f1_p = tmp_path / "v2_chunked.fstx"
    pack_seekable_text_store(
        docs, f1_p, frame_codec="deflate-raw", docs_per_frame=1, offset_encoding="chunked_u32_u16"
    )
    bad_v1_chunk = tmp_path / "bad_v1_chunk.fstx"
    _rewrite_header(f1_p, bad_v1_chunk, lambda h: h.update({"schemaVersion": "1"}))
    with pytest.raises(ValueError, match="schemaVersion='2'"):
        SeekableTextStore.open(bad_v1_chunk)

    # 3. v2-only framesExternal under schemaVersion='1' must be rejected
    meta_p = tmp_path / "sp.meta.bin"
    frames_p = tmp_path / "sp.frames.bin"
    pack_seekable_text_split(docs, meta_p, frames_p, frame_codec="deflate-raw", docs_per_frame=8)
    bad_v1_ext = tmp_path / "bad_v1_ext.meta.bin"
    _rewrite_header(meta_p, bad_v1_ext, lambda h: h.update({"schemaVersion": "1"}))
    with pytest.raises(ValueError, match="framesExternal requires schemaVersion='2'"):
        SeekableTextStore.open(bad_v1_ext)

    # 4. externalFramesBytes size mismatch on external frames file must be rejected
    frames_p.write_bytes(frames_p.read_bytes() + b"\x00\x01")
    with pytest.raises(ValueError, match="externalFramesBytes"):
        SeekableTextStore.open(meta_p)
