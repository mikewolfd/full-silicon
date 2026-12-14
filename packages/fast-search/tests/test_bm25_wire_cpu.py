"""Pure-CPU tests for `fast_search.bm25_wire` (`FSBM0002`, RGP, VByte, OptPFD, EF128, Gap-Byte-Transposed)."""

from __future__ import annotations

from pathlib import Path
import json
import struct
import subprocess
import sys

import numpy as np
import pytest

from fast_search.bm25_wire import (
    FSBM_V2_MAGIC,
    FSBM2Index,
    bp_reorder_docs,
    decode_ef128_block,
    decode_gap_byte_transposed,
    decode_optpfd_block,
    decode_tiered_doc_list,
    decode_tiered_tf_block,
    decode_vbyte,
    docs_to_gaps,
    encode_ef128_block,
    encode_gap_byte_transposed,
    encode_optpfd_block,
    encode_tiered_doc_list,
    encode_tiered_tf_list,
    encode_vbyte,
    gaps_to_docs,
    open_bm25_wire,
    pack_bit_flags,
    pack_bm25_from_index,
    pack_bm25_wire,
    pack_bm25_wire_from_csr,
    read_sectioned_container_header,
    rgp_reorder_docs,
    unpack_bit_flag,
)
from fast_search.hybrid import BM25Index


def test_integer_codec_primitives_roundtrip_and_edge_cases() -> None:
    # VByte
    vals = np.array([0, 1, 127, 128, 16383, 16384, (1 << 21) - 1, 1 << 21, 0xFFFFFFFF], dtype=np.uint32)
    vb = encode_vbyte(vals)
    dec, end = decode_vbyte(vb, len(vals))
    assert end == len(vb)
    np.testing.assert_array_equal(dec, vals)

    # OptPFD: all zeros, uniform small, jump outliers (Lean 4.36 dominance case), partial block, raw-32 escape
    cases = [
        np.zeros(128, dtype=np.uint32),
        np.full(128, 7, dtype=np.uint32),
        np.array([3] * 126 + [120000, 950000], dtype=np.uint32),
        np.array([0, 1, 2, 15, 3, 50000] + [1] * 20, dtype=np.uint32),  # partial 26
        np.full(32, 0xFFFFFFFF, dtype=np.uint32),  # raw-32 escape
        np.array([0, 0x80000001] + [5] * 62, dtype=np.uint32),  # 32-bit exception
    ]
    for arr in cases:
        enc = encode_optpfd_block(arr)
        got, pos = decode_optpfd_block(enc, len(arr))
        assert pos == len(enc)
        np.testing.assert_array_equal(got, arr)

    # Verify OptPFD128 strictly beats BP128 on single cluster jump (Lean 4.36 Theorem 5.2b)
    jump_blk = np.full(128, 3, dtype=np.uint32)
    jump_blk[64] = 50_000  # 16-bit outlier vs 2-bit base
    enc_jump = encode_optpfd_block(jump_blk)
    bp128_bytes = 1 + (128 * 16) // 8  # 257 B
    assert len(enc_jump) < bp128_bytes

    # EF128: dense consecutive, sparse clustered, large base offset
    for base, docs in (
        (0, np.arange(128, dtype=np.uint32)),
        (100, np.arange(100, 100 + 128 * 5, 5, dtype=np.uint32)),
        (50000, np.sort(50000 + np.random.default_rng(11).choice(4000, size=128, replace=False)).astype(np.uint32)),
    ):
        ef = encode_ef128_block(docs, base)
        assert (ef[0] & 0x80) != 0
        got, pos = decode_ef128_block(ef, 128, base)
        assert pos == len(ef)
        np.testing.assert_array_equal(got, docs)

    # Gap-Byte-Transposed across 1/2/3/4 byte widths
    for mx in (100, 50_000, 2_000_000, 0x90000000):
        arr = np.array([0, 1, mx, 42], dtype=np.uint32)
        blob, gb = encode_gap_byte_transposed(arr)
        got = decode_gap_byte_transposed(blob, len(arr), gb)
        np.testing.assert_array_equal(got, arr)


def test_tiered_doc_and_tf_lists_all_three_tiers() -> None:
    rng = np.random.default_rng(123)
    for df in (1, 5, 15, 16, 40, 127, 128, 130, 150, 256, 300):
        docs = np.sort(rng.choice(50_000, size=df, replace=False)).astype(np.uint32)
        enc_d, rel_offs, max_docs, _ = encode_tiered_doc_list(docs, block_size=128)
        dec_d, end_pos = decode_tiered_doc_list(enc_d, df, offset=0, block_size=128)
        assert end_pos == len(enc_d)
        np.testing.assert_array_equal(dec_d, docs)
        assert len(rel_offs) == len(max_docs) == (df + 127) // 128
        assert max_docs[-1] == int(docs[-1])

        # TF list with a guaranteed all-ones block when df >= 256
        tfs_m1 = rng.integers(0, 4, size=df, dtype=np.uint32)
        if df >= 256:
            tfs_m1[:128] = 0
        enc_tf, _, flags = encode_tiered_tf_list(tfs_m1, block_size=128)
        packed_flags = pack_bit_flags(flags)
        if df >= 256:
            assert unpack_bit_flag(packed_flags, 0) is True
        pos = 0
        out_tf = np.empty(df, dtype=np.uint32)
        for bi, s in enumerate(range(0, df, 128)):
            m = min(128, df - s)
            blk, pos = decode_tiered_tf_block(
                enc_tf, m, unpack_bit_flag(packed_flags, bi), offset=pos
            )
            out_tf[s : s + m] = blk
        assert pos == len(enc_tf)
        np.testing.assert_array_equal(out_tf, tfs_m1 + 1)


def test_rgp_and_bp_preserve_bijection_with_empty_docs() -> None:
    # Clustered corpus + explicit 0-posting empty docs at 0, 5, 127
    docs = []
    for i in range(128):
        if i in (0, 5, 127):
            docs.append("")
        else:
            cluster = i % 4
            docs.append(f"c{cluster} shared{cluster} tok{i % 16} common")
    bm = BM25Index(docs, max_threads=1)
    perm_rgp = rgp_reorder_docs(bm._term_offsets, bm._posting_doc_ids, len(docs), max_passes=4)
    perm_bp = bp_reorder_docs(bm._term_offsets, bm._posting_doc_ids, len(docs), n_iters=4)
    for perm in (perm_rgp, perm_bp):
        assert perm.shape == (128,)
        assert set(perm.tolist()) == set(range(128))


def test_fsbm0002_exact_lossless_parity_overflows_and_range_slice(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    vocab = [f"term{i}" for i in range(80)]
    docs: list[str] = []
    for i in range(320):
        if i in (0, 19, 319):
            docs.append("")  # 0-token empty doc
        elif i == 42:
            # Force tf > 256 overflow in transposed_offline tf_m1_u8!
            docs.append(" ".join(["term0"] * 310 + ["term1"] * 4))
        else:
            n = int(rng.integers(6, 55))
            docs.append(" ".join(vocab[j] for j in rng.integers(0, len(vocab), size=n)))

    ref = BM25Index(docs, k1=1.2, b=0.75, max_threads=2)
    queries = [
        "term0 term1",
        "term2 term15 term79",
        "term0 term0 term3",
        "oov_only_query",
        "",
        "term4 term5 term6 term7",
    ]

    p_off = tmp_path / "bm25_offline.fsbm"
    p_rng = tmp_path / "bm25_range.fsbm"
    p_trans = tmp_path / "bm25_transcoded.fsbm"

    st_off = pack_bm25_from_index(ref, docs, p_off, wire_plane="transposed_offline", doc_order="rgp")
    st_rng = pack_bm25_from_index(ref, docs, p_rng, wire_plane="tiered_range", doc_order="rgp")
    assert st_off.num_docs == 320 and st_rng.num_docs == 320
    assert p_off.read_bytes()[:8] == FSBM_V2_MAGIC
    assert p_rng.read_bytes()[:8] == FSBM_V2_MAGIC

    for mmap_flag in (True, False):
        with open_bm25_wire(p_off, mmap=mmap_flag) as idx_off, open_bm25_wire(
            p_rng, mmap=mmap_flag
        ) as idx_rng:
            assert idx_off.header["wirePlane"] == "transposed_offline"
            assert idx_rng.header["wirePlane"] == "tiered_range"
            for q in queries:
                ref_sc = ref.score_all(q)
                off_sc = idx_off.score_all_single(q)
                rng_sc = idx_rng.score_all_single(q)
                np.testing.assert_array_equal(off_sc, ref_sc)
                np.testing.assert_array_equal(rng_sc, ref_sc)

                ri, rs = ref.search(q, k=10)
                oi, os_ = idx_off.search(q, k=10)
                gi, gs = idx_rng.search(q, k=10)
                np.testing.assert_array_equal(oi, ri)
                np.testing.assert_array_equal(gi, ri)
                np.testing.assert_allclose(os_, rs, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(gs, rs, rtol=1e-6, atol=1e-6)

            # Verify HTTP Range single-term self-containment in tiered_range
            raw_rng_file = p_rng.read_bytes()
            tid0 = idx_rng._term_to_id["term0"]
            br = idx_rng.term_byte_ranges(tid0)
            d0, d1 = br["postings_doc"]
            sliced_docs, _ = decode_tiered_doc_list(
                raw_rng_file[d0:d1], int(idx_rng.term_df[tid0]), offset=0, block_size=idx_rng.block_size
            )
            full_docs, _ = idx_rng.decode_term_postings(tid0)
            np.testing.assert_array_equal(sliced_docs, full_docs)

            if mmap_flag:
                idx_off.transcode_to_tiered_range(p_trans)

    with open_bm25_wire(p_trans) as idx_tr:
        for q in queries:
            np.testing.assert_array_equal(idx_tr.score_all_single(q), ref.score_all(q))


def test_bm25_wire_doclen_overflow_lossless(tmp_path: Path) -> None:
    # Explicit doclen > 65535 overflow sentinel test
    big_doc = "alpha " * 65540
    docs = [big_doc, "alpha beta", "beta gamma"]
    ref = BM25Index(docs, max_threads=1)
    p = tmp_path / "big_doclen.fsbm"
    pack_bm25_from_index(ref, docs, p, wire_plane="transposed_offline", doc_order="identity")
    with open_bm25_wire(p) as idx:
        assert "doclen_overflow_u32" in idx.header["sections"]
        assert int(idx.doclen_u32[0]) == 65540
        np.testing.assert_array_equal(idx.score_all_single("alpha beta"), ref.score_all("alpha beta"))


def _rewrite_container_header(src_path: Path, dst_path: Path, mutator) -> Path:
    raw = bytearray(src_path.read_bytes())
    hdr_len = int(struct.unpack("<Q", raw[8:16])[0])
    hdr = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
    mutator(hdr)
    new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    # Preserve section byte offsets when header shrinks or fits before first section offset
    first_off = min((int(m["offset"]) for m in hdr.get("sections", {}).values()), default=64)
    if 16 + len(new_hdr) <= first_off:
        out = bytes(raw[:8]) + struct.pack("<Q", len(new_hdr)) + new_hdr
        out += b"\x00" * (first_off - len(out)) + bytes(raw[first_off:])
    else:
        # Shift all section offsets forward by a 64B-aligned delta
        new_first = ((16 + len(new_hdr) + 63) & ~63)
        delta = new_first - first_off
        for m in hdr.get("sections", {}).values():
            if isinstance(m, dict) and isinstance(m.get("offset"), int) and not isinstance(m.get("offset"), bool):
                m["offset"] = int(m["offset"]) + delta
        new_hdr = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
        new_first = ((16 + len(new_hdr) + 63) & ~63)
        out = bytes(raw[:8]) + struct.pack("<Q", len(new_hdr)) + new_hdr
        out += b"\x00" * (new_first - len(out)) + bytes(raw[first_off:])
    dst_path.write_bytes(out)
    return dst_path


def test_fsbm0002_validation_block_size_perm_tfs_custom_tokenizer_and_doc_order(tmp_path: Path) -> None:
    docs = ["alpha beta", "alpha gamma", "beta gamma", "alpha"]
    ref = BM25Index(docs, max_threads=1)
    vocab = [""] * len(ref._term_to_id)
    for tok, tid in ref._term_to_id.items():
        vocab[tid] = tok
    posting_tfs = np.ones(len(ref._posting_doc_ids), dtype=np.uint32)
    doc_lens = np.array([2, 2, 2, 1], dtype=np.uint32)
    # P1-2: block_size must be even in [16, 128]
    for bad_bs in (0, 8, 15, 17, 129, 256, True):
        with pytest.raises(ValueError, match="block_size"):
            pack_bm25_wire_from_csr(
                vocab=vocab,
                term_offsets=ref._term_offsets,
                posting_doc_ids=ref._posting_doc_ids,
                posting_tfs=posting_tfs,
                doc_lengths=doc_lens,
                out_path=tmp_path / "bad_bs.fsbm",
                block_size=bad_bs,  # type: ignore[arg-type]
            )

    # P1-6: posting_tfs must be >= 1
    bad_tfs = posting_tfs.copy()
    bad_tfs[0] = 0
    with pytest.raises(ValueError, match="posting_tfs"):
        pack_bm25_wire_from_csr(
            vocab=vocab,
            term_offsets=ref._term_offsets,
            posting_doc_ids=ref._posting_doc_ids,
            posting_tfs=bad_tfs,
            doc_lengths=doc_lens,
            out_path=tmp_path / "bad_tfs.fsbm",
        )

    # P1-6: non-bijection doc_id_perm rejected
    with pytest.raises(ValueError, match="bijection"):
        pack_bm25_wire_from_csr(
            vocab=vocab,
            term_offsets=ref._term_offsets,
            posting_doc_ids=ref._posting_doc_ids,
            posting_tfs=posting_tfs,
            doc_lengths=doc_lens,
            out_path=tmp_path / "bad_perm.fsbm",
            doc_id_perm=np.array([0, 0, 1, 2], dtype=np.uint32),
        )

    # P1-6: pack_bm25_from_index fails closed on custom tokenizer
    custom_bm = BM25Index(docs, tokenizer=lambda s: s.split(), max_threads=1)
    with pytest.raises(ValueError, match="custom tokenizer"):
        pack_bm25_from_index(custom_bm, docs, tmp_path / "custom_tok.fsbm")

    # P2-2: explicit non-identity doc_id_perm with doc_order='identity' writes docOrder='custom'
    p_custom = tmp_path / "custom_perm.fsbm"
    perm = np.array([3, 1, 0, 2], dtype=np.uint32)
    st = pack_bm25_wire_from_csr(
        vocab=vocab,
        term_offsets=ref._term_offsets,
        posting_doc_ids=ref._posting_doc_ids,
        posting_tfs=posting_tfs,
        doc_lengths=doc_lens,
        out_path=p_custom,
        doc_order="identity",
        doc_id_perm=perm,
        wire_plane="tiered_range",
    )
    assert st.doc_order == "custom"
    assert (p_custom.stat().st_mode & 0o777) == 0o644
    with open_bm25_wire(p_custom) as idx:
        assert idx.header["docOrder"] == "custom"
        np.testing.assert_array_equal(idx.score_all_single("alpha beta"), ref.score_all("alpha beta"))
        # P2-2: term_byte_ranges validates tid bounds
        with pytest.raises(IndexError):
            idx.term_byte_ranges(-1)
        with pytest.raises(IndexError):
            idx.term_byte_ranges(idx.vocab_size)
        with pytest.raises(ValueError):
            idx.term_byte_ranges(True)  # type: ignore[arg-type]


def test_fsbm0002_container_safety_symlinks_overlap_corrupt_and_no_fd_leak(tmp_path: Path) -> None:
    docs = ["alpha beta gamma", "alpha delta", "beta epsilon", "gamma delta"]
    p_ok = tmp_path / "ok.fsbm"
    pack_bm25_wire(docs, p_ok, wire_plane="tiered_range", doc_order="rgp")

    # Reject symlink and directory
    sym = tmp_path / "link.fsbm"
    sym.symlink_to(p_ok)
    with pytest.raises(ValueError, match="symlink"):
        FSBM2Index.open(sym)
    with pytest.raises(ValueError, match="non-regular"):
        FSBM2Index.open(tmp_path)

    # Overlapping sections rejected in read_sectioned_container_header
    p_overlap = _rewrite_container_header(
        p_ok,
        tmp_path / "overlap.fsbm",
        lambda h: h["sections"]["doclen_u16"].update(
            {"offset": h["sections"]["term_df_u32"]["offset"], "nbytes": 8}
        ),
    )
    with pytest.raises(ValueError, match="Overlapping"):
        read_sectioned_container_header(p_overlap, expected_magic=FSBM_V2_MAGIC)

    # Bool header integer rejected
    p_bool = _rewrite_container_header(
        p_ok, tmp_path / "bool_hdr.fsbm", lambda h: h.__setitem__("numDocs", True)
    )
    with pytest.raises(ValueError, match="non-bool"):
        FSBM2Index.open(p_bool)

    # Bad schemaVersion, bad wirePlane, missing required section (ValueError not KeyError!)
    p_ver = _rewrite_container_header(
        p_ok, tmp_path / "bad_ver.fsbm", lambda h: h.__setitem__("schemaVersion", "99")
    )
    p_wp = _rewrite_container_header(
        p_ok, tmp_path / "bad_wp.fsbm", lambda h: h.__setitem__("wirePlane", "bogus")
    )
    p_miss = _rewrite_container_header(
        p_ok, tmp_path / "miss_sec.fsbm", lambda h: h["sections"].pop("postings_doc")
    )
    p_len = _rewrite_container_header(
        p_ok,
        tmp_path / "bad_len.fsbm",
        lambda h: h["sections"]["term_df_u32"].__setitem__("nbytes", 4),
    )
    for bad_p in (p_ver, p_wp, p_miss, p_len):
        with pytest.raises(ValueError):
            FSBM2Index.open(bad_p, mmap=True)

    # Corrupt doc_id_perm inside file (non-bijection) + verify ZERO fd leak on repeated mmap open failures
    _, hdr_ok, _ = read_sectioned_container_header(p_ok, expected_magic=FSBM_V2_MAGIC)
    perm_meta = hdr_ok["sections"]["doc_id_perm_u32"]
    bad_perm_bytes = bytearray(p_ok.read_bytes())
    off = int(perm_meta["offset"])
    bad_perm_bytes[off : off + int(perm_meta["nbytes"])] = np.zeros(4, dtype="<u4").tobytes()
    p_bad_perm = tmp_path / "corrupt_perm.fsbm"
    p_bad_perm.write_bytes(bytes(bad_perm_bytes))

    fd_dir = Path("/dev/fd")
    before_fds = len(list(fd_dir.iterdir())) if fd_dir.exists() else 0
    for _ in range(16):
        with pytest.raises(ValueError, match="bijection"):
            FSBM2Index.open(p_bad_perm, mmap=True)
    if fd_dir.exists():
        after_fds = len(list(fd_dir.iterdir()))
        assert after_fds <= before_fds + 1, f"FD leak detected: before={before_fds}, after={after_fds}"


def test_bm25_wire_zero_heavy_imports() -> None:
    code = (
        "import sys\n"
        "for b in ('mlx', 'fast_shared', 'tokenizers', 'zstandard', 'brotli', 'torch', 'pyarrow'):\n"
        "    sys.modules[b] = None\n"
        "import fast_search.bm25_wire as bw\n"
        "assert bw.FSBM_V2_MAGIC == b'FSBM0002'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
