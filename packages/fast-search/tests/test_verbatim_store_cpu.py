"""Pure-CPU tests for `fast_search.verbatim_store` (`fs-3n29` / `fs-b2ob`).

Verifies:
  - Strict NumPy-only isolation (zero `mlx` or `fast_shared` imports).
  - Exact UTF-8 multi-byte/char/chunk-boundary recovery and sub-span alignment.
  - Strict `_locate_chunk_spans_in_source` byte-to-char prefix & 4-tuple checks (P0-2).
  - Fail-closed rejection on stale/wrong SHA-256, tampered `FSTX0001` frames,
    same-length text substitution, corrupted manifests/vpack/bm25/weights,
    cross-document handles, non-contiguous source reconstruction, and budget overflows.
  - Compact manifest serialization, reopen, warm handle reuse, and size comparison
    vs direct offset tables (including `vectors.rerank.f16` sidecar & gated counts).
  - Deterministic pure-CPU `count_matches` (conditional word boundaries for `$500`/`C++`/`.vpack`,
    cross-chunk contiguous phrases, mid-word chunk split safety) & `section_scan`.
  - Production `TMM+CC (1.0, 0.25)` hybrid retrieval (`e8_2b` `.vpack` + BM25).
  - Empty, duplicate, all-identical, zero-norm, non-finite, uppercase SHA-256, bool-in-dict,
    and non-UTF-8 sentinels.
  - Optional zero-neural `build_structural_toc` token cap compliance (no K-means/DPCM).
  - Warm 128K full-doc scan and hybrid lookup benchmark (printed ms, non-flaky bound).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

import fast_search
from fast_search.seekable_text import pack_seekable_text_store
from fast_search.verbatim_store import (
    DEFAULT_HYBRID_THEORETICAL_MINS,
    DEFAULT_HYBRID_WEIGHTS,
    BookmarkBudgetError,
    BookmarkIntegrityError,
    BookmarkSpanError,
    ChunkSpanRecord,
    ContextBookmarkIndex,
    SourceSpanBookmark,
    build_structural_toc,
    chunk_document_exact,
    sanitize_vectors_unit_norm,
)


def test_verbatim_store_strict_numpy_only_no_mlx_or_fast_shared(tmp_path: Path) -> None:
    """Importing and exercising `fast_search.verbatim_store` must never import MLX or fast_shared."""
    bundle_dir = tmp_path / "iso_bundle"
    code = (
        "import sys\n"
        "for blocked in ('mlx', 'mlx.core', 'fast_shared', 'fast_qwen4', 'pyarrow', 'tokenizers'):\n"
        "    sys.modules[blocked] = None\n"
        "import numpy as np\n"
        "import fast_search as fs\n"
        "from fast_search import ContextBookmarkIndex, build_structural_toc\n"
        "import fast_search.verbatim_store as vs\n"
        "for forbidden in ('mlx', 'fast_shared', 'fast_qwen4'):\n"
        "    assert sys.modules.get(forbidden) is None, f'Unexpected import: {forbidden}'\n"
        "rng = np.random.default_rng(11)\n"
        "vecs = rng.standard_normal((4, 128)).astype(np.float32)\n"
        "chunks = ['[Article: Alpha] alpha payment term', '[Article: Beta] beta notice', "
        "'[Article: Gamma] gamma clause', '[Article: Delta] delta alpha clause']\n"
        f"with ContextBookmarkIndex.build(chunks, doc_id='iso', out_dir={str(bundle_dir)!r}, embeddings=vecs) as idx:\n"
        "    hits = idx.search_hybrid('alpha payment', vecs[0], top_k=2)\n"
        "    assert hits and hits[0][0].chunk_id == 0\n"
        "    sp = idx.resolve_bookmark(hits[0][0])\n"
        "    assert sp.text == chunks[0]\n"
        "    sc = idx.count_matches('alpha', whole_word=True)\n"
        "    assert sc.total_matches == 3\n"
        "    toc = build_structural_toc(chunks, doc_id='iso', max_tokens=64)\n"
        "    assert toc.token_estimate <= 64\n"
        "print('ISO_OK:' + vs.__file__)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ),
    )
    assert "ISO_OK:" in proc.stdout
    assert "fast_search/verbatim_store.py" in proc.stdout.replace("\\", "/")
    assert Path(fast_search.__file__).resolve().name == "__init__.py"


def test_exact_utf8_multibyte_byte_char_and_chunk_boundary_recovery(tmp_path: Path) -> None:
    """Multi-byte UTF-8 text (CJK, 4-byte emoji, accented Latin, curly quotes) recovers bit-for-bit."""
    doc = (
        "# Café Résumé — 第一章 🚀\n\n"
        "Paragraph one contains “quoted terms” and naïve façade plus ∑ symbols.\n\n"
        "# 第二章 — Legal Notice §4.2\n\n"
        "The Licensee shall remit €12,500 within 15 days under Tokyo (東京) jurisdiction ⚖️.\n\n"
        "Trailing final clause with exact byte boundaries: αβγδε."
    )
    doc_bytes = doc.encode("utf-8")
    expected_src_sha = hashlib.sha256(doc_bytes).hexdigest()

    chunks, records, src_sha = chunk_document_exact(doc, doc_id="utf8_doc", max_chunk_chars=75)
    assert src_sha == expected_src_sha
    assert "".join(chunks) == doc
    assert len(chunks) >= 3
    assert records[-1].byte_end == len(doc_bytes)
    assert records[-1].char_end == len(doc)
    assert records[-1].byte_end > records[-1].char_end

    bdir = tmp_path / "utf8_bundle"
    with ContextBookmarkIndex.build(doc, doc_id="utf8_doc", out_dir=bdir, max_chunk_chars=75) as idx:
        assert idx.source_sha256 == expected_src_sha
        vstat = idx.verify_all(verify_source_sha256=True)
        assert vstat["chunks_verified"] == idx.num_chunks
        assert vstat["source_sha256_verified"] is True

        recon, recon_spans = idx.reconstruct_verified_source()
        assert recon == doc
        assert len(recon_spans) == idx.num_chunks

        for rec in idx.records:
            bm = idx.make_bookmark(rec.chunk_id, include_span_digest=True)
            vspan = idx.resolve_bookmark(bm)
            assert vspan.verified_digest is True
            assert vspan.text == doc[rec.char_start : rec.char_end]
            assert vspan.text.encode("utf-8") == doc_bytes[rec.byte_start : rec.byte_end]

        target_cid = next(i for i, ch in enumerate(chunks) if "東京" in ch)
        chunk_txt = chunks[target_cid]
        c0 = chunk_txt.index("東京")
        c1 = c0 + len("東京")
        bm_char = idx.make_bookmark(target_cid, local_char_start=c0, local_char_end=c1, include_span_digest=True)
        v_char = idx.resolve_bookmark(bm_char)
        assert v_char.text == "東京"
        assert v_char.bookmark.byte_length == 6
        assert v_char.bookmark.char_length == 2

        rec_t = idx.get_record(target_cid)
        local_b0 = bm_char.byte_start - rec_t.byte_start
        local_b1 = bm_char.byte_end - rec_t.byte_start
        bm_byte = idx.make_bookmark(target_cid, local_byte_start=local_b0, local_byte_end=local_b1)
        assert idx.resolve_bookmark(bm_byte).text == "東京"

        with pytest.raises(BookmarkSpanError, match="UTF-8"):
            idx.make_bookmark(target_cid, local_byte_start=local_b0 + 1, local_byte_end=local_b1)

        bad_mid_bm = SourceSpanBookmark(
            source_sha256=idx.source_sha256,
            doc_id=idx.doc_id,
            chunk_id=target_cid,
            byte_start=bm_char.byte_start + 1,
            byte_end=bm_char.byte_end,
            char_start=bm_char.char_start,
            char_end=bm_char.char_end,
            token_estimate=1,
        )
        with pytest.raises(BookmarkSpanError, match="UTF-8"):
            idx.resolve_bookmark(bad_mid_bm)

        bad_align_bm = SourceSpanBookmark(
            source_sha256=idx.source_sha256,
            doc_id=idx.doc_id,
            chunk_id=target_cid,
            byte_start=bm_char.byte_start,
            byte_end=bm_char.byte_end,
            char_start=bm_char.char_start + 1,
            char_end=bm_char.char_end,
            token_estimate=1,
        )
        with pytest.raises(BookmarkSpanError):
            idx.resolve_bookmark(bad_align_bm)

    with ContextBookmarkIndex.open(bdir, mmap=True) as reopened:
        bm_rt = SourceSpanBookmark.from_dict(bm_char.to_dict())
        assert reopened.resolve_bookmark(bm_rt).text == "東京"


def test_locate_chunk_spans_rejects_shifted_duplicate_and_malformed_tuples(tmp_path: Path) -> None:
    """P0-2: shifted duplicate span `(4, 7, 0, 3)` on `'foo foo'` and bad tuple lengths raise `BookmarkSpanError`."""
    # Duplicate substring with mismatched byte_start (4) vs char_start (0 -> 0 B)!
    with pytest.raises(BookmarkSpanError, match="byte_start"):
        ContextBookmarkIndex.build(
            ["foo"],
            doc_id="dup_shift",
            out_dir=tmp_path / "dup_shift",
            source_text="foo foo",
            chunk_spans=[(4, 7, 0, 3)],
        )

    # Bad tuple length raises BookmarkSpanError (not raw ValueError)
    with pytest.raises(BookmarkSpanError, match="4-tuple"):
        ContextBookmarkIndex.build(
            ["foo"],
            doc_id="bad_tuple2",
            out_dir=tmp_path / "bad_tuple2",
            source_text="foo foo",
            chunk_spans=[(0, 3)],  # type: ignore[list-item]
        )
    with pytest.raises(BookmarkSpanError, match="4-tuple"):
        ContextBookmarkIndex.build(
            ["foo"],
            doc_id="bad_tuple5",
            out_dir=tmp_path / "bad_tuple5",
            source_text="foo foo",
            chunk_spans=[(0, 3, 0, 3, 99)],  # type: ignore[list-item]
        )

    # Valid aligned custom span succeeds; non-contiguous source reconstruction fails closed!
    with ContextBookmarkIndex.build(
        ["foo"],
        doc_id="valid_sub",
        out_dir=tmp_path / "valid_sub",
        source_text="foo foo",
        chunk_spans=[(4, 7, 4, 7)],
    ) as sub_idx:
        assert sub_idx.fetch_verified_chunks([0])[0].text == "foo"
        # Non-contiguous custom span CANNOT silently pass verify_source_sha256=True!
        with pytest.raises(BookmarkIntegrityError, match="source_sha256"):
            sub_idx.verify_all(verify_source_sha256=True)
        with pytest.raises(BookmarkIntegrityError, match="losslessly reconstruct"):
            sub_idx.reconstruct_verified_source()
        # Chunk-level verification with verify_source_sha256=False still succeeds
        v_chunks = sub_idx.verify_all(verify_source_sha256=False)
        assert v_chunks["chunks_verified"] == 1 and v_chunks["source_sha256_verified"] is False


def test_fail_closed_stale_digest_tamper_cross_doc_and_budget(tmp_path: Path) -> None:
    """Verify strict fail-closed errors for stale digests, tampered FSTX/manifests, cross-doc, and budgets."""
    chunks_a = [
        "[Article: Indemnity] Party A indemnifies Party B up to $500,000.",
        "[Article: Governing Law] Governed by the laws of Delaware.",
        "[Article: Termination] Either party may terminate on 30 days written notice.",
    ]
    dir_a = tmp_path / "doc_a"
    dir_b = tmp_path / "doc_b"

    with ContextBookmarkIndex.build(chunks_a, doc_id="doc_a", out_dir=dir_a, separator="\n\n") as idx_a, \
         ContextBookmarkIndex.build(chunks_a, doc_id="doc_b", out_dir=dir_b, separator="\n\n") as idx_b:
        bm_a = idx_a.make_bookmark(1, include_span_digest=True)
        assert idx_a.resolve_bookmark(bm_a).text == chunks_a[1]

        # P2-4: Uppercase SHA-256 hex normalizes to lowercase and resolves cleanly
        upper_bm = SourceSpanBookmark(
            source_sha256=bm_a.source_sha256.upper(),
            doc_id=bm_a.doc_id,
            chunk_id=bm_a.chunk_id,
            byte_start=bm_a.byte_start,
            byte_end=bm_a.byte_end,
            char_start=bm_a.char_start,
            char_end=bm_a.char_end,
            token_estimate=bm_a.token_estimate,
            chunk_sha256=bm_a.chunk_sha256.upper() if bm_a.chunk_sha256 else None,
            span_sha256=bm_a.span_sha256.upper() if bm_a.span_sha256 else None,
        )
        assert upper_bm.source_sha256 == bm_a.source_sha256
        assert idx_a.resolve_bookmark(upper_bm).text == chunks_a[1]

        # P2-4: from_dict rejects bool before int(...)
        bad_dict = bm_a.to_dict()
        bad_dict["chunk_id"] = True
        with pytest.raises(BookmarkSpanError, match="integer"):
            SourceSpanBookmark.from_dict(bad_dict)
        bad_rec = idx_a.get_record(0).to_dict()
        bad_rec["byte_end"] = False
        with pytest.raises(BookmarkSpanError, match="integer"):
            ChunkSpanRecord.from_dict(bad_rec)

        # 1. Cross-document handle mismatch (even with identical text!)
        with pytest.raises(BookmarkIntegrityError, match="Cross-document"):
            idx_b.resolve_bookmark(bm_a)

        # 2. Stale/wrong source_sha256, chunk_sha256, span_sha256
        stale_src_bm = SourceSpanBookmark(
            source_sha256="0" * 64,
            doc_id=bm_a.doc_id,
            chunk_id=bm_a.chunk_id,
            byte_start=bm_a.byte_start,
            byte_end=bm_a.byte_end,
            char_start=bm_a.char_start,
            char_end=bm_a.char_end,
            token_estimate=bm_a.token_estimate,
            chunk_sha256=bm_a.chunk_sha256,
        )
        with pytest.raises(BookmarkIntegrityError, match="source_sha256"):
            idx_a.resolve_bookmark(stale_src_bm)

        stale_chunk_bm = SourceSpanBookmark(
            source_sha256=bm_a.source_sha256,
            doc_id=bm_a.doc_id,
            chunk_id=bm_a.chunk_id,
            byte_start=bm_a.byte_start,
            byte_end=bm_a.byte_end,
            char_start=bm_a.char_start,
            char_end=bm_a.char_end,
            token_estimate=bm_a.token_estimate,
            chunk_sha256="f" * 64,
        )
        with pytest.raises(BookmarkIntegrityError, match="chunk_sha256"):
            idx_a.resolve_bookmark(stale_chunk_bm)

        stale_span_bm = SourceSpanBookmark(
            source_sha256=bm_a.source_sha256,
            doc_id=bm_a.doc_id,
            chunk_id=bm_a.chunk_id,
            byte_start=bm_a.byte_start,
            byte_end=bm_a.byte_end,
            char_start=bm_a.char_start,
            char_end=bm_a.char_end,
            token_estimate=bm_a.token_estimate,
            chunk_sha256=bm_a.chunk_sha256,
            span_sha256="e" * 64,
        )
        with pytest.raises(BookmarkIntegrityError, match="span_sha256"):
            idx_a.resolve_bookmark(stale_span_bm)

        # 3. Out-of-range chunk_id and out-of-range byte span
        with pytest.raises(BookmarkSpanError):
            idx_a.get_record(99)
        oob_bm = SourceSpanBookmark(
            source_sha256=bm_a.source_sha256,
            doc_id=bm_a.doc_id,
            chunk_id=bm_a.chunk_id,
            byte_start=bm_a.byte_start,
            byte_end=bm_a.byte_end + 10,
            char_start=bm_a.char_start,
            char_end=bm_a.char_end,
            token_estimate=bm_a.token_estimate,
        )
        with pytest.raises(BookmarkSpanError):
            idx_a.resolve_bookmark(oob_bm)

        # 4. Budget overflow (both direct and spoofed low token_estimate)
        with pytest.raises(BookmarkBudgetError, match="max_bytes"):
            idx_a.resolve_bookmark(bm_a, max_bytes=4)
        with pytest.raises(BookmarkBudgetError, match="max_tokens"):
            idx_a.resolve_bookmark(bm_a, max_tokens=2)
        spoofed_tok_bm = SourceSpanBookmark(
            source_sha256=bm_a.source_sha256,
            doc_id=bm_a.doc_id,
            chunk_id=bm_a.chunk_id,
            byte_start=bm_a.byte_start,
            byte_end=bm_a.byte_end,
            char_start=bm_a.char_start,
            char_end=bm_a.char_end,
            token_estimate=1,
        )
        with pytest.raises(BookmarkBudgetError, match="max_tokens"):
            idx_a.resolve_bookmark(spoofed_tok_bm, max_tokens=2)

        all_bms = [idx_a.make_bookmark(i) for i in range(3)]
        with pytest.raises(BookmarkBudgetError, match="max_total_bytes"):
            idx_a.resolve_bookmarks(all_bms, max_total_bytes=80)
        with pytest.raises(BookmarkBudgetError, match="max_total_tokens"):
            idx_a.resolve_bookmarks(all_bms, max_total_tokens=20)

    # 5. Tampered digests.bin on disk -> caught immediately on open() & runtime read
    dir_tamper_dig = tmp_path / "tamper_dig"
    with ContextBookmarkIndex.build(chunks_a, doc_id="td", out_dir=dir_tamper_dig):
        pass
    dig_p = dir_tamper_dig / "digests.bin"
    raw_dig = bytearray(dig_p.read_bytes())
    raw_dig[0] ^= 0xFF
    dig_p.write_bytes(bytes(raw_dig))
    with pytest.raises(BookmarkIntegrityError, match="digests.bin"):
        ContextBookmarkIndex.open(dir_tamper_dig)
    with ContextBookmarkIndex.open(dir_tamper_dig, verify_manifest_digests=False) as td_idx:
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch"):
            td_idx.fetch_verified_chunks([0])
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch"):
            td_idx.count_matches("Delaware")
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch"):
            td_idx.section_scan()

    # 6. Tampered FSTX0001 frame bytes (inside active frame range) -> caught on read & scan!
    dir_tamper_fstx = tmp_path / "tamper_fstx"
    with ContextBookmarkIndex.build(chunks_a, doc_id="tf", out_dir=dir_tamper_fstx, frame_codec="deflate-raw") as tf_build:
        f_b0, f_b1 = tf_build._fstx.frame_byte_range(0)
    fstx_p = dir_tamper_fstx / "text.fstx"
    raw_fstx = bytearray(fstx_p.read_bytes())
    raw_fstx[(f_b0 + f_b1) // 2] ^= 0x55
    fstx_p.write_bytes(bytes(raw_fstx))
    with ContextBookmarkIndex.open(dir_tamper_fstx) as tf_idx:
        with pytest.raises(BookmarkIntegrityError):
            tf_idx.fetch_verified_chunks([0])
        with pytest.raises(BookmarkIntegrityError):
            tf_idx.count_matches("Delaware")

    # 7. Silent valid-zlib text substitution in text.fstx (same byte length!) -> caught by SHA-256!
    dir_subst = tmp_path / "tamper_subst"
    with ContextBookmarkIndex.build(chunks_a, doc_id="ts", out_dir=dir_subst, frame_codec="deflate-raw"):
        pass
    evil_chunks = list(chunks_a)
    evil_chunks[1] = evil_chunks[1].replace("Delaware", "NewYork!")
    pack_seekable_text_store(evil_chunks, dir_subst / "text.fstx", frame_codec="deflate-raw")
    with ContextBookmarkIndex.open(dir_subst) as ts_idx:
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch"):
            ts_idx.fetch_verified_chunks([1])
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch"):
            ts_idx.count_matches("NewYork")
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch"):
            ts_idx.section_scan()

    # 8. P2-4: Corrupt vpack, corrupt fsbm, tampered raw_utf8_bytes, and bad hybrid_weights raise BookmarkIntegrityError!
    rng = np.random.default_rng(9)
    vecs = rng.standard_normal((len(chunks_a), 128)).astype(np.float32)
    dir_corrupt = tmp_path / "corrupt_components"
    with ContextBookmarkIndex.build(chunks_a, doc_id="cc", out_dir=dir_corrupt, embeddings=vecs):
        pass
    # Corrupt hybrid_weights in manifest
    mf_p = dir_corrupt / "manifest.json"
    orig_mf = json.loads(mf_p.read_text(encoding="utf-8"))
    for bad_w in ([0.0, 0.0], [-1.0, 1.0], [True, 1.0], "bad"):
        mf_bad = dict(orig_mf, hybrid_weights=bad_w)
        mf_p.write_text(json.dumps(mf_bad), encoding="utf-8")
        with pytest.raises(BookmarkIntegrityError, match="hybrid_weights"):
            ContextBookmarkIndex.open(dir_corrupt)
    # Tampered raw_utf8_bytes in manifest -> verify_all(verify_source_sha256=True) MUST fail closed!
    mf_tamper_len = dict(orig_mf, raw_utf8_bytes=orig_mf["raw_utf8_bytes"] + 16)
    mf_p.write_text(json.dumps(mf_tamper_len), encoding="utf-8")
    with ContextBookmarkIndex.open(dir_corrupt) as tam_len_idx:
        with pytest.raises(BookmarkIntegrityError, match="source_sha256"):
            tam_len_idx.verify_all(verify_source_sha256=True)
    # Restore valid manifest, then corrupt vectors.vpack and terms.fsbm
    mf_p.write_text(json.dumps(orig_mf), encoding="utf-8")
    vp_orig = (dir_corrupt / "vectors.vpack").read_bytes()
    (dir_corrupt / "vectors.vpack").write_bytes(b"BADVPACK" + vp_orig[8:])
    with pytest.raises(BookmarkIntegrityError, match="vpack"):
        ContextBookmarkIndex.open(dir_corrupt)
    (dir_corrupt / "vectors.vpack").write_bytes(vp_orig)
    (dir_corrupt / "terms.fsbm").write_bytes(b"BADFSBM")
    with pytest.raises(BookmarkIntegrityError, match="BM25"):
        ContextBookmarkIndex.open(dir_corrupt)


def test_deterministic_count_matches_boundaries_cross_chunk_and_section_scan(tmp_path: Path) -> None:
    """Verify exact literal/regex counts, conditional boundaries (`$500`/`C++`/`.vpack`), cross-chunk phrases, & sections."""
    chunks = [
        "[Article: Arbitration Clause]\nArbitration applies to every dispute. Indemnity cap is $500; indemnity excludes fraud. Not $5000.",
        "[Article: Confidentiality]\nConfidential records use C++ and foo.vpack (never ABC++ or .vpack2). Non-indemnity survives.",
        "[Article: Assignment Rights]\nAssignment requires consent. Indemnity notice due within 10 business days.",
        "# Appendix A: Audit Trail\nAudit logs track every indemnity claim and INDEMNITY review.",
        "def verify_indemnity_schedule():\n    return 'no header match here except AST def'",
    ]
    with ContextBookmarkIndex.build(chunks, doc_id="contract_scan", out_dir=tmp_path / "scan_idx", separator="\n\n") as idx:
        res_ww = idx.count_matches("indemnity", whole_word=True, case_sensitive=False)
        assert res_ww.chunks_scanned == 5
        assert res_ww.chunks_verified == 5
        assert res_ww.total_matches == 6
        assert res_ww.matching_chunk_ids == (0, 1, 2, 3)
        for m in res_ww.matches:
            vspan = idx.resolve_bookmark(m.bookmark)
            assert vspan.text == m.match_text

        # P1-3: Non-word prefix/suffix whole_word boundaries ($500, C++, .vpack)
        assert idx.count_matches("$500", whole_word=True).total_matches == 1
        assert idx.count_matches("C++", whole_word=True).total_matches == 1
        assert idx.count_matches(".vpack", whole_word=True).total_matches == 1

        # Case-sensitive whole-word count
        res_cs = idx.count_matches("INDEMNITY", whole_word=True, case_sensitive=True)
        assert res_cs.total_matches == 1
        assert res_cs.matching_chunk_ids == (3,)

        # Regex count with max_matches cap
        res_rx = idx.count_matches(r"\b(?:10|500)\b", regex=True, max_matches=1)
        assert res_rx.total_matches == 2
        assert len(res_rx.matches) == 1

        # Section scan: all headings starting with capital 'A'
        sec_a = idx.section_scan(filter_pattern=r"^A", regex=True, case_sensitive=True)
        assert sec_a.chunks_verified == 5
        assert sec_a.total_sections == 3
        headings = [e.heading for e in sec_a.entries]
        assert "Arbitration Clause" in headings
        assert "Assignment Rights" in headings
        assert any(h.startswith("Appendix A") for h in headings)
        for e in sec_a.entries:
            resolved = idx.resolve_bookmark(e.bookmark)
            assert e.heading in resolved.text or resolved.text in e.snippet

    # P1-3: Cross-chunk phrase AND mid-word split safety (separator="")
    split_chunks = ["Prefix alpha", " beta and indem", "nity trailing"]
    with ContextBookmarkIndex.build(split_chunks, doc_id="cross_chunk", out_dir=tmp_path / "cross_idx", separator="") as cidx:
        # Cross-chunk phrase "alpha beta" spans c0 -> c1
        res_phrase = cidx.count_matches("alpha beta", whole_word=True)
        assert res_phrase.total_matches == 1
        assert res_phrase.matching_chunk_ids == (0, 1)
        assert res_phrase.matches[0].spans_multiple_chunks is True
        assert res_phrase.matches[0].end_chunk_id == 1
        # Bookmark remains chunk-bounded and strictly resolvable
        assert cidx.resolve_bookmark(res_phrase.matches[0].bookmark).text == "alpha"

        # Mid-word split "indem" | "nity": MUST NOT false-match whole-word "indem", MUST match "indemnity"!
        assert cidx.count_matches("indem", whole_word=True).total_matches == 0
        res_word = cidx.count_matches("indemnity", whole_word=True)
        assert res_word.total_matches == 1
        assert res_word.matching_chunk_ids == (1, 2)


def test_tmm_cc_hybrid_retrieval_default_weights_exclude_and_sidecar_size(tmp_path: Path) -> None:
    """Verify `ContextBookmarkIndex.search_hybrid` (`TMM+CC (1.0, 0.25)`), sidecar size, and load flags."""
    rng = np.random.default_rng(2026)
    dim = 128
    n_chunks = 32
    base_vecs = rng.standard_normal((n_chunks, dim)).astype(np.float32)
    base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True)

    q_vec = rng.standard_normal((dim,)).astype(np.float32)
    q_vec /= np.linalg.norm(q_vec)
    ortho = rng.standard_normal((dim,)).astype(np.float32)
    ortho -= float(np.dot(ortho, q_vec)) * q_vec
    ortho /= np.linalg.norm(ortho)

    base_vecs[7] = q_vec
    base_vecs[19] = ortho
    chunks = [f"Generic background paragraph number {i} covering routine administration." for i in range(n_chunks)]
    chunks[7] = "The merger break fee payable by the acquirer equals forty million dollars."
    chunks[19] = "fee fee fee fee fee unrelated filler text about office supplies."

    bdir = tmp_path / "hyb_bundle"
    with ContextBookmarkIndex.build(
        chunks,
        doc_id="hyb_doc",
        out_dir=bdir,
        embeddings=base_vecs,
        vpack_codec="e8_2b",
    ) as idx:
        assert idx.hybrid_weights == DEFAULT_HYBRID_WEIGHTS == (1.0, 0.25)
        assert idx.hybrid_theoretical_mins == DEFAULT_HYBRID_THEORETICAL_MINS == (None, 0.0)
        assert idx.has_vpack is True
        assert idx.has_bm25 is True

        hits = idx.search_hybrid("merger fee", q_vec, top_k=3)
        assert len(hits) == 3
        assert hits[0][0].chunk_id == 7
        assert idx.resolve_bookmark(hits[0][0]).text == chunks[7]

        hits_excl = idx.search_hybrid("merger fee", q_vec, top_k=3, exclude={7})
        assert all(bm.chunk_id != 7 for bm, _ in hits_excl)

        sz = idx.compare_serialized_size()
        assert sz.num_chunks == n_chunks
        assert sz.direct_u64_offsets_bytes == (n_chunks + 1) * 8
        assert sz.digests_bin_bytes == 32 * n_chunks
        assert sz.vpack_bytes > 0
        assert sz.bm25_bytes > 0
        assert sz.fstx_bytes > 0
        assert sz.manifest_total_bytes == sz.manifest_json_bytes + sz.spans_bin_bytes + sz.digests_bin_bytes

    # P2-4: Compare gated vpack_bytes/bm25_bytes when opened with load_vpack=False / load_bm25=False
    with ContextBookmarkIndex.open(bdir, mmap=True, load_vpack=False, load_bm25=False) as text_only:
        sz_t = text_only.compare_serialized_size()
        assert sz_t.vpack_bytes == 0
        assert sz_t.bm25_bytes == 0
        assert sz_t.fstx_bytes > 0

    # P2-4: Verify `vectors.rerank.f16` sidecar size is accounted for when present
    sidecar_p = bdir / "vectors.rerank.f16"
    sidecar_p.write_bytes(b"\x00" * 512)
    with ContextBookmarkIndex.open(bdir, mmap=True) as reopened:
        hits2 = reopened.search_hybrid("merger fee", q_vec, top_k=3)
        assert hits2[0][0].chunk_id == 7
        sz2 = reopened.compare_serialized_size()
        assert sz2.vpack_bytes == (bdir / "vectors.vpack").stat().st_size + 512


def test_sentinels_empty_zero_norm_duplicate_non_utf8_and_optional_toc(tmp_path: Path) -> None:
    """Verify edge-case sentinels across bookmark index, vector sanitization, and optional structural TOC."""
    with pytest.raises(BookmarkSpanError, match="UTF-8"):
        ContextBookmarkIndex.build(b"\xff\xfe\x80invalid", doc_id="bad_utf8")
    with pytest.raises(BookmarkSpanError, match="UTF-8"):
        ContextBookmarkIndex.build(["valid", "bad\ud800surrogate"], doc_id="bad_surr")
    with pytest.raises(BookmarkSpanError, match="UTF-8"):
        build_structural_toc([b"\xff\xfe"], doc_id="bad_toc")

    with ContextBookmarkIndex.build([], doc_id="empty_doc", out_dir=tmp_path / "empty") as eidx:
        assert eidx.num_chunks == 0
        assert eidx.search_bm25("anything", top_k=4) == []
        assert eidx.count_matches("anything").total_matches == 0
        assert eidx.section_scan().total_sections == 0
        etoc = eidx.build_structural_toc(max_tokens=64)
        assert etoc.num_chunks == 0 and etoc.token_estimate == 0

    dup_chunks = ["Identical repeated boilerplate clause."] * 12
    zero_emb = np.zeros((12, 128), dtype=np.float32)
    zero_emb[3, 0] = 3.0
    normed = sanitize_vectors_unit_norm(zero_emb)
    assert np.all(np.isfinite(normed))
    assert float(np.linalg.norm(normed[0])) == 0.0
    assert abs(float(np.linalg.norm(normed[3])) - 1.0) < 1e-5

    bad_nan = zero_emb.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        sanitize_vectors_unit_norm(bad_nan)

    with ContextBookmarkIndex.build(
        dup_chunks, doc_id="dup_doc", out_dir=tmp_path / "dup", embeddings=zero_emb
    ) as didx:
        z_hits = didx.search_hybrid("boilerplate", np.zeros(128, dtype=np.float32), top_k=3)
        assert all(np.isfinite(sc) for _, sc in z_hits)
        assert didx.search_dense(np.zeros(128, dtype=np.float32), top_k=3) == []
        d_hits = didx.search_dense(normed[3], top_k=3)
        assert d_hits and d_hits[0][0].chunk_id == 3

        toc_dup = build_structural_toc(dup_chunks, doc_id="dup_doc", max_tokens=24, embeddings=zero_emb)
        assert toc_dup.token_estimate <= 24
        assert "SPIKES:" not in toc_dup.text

    headed_chunks = [f"[Article: Section {i:03d} Governing Covenant]\nBody text for clause {i}." for i in range(80)]
    toc_128 = build_structural_toc(headed_chunks, doc_id="headed", max_tokens=128)
    assert toc_128.token_estimate <= 128
    assert toc_128.coverage_chunks == 80
    assert "SPIKES:" not in toc_128.text

    # NIT-1: Tiny budget clips cleanly without duplicating `[c0-` inside `entry.label`
    toc_tiny = build_structural_toc(headed_chunks, doc_id="headed", max_tokens=5)
    assert toc_tiny.token_estimate <= 5
    assert toc_tiny.entries
    assert not toc_tiny.entries[0].label.startswith("[c")
    with pytest.raises(BookmarkBudgetError):
        build_structural_toc(headed_chunks, doc_id="headed", max_tokens=0)


def test_warm_128k_scan_and_hybrid_lookup_latency(tmp_path: Path) -> None:
    """Measure warm full-doc verified FSTX0001 scan and warm hybrid lookup on a ~128K-token doc."""
    n_chunks = 640
    filler = (
        "The parties agree to maintain accurate accounting records, adhere to compliance covenants, "
        "and deliver quarterly governance notices to designated representatives in accordance with "
        "standard operational procedures across all operating subsidiaries and regional branches. "
    ) * 3
    chunks = []
    for i in range(n_chunks):
        marker = "Special Covenant AlphaToken appears here." if i % 40 == 0 else "Routine covenant paragraph."
        chunks.append(f"[Article: Clause {i:03d}]\n{marker}\n{filler}")

    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((n_chunks, 128)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q_vec = vecs[120].copy()

    bdir = tmp_path / "bench_128k"
    with ContextBookmarkIndex.build(
        chunks, doc_id="doc_128k", out_dir=bdir, embeddings=vecs, vpack_codec="e8_2b"
    ) as idx:
        assert idx.total_token_estimate >= 100_000
        sz = idx.compare_serialized_size()
        assert sz.fstx_compression_ratio > 2.0

    with ContextBookmarkIndex.open(bdir, mmap=True) as warm:
        _ = warm.count_matches("AlphaToken", whole_word=True)
        _ = warm.search_hybrid("Special Covenant AlphaToken", q_vec, top_k=4)

        scan_times: list[float] = []
        for _ in range(3):
            res = warm.count_matches("AlphaToken", whole_word=True)
            assert res.total_matches == 16
            assert res.chunks_verified == n_chunks
            scan_times.append(res.elapsed_ms)

        lookup_times: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            hits = warm.search_hybrid("Special Covenant AlphaToken", q_vec, top_k=4)
            spans = warm.resolve_bookmarks([bm for bm, _ in hits])
            lookup_times.append((time.perf_counter() - t0) * 1000.0)
            assert len(spans) == 4
            assert all(sp.verified_digest for sp in spans)

        med_scan_ms = float(np.median(scan_times))
        med_lookup_ms = float(np.median(lookup_times))
        print(
            f"\n[128K benchmark] chunks={n_chunks} tokens~={warm.total_token_estimate} "
            f"warm_fstx_scan_med={med_scan_ms:.2f}ms warm_hybrid_lookup_med={med_lookup_ms:.2f}ms"
        )
        # NIT-3: Generous non-flaky bound under E-core/co-exec throttling while printing exact ms
        assert med_scan_ms < 500.0, f"Warm 128K FSTX0001 verified scan regressed: {med_scan_ms:.2f} ms"
        assert med_lookup_ms < 500.0, f"Warm 128K hybrid lookup + verify regressed: {med_lookup_ms:.2f} ms"


def test_build_closes_handles_on_open_failure_and_open_rejects_corrupt_manifest_and_spans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build() closes already-opened mmap handles on failure; open() fails closed with BookmarkIntegrityError."""
    import fast_search.verbatim_store as vs

    # 1. Simulate open_bm25_wire failure inside build() after fstx_handle is opened -> fstx_handle MUST be closed.
    closed_flags: list[bool] = []
    real_open_fstx = vs.open_seekable_text_store

    def _spy_open_fstx(*args: Any, **kwargs: Any) -> Any:
        handle = real_open_fstx(*args, **kwargs)
        orig_close = handle.close

        def _wrapped_close() -> None:
            closed_flags.append(True)
            orig_close()

        handle.close = _wrapped_close  # type: ignore[method-assign]
        return handle

    def _boom_bm25(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected bm25 open error")

    monkeypatch.setattr(vs, "open_seekable_text_store", _spy_open_fstx)
    monkeypatch.setattr(vs, "open_bm25_wire", _boom_bm25)
    with pytest.raises(RuntimeError, match="injected bm25 open error"):
        ContextBookmarkIndex.build(["hello world"], doc_id="leak_check_doc")
    assert closed_flags == [True], "fstx_handle leaked open when build() failed!"
    monkeypatch.undo()

    # 2. Corrupt manifest non-string separator / doc_id and inverted spans.bin -> BookmarkIntegrityError.
    bdir = tmp_path / "corrupt_bundle"
    with ContextBookmarkIndex.build(["alpha", "beta"], doc_id="c_doc", out_dir=bdir) as _:
        pass

    mp = bdir / "manifest.json"
    orig_m = json.loads(mp.read_text(encoding="utf-8"))

    bad_sep = dict(orig_m, separator=None)
    mp.write_text(json.dumps(bad_sep), encoding="utf-8")
    with pytest.raises(BookmarkIntegrityError, match="separator"):
        ContextBookmarkIndex.open(bdir)

    bad_doc = dict(orig_m, doc_id=12345)
    mp.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(BookmarkIntegrityError, match="doc_id"):
        ContextBookmarkIndex.open(bdir)

    mp.write_text(json.dumps(orig_m), encoding="utf-8")
    sp = bdir / "spans.bin"
    raw_spans = bytearray(sp.read_bytes())
    # Invert chunk 0: byte_start=5, byte_end=2 (< byte_start) within raw_utf8_bytes=9
    vs._SPAN_RECORD_STRUCT.pack_into(raw_spans, 0, 5, 2, 0, 5, 1)
    sp.write_bytes(bytes(raw_spans))
    with pytest.raises(BookmarkIntegrityError, match="Corrupt span record"):
        ContextBookmarkIndex.open(bdir, verify_manifest_digests=False)


def test_search_hybrid_zero_norm_on_vpack_only_index_returns_empty(tmp_path: Path) -> None:
    """Zero-norm / NaN query vectors on vpack-only (`build_bm25=False`) indexes return [] cleanly."""
    chunks = [
        "Alpha covenant clause.",
        "Beta indemnification clause.",
        "Gamma termination clause.",
    ]
    emb = np.zeros((3, 128), dtype=np.float32)
    emb[0, 0] = 1.0
    emb[1, 1] = 1.0
    emb[2, 2] = 1.0
    idx_dir = tmp_path / "vpack_only_zero_norm"
    with ContextBookmarkIndex.build(
        chunks,
        doc_id="vpack-only-zero",
        out_dir=idx_dir,
        embeddings=emb,
        build_bm25=False,
    ) as idx:
        assert idx.has_vpack is True
        assert idx.has_bm25 is False
        assert idx.search_hybrid("Alpha", np.zeros(128, dtype=np.float32), top_k=3) == []
        with pytest.raises(ValueError, match="NaN"):
            idx.search_hybrid("Alpha", np.full(128, np.nan, dtype=np.float32), top_k=3)
        hits = idx.search_hybrid("Alpha", emb[0], top_k=2)
        assert hits and hits[0][0].chunk_id == 0


def test_count_matches_verifies_source_sha256_and_source_text_separators(tmp_path: Path) -> None:
    """count_matches fails closed on tampered same-length separator and never fabricates heterogeneous gaps."""
    # 1. Tampering manifest.json["separator"] from "\n" -> " " (same 1-byte/1-char length) MUST fail closed.
    bdir = tmp_path / "tamper_sep_scan"
    with ContextBookmarkIndex.build(["foo", "bar"], doc_id="sep_tamper", out_dir=bdir, separator="\n") as idx:
        assert idx.count_matches("foo\nbar").total_matches == 1
        assert idx.count_matches("foo bar").total_matches == 0

    mp = bdir / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["separator"] = " "
    mp.write_text(json.dumps(m), encoding="utf-8")

    with ContextBookmarkIndex.open(bdir) as tampered:
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch during count_matches"):
            tampered.count_matches("foo bar")
        assert tampered.digest_mismatches >= 1

    # 2. Contradictory separator with explicit source_text derives actual uniform gap ("\n") losslessly.
    with ContextBookmarkIndex.build(
        ["foo", "bar"],
        doc_id="contradict_sep",
        out_dir=tmp_path / "contradict_sep",
        source_text="foo\nbar",
        separator=" ",
    ) as idx_u:
        assert idx_u.separator == "\n"
        assert idx_u.count_matches("foo\nbar").total_matches == 1
        assert idx_u.count_matches("foo bar").total_matches == 0
        assert idx_u.reconstruct_verified_source()[0] == "foo\nbar"

    # 3. Heterogeneous same-length gaps ("\n" and "\t") do NOT fabricate a bogus joined stream.
    with ContextBookmarkIndex.build(
        ["foo", "bar", "baz"],
        doc_id="hetero_gaps",
        out_dir=tmp_path / "hetero_gaps",
        source_text="foo\nbar\tbaz",
        separator="\n",
    ) as idx_h:
        assert idx_h.separator == ""
        assert idx_h.count_matches("foo").total_matches == 1
        assert idx_h.count_matches("bar\nbaz").total_matches == 0
        with pytest.raises(BookmarkIntegrityError, match="losslessly reconstruct"):
            idx_h.reconstruct_verified_source()


def test_section_scan_toc_source_sha256_cross_chunk_and_sparse_gap_guard(tmp_path: Path) -> None:
    """P1 fixes: section_scan/TOC verify source_sha256, avoid cross-chunk errors, and sparse gaps never become separator."""
    # 1. Tampered source_sha256 or same-length separator fails closed in section_scan() AND build_structural_toc().
    bdir = tmp_path / "sec_tamper"
    with ContextBookmarkIndex.build(
        ["# Alpha Clause\nBody A.", "# Beta Clause\nBody B."],
        doc_id="sec_tamper",
        out_dir=bdir,
        separator="\n",
    ) as idx:
        assert idx.section_scan().total_sections == 2
        assert idx.build_structural_toc().num_chunks == 2

    mp = bdir / "manifest.json"
    orig_m = json.loads(mp.read_text(encoding="utf-8"))
    # Flip 1 nibble of source_sha256
    bad_hash = ("0" if orig_m["source_sha256"][0] != "0" else "1") + orig_m["source_sha256"][1:]
    mp.write_text(json.dumps(dict(orig_m, source_sha256=bad_hash)), encoding="utf-8")
    with ContextBookmarkIndex.open(bdir) as tampered_h:
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch during section_scan"):
            tampered_h.section_scan()
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch during build_structural_toc"):
            tampered_h.build_structural_toc()

    # Flip same-length separator ("\n" -> " ")
    mp.write_text(json.dumps(dict(orig_m, separator=" ")), encoding="utf-8")
    with ContextBookmarkIndex.open(bdir) as tampered_s:
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch during section_scan"):
            tampered_s.section_scan()
        with pytest.raises(BookmarkIntegrityError, match="SHA-256 mismatch during build_structural_toc"):
            tampered_s.build_structural_toc()

    # 2. Mid-line chunk split does NOT create false-positive ^SECTION heading; split [Article: ...] IS found.
    prefix = "# Real Heading\n" + ("a " * 28) + "referencing "
    doc_fp = prefix + "SECTION 99 of the contract.\n"
    with ContextBookmarkIndex.build(doc_fp, doc_id="sec_fp", out_dir=tmp_path / "sec_fp", max_chunk_chars=len(prefix)) as idx_fp:
        assert idx_fp.num_chunks >= 2
        sec_fp = idx_fp.section_scan()
        assert [e.heading for e in sec_fp.entries] == ["Real Heading"]
        assert sec_fp.total_sections == 1
        assert idx_fp.resolve_bookmark(sec_fp.entries[0].bookmark).text == "# Real Heading"

    part_a = "[Article: First] alpha body.\n" + ("word " * 10) + "[Article: Split Across "
    doc_fn = part_a + "Boundary] right here.\n"
    with ContextBookmarkIndex.build(doc_fn, doc_id="sec_fn", out_dir=tmp_path / "sec_fn", max_chunk_chars=len(part_a)) as idx_fn:
        assert idx_fn.num_chunks >= 2
        sec_fn = idx_fn.section_scan()
        assert [e.heading for e in sec_fn.entries] == ["First", "Split Across Boundary"]
        assert sec_fn.total_sections == 2
        for e in sec_fn.entries:
            resolved = idx_fn.resolve_bookmark(e.bookmark)
            assert resolved.text != ""

    # 3. Sparse unindexed prose gap between 2 chunks MUST NOT be promoted into manifest.json["separator"].
    big_middle = "UNINDEXED_SECRET_MIDDLE " * 160
    sparse_src = f"HEADER_CHUNK\n{big_middle}\nFOOTER_CHUNK"
    sparse_dir = tmp_path / "sparse2"
    with ContextBookmarkIndex.build(
        ["HEADER_CHUNK", "FOOTER_CHUNK"],
        doc_id="sparse2",
        out_dir=sparse_dir,
        source_text=sparse_src,
    ) as idx_sp:
        assert idx_sp.separator == ""
        manifest_raw = (sparse_dir / "manifest.json").read_text(encoding="utf-8")
        assert "UNINDEXED_SECRET_MIDDLE" not in manifest_raw
        assert idx_sp.count_matches("UNINDEXED_SECRET_MIDDLE").total_matches == 0
        assert idx_sp.count_matches("HEADER_CHUNK").total_matches == 1
        assert idx_sp.count_matches("FOOTER_CHUNK").total_matches == 1
        with pytest.raises(BookmarkIntegrityError, match="losslessly reconstruct"):
            idx_sp.reconstruct_verified_source()
