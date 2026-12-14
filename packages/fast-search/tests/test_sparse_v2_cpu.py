"""Pure-CPU tests for `FSSP0002`, `open_sparse_index` magic dispatch, `FSBPE001`, and SAFE-QE `LUT-max`."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from fast_search.bm25_wire import read_sectioned_container_header
from fast_search.sparse import (
    SparseInvertedIndex,
    SparseRerankFusion,
    build_sparse_index,
    open_sparse_index,
)
from fast_search.sparse_v2 import (
    FSBPE_V1_MAGIC,
    FSSP_V2_MAGIC,
    AddedTokenSpec,
    ImplicitMergeBPE,
    SparseIndexV2,
    SparseUpDocEncoder,
    StaticLutExpander,
    decode_vocab_fold_diff,
    encode_vocab_fold_diff,
    gpt2_bytelevel_pretokenize_dfa,
    is_exact_identifier_query,
    pack_sparse_v2,
    pack_sparse_v2_from_index,
    pack_u4_nibbles,
    unpack_u4_nibble_slice,
    unpack_u4_nibbles,
)


def _make_sparse_docs(num_docs: int = 320, vocab_size: int = 256, seed: int = 42):
    rng = np.random.default_rng(seed)
    docs: list[list[tuple[int, float]]] = []
    for i in range(num_docs):
        n_t = int(rng.integers(8, 28))
        tids = rng.choice(vocab_size, size=n_t, replace=False)
        wts = rng.uniform(0.3, 4.5, size=n_t).astype(np.float32)
        docs.append([(int(t), float(w)) for t, w in zip(tids, wts)])
    return docs


def test_u4_nibble_pack_unpack_even_and_odd() -> None:
    for n in (0, 1, 2, 3, 15, 16, 127, 128, 129):
        arr = (np.arange(n, dtype=np.uint8) % 15) + 1
        packed = pack_u4_nibbles(arr)
        assert len(packed) == (n + 1) // 2
        np.testing.assert_array_equal(unpack_u4_nibbles(packed, n), arr)
        if n >= 5:
            np.testing.assert_array_equal(unpack_u4_nibble_slice(packed, 1, n - 2), arr[1 : n - 1])
            np.testing.assert_array_equal(unpack_u4_nibble_slice(packed, 2, n - 3), arr[2 : n - 1])


def test_open_sparse_index_magic_dispatch_v1_vs_v2(tmp_path: Path) -> None:
    docs = _make_sparse_docs(num_docs=180, vocab_size=128, seed=11)
    idx_v1 = build_sparse_index(docs, vocab_size=128)
    p_v1 = idx_v1.save(tmp_path / "idx_v1.fssp")
    p_v2_off = tmp_path / "idx_v2_off.fssp"
    p_v2_rng = tmp_path / "idx_v2_rng.fssp"
    pack_sparse_v2_from_index(idx_v1, p_v2_off, w_min=1.0, doc_order="rgp", wire_plane="transposed_offline")
    pack_sparse_v2_from_index(idx_v1, p_v2_rng, w_min=1.0, doc_order="rgp", wire_plane="tiered_range")

    assert p_v1.read_bytes()[:8] == b"FSSP0001"
    assert p_v2_off.read_bytes()[:8] == FSSP_V2_MAGIC
    assert p_v2_rng.read_bytes()[:8] == FSSP_V2_MAGIC

    loaded_v1 = open_sparse_index(p_v1)
    assert isinstance(loaded_v1, SparseInvertedIndex)

    with open_sparse_index(p_v2_off) as loaded_off, open_sparse_index(p_v2_rng) as loaded_rng:
        assert isinstance(loaded_off, SparseIndexV2)
        assert isinstance(loaded_rng, SparseIndexV2)
        assert loaded_off.wire_plane == "transposed_offline"
        assert loaded_rng.wire_plane == "tiered_range"
        assert loaded_off.num_docs == loaded_rng.num_docs == 180
        assert loaded_off.nnz == loaded_rng.nnz

        # Both wire planes must score identically
        q = [(3, 1.5), (17, 2.2), (64, 0.8), (120, 3.0)]
        id_o, sc_o = loaded_off.score(q, top_k=10)
        id_r, sc_r = loaded_rng.score(q, top_k=10)
        np.testing.assert_array_equal(id_o, id_r)
        np.testing.assert_array_equal(sc_o, sc_r)

        # Verify block_max_u8 exact upper-bound invariant across all blocks
        for tid in range(loaded_rng.vocab_size):
            b0 = int(loaded_rng.term_block_offsets[tid])
            b1 = int(loaded_rng.term_block_offsets[tid + 1])
            for bi in range(b1 - b0):
                _, q4_blk = loaded_rng.decode_term_block(tid, bi)
                assert int(q4_blk.max()) == int(loaded_rng.block_max_u8[b0 + bi])

        # Verify abc Block-Max budget scoring runs cleanly and returns valid docIDs
        id_bm, sc_bm = loaded_rng.score(q, top_k=5, block_max_budget_frac=0.5)
        assert id_bm.size > 0 and np.all((id_bm >= 0) & (id_bm < 180))
        assert np.all(np.diff(sc_bm) <= 0)

        # Verify duck-typed SparseRerankFusion compatibility
        fusion = SparseRerankFusion(loaded_rng, lambda qs: [q for _ in qs])  # type: ignore[arg-type]
        fid, fsc = fusion.rerank("test", [0, 5, 10, 20, 30], top_k=3)
        assert fid.size == 3 and set(fid.tolist()).issubset({0, 5, 10, 20, 30})
        assert np.all(np.diff(fsc) <= 0)

    bad = tmp_path / "bad.fssp"
    bad.write_bytes(b"BADMAGIC" + b"\x00" * 64)
    with pytest.raises(ValueError, match="Invalid sparse index magic"):
        open_sparse_index(bad)


def test_fssp0002_zero_posting_empty_doc_sentinel(tmp_path: Path) -> None:
    """Documents whose postings all fall below `w_min` must preserve exact external docIDs without corrupting gaps."""
    docs: list[list[tuple[int, float]]] = []
    empty_expected = {0, 3, 7, 15, 64, 128, 199}
    # Create surviving anchor docs with distinctive high-weight terms at known external docIDs
    anchors = {1: 50, 2: 51, 8: 52, 65: 53, 198: 54}
    rng = np.random.default_rng(9)
    for d in range(200):
        if d in empty_expected:
            # Every posting strictly below w_min=1.0 -> pruned to 0 postings!
            docs.append([(1, 0.25), (2, 0.99), (10, 0.5)])
        elif d in anchors:
            docs.append([(anchors[d], 3.75), (0, 2.0)])
        else:
            tids = rng.choice(40, size=10, replace=False)
            docs.append([(int(t), float(rng.uniform(0.4, 3.0))) for t in tids])

    for wp in ("transposed_offline", "tiered_range"):
        for order in ("identity", "rgp"):
            p = tmp_path / f"empty_sentinel_{wp}_{order}.fssp"
            st = pack_sparse_v2(
                docs, p, vocab_size=64, w_min=1.0, doc_order=order, wire_plane=wp
            )
            assert st.num_docs == 200
            assert st.empty_doc_count >= len(empty_expected)
            with open_sparse_index(p) as idx:
                assert isinstance(idx, SparseIndexV2)
                assert idx.num_docs == 200
                if idx.doc_id_perm is not None:
                    assert set(idx.doc_id_perm.tolist()) == set(range(200))
                # Every anchor must be retrieved at rank 0 with its exact external docID!
                for ext_did, unique_tid in anchors.items():
                    ids, scs = idx.score([(unique_tid, 2.0)], top_k=5)
                    assert ids.tolist() == [ext_did], f"{wp}/{order}: expected [{ext_did}], got {ids.tolist()}"
                    assert float(scs[0]) > 0.0
                # Pruned empty docs must NEVER appear with positive score
                ids_all, _ = idx.score([(0, 1.0), (1, 1.0), (2, 1.0), (10, 1.0)], top_k=200)
                assert set(ids_all.tolist()).isdisjoint(empty_expected)
                # Explicit fallback_ids still work cleanly on empty docs
                fb_ids, fb_scs = idx.score([(63, 1.0)], top_k=3, fallback_ids=[0, 3, 199])
                assert fb_ids.tolist() == [0, 3, 199]
                np.testing.assert_array_equal(fb_scs, np.zeros(3, dtype=np.float32))


def test_implicit_merge_bpe_synthetic_and_vocab_fold_roundtrip(tmp_path: Path) -> None:
    # Build minimal synthetic monotonic BPE tokenizer.json (testing both nul_delim and vbyte_len!)
    single_bytes = bytes(range(32, 127))  # printable ASCII at IDs 2..96
    merge_start = 2 + len(single_bytes)
    merge_tokens = [b"he", b"ll", b"hell", b"hello", b" w", b"or", b"ld", b" wor", b" world"]
    added = [
        AddedTokenSpec(token_id=0, content="[SPEC]", special=True, normalized=False),
        AddedTokenSpec(token_id=merge_start + len(merge_tokens), content="  ", special=False, normalized=True),
    ]
    vocab_size = merge_start + len(merge_tokens) + 5
    fold = np.arange(vocab_size, dtype=np.uint32)
    fold[ord("H") - 32 + 2] = ord("h") - 32 + 2
    fold[merge_start + 3] = merge_start + 2

    bpe = ImplicitMergeBPE(
        vocab_size=vocab_size,
        single_byte_start_id=2,
        single_bytes=single_bytes,
        merge_start_id=merge_start,
        merge_tokens=merge_tokens,
        added_tokens=added,
        vocab_fold_index=fold,
    )
    p = tmp_path / "synth.bpe"
    bpe.save(p)
    assert p.read_bytes()[:8] == FSBPE_V1_MAGIC

    loaded = ImplicitMergeBPE.open(p)
    assert loaded.encode("[SPEC]hello world  ") == [
        0,
        merge_start + 3,
        merge_start + 8,
        merge_start + len(merge_tokens),
    ]
    assert loaded.vocab_fold_index is not None
    np.testing.assert_array_equal(loaded.vocab_fold_index, fold)

    # Verify vbyte_len fallback when a merge token contains NUL byte
    bpe_nul = ImplicitMergeBPE(
        vocab_size=vocab_size,
        single_byte_start_id=2,
        single_bytes=bytes([0]) + single_bytes[1:],
        merge_start_id=merge_start,
        merge_tokens=[b"\x00a", b"ab"],
        added_tokens=[],
    )
    p_nul = tmp_path / "nul_tok.bpe"
    bpe_nul.save(p_nul, include_vocab_fold=False)
    loaded_nul = ImplicitMergeBPE.open(p_nul)
    assert loaded_nul.merge_tokens == [b"\x00a", b"ab"]

    # Diff-coded vocab_fold_index direct roundtrip
    raw_fold = encode_vocab_fold_diff(fold)
    np.testing.assert_array_equal(decode_vocab_fold_diff(raw_fold), fold)

    # Zero-regex GPT-2 DFA edge cases
    assert gpt2_bytelevel_pretokenize_dfa("don't won't I'm 123  end") == [
        "don", "'t", " won", "'t", " I", "'m", " 123", " ", " end"
    ]

    # Non-monotonic merges in tokenizer.json MUST be rejected
    bad_tok = {
        "added_tokens": [],
        "model": {
            "type": "BPE",
            "vocab": {"a": 2, "b": 3, "c": 4, "ab": 5, "bc": 7},  # gap at 6!
            "merges": [["a", "b"], ["b", "c"]],
        },
    }
    bad_p = tmp_path / "bad_tok.json"
    bad_p.write_text(json.dumps(bad_tok))
    with pytest.raises(ValueError, match="Non-monotonic"):
        ImplicitMergeBPE.from_tokenizer_json(bad_p)


def test_modernbert_implicit_bpe_bit_exact_if_cached(tmp_path: Path) -> None:
    snap_root = Path.home() / ".cache/huggingface/hub/models--Linkup-Platform--linkup-sparseup-embed-v2/snapshots"
    if not snap_root.exists():
        pytest.skip("ModernBERT SPARSEUP-v2 snapshot not cached locally")
    snaps = [p for p in sorted(snap_root.iterdir()) if (p / "tokenizer.json").exists()]
    if not snaps:
        pytest.skip("ModernBERT tokenizer.json not cached locally")
    snap = snaps[0]

    bpe = ImplicitMergeBPE.from_tokenizer_json(snap / "tokenizer.json")
    assert bpe.merge_start_id == 245
    assert bpe.merge_end_id == 50253
    assert len(bpe.merge_tokens) == 50009
    assert bpe.vocab_fold_index is not None and bpe.vocab_fold_index.size == 50370

    out_p = tmp_path / "modernbert.bpe"
    bpe.save(out_p, include_vocab_fold=True)
    reloaded = ImplicitMergeBPE.open(out_p)
    assert reloaded.vocab_fold_index is not None
    np.testing.assert_array_equal(reloaded.vocab_fold_index, bpe.vocab_fold_index)

    # Compare bit-exact vs HuggingFace `tokenizers` if installed in dev venv
    try:
        from tokenizers import Tokenizer
    except ImportError:
        pytest.skip("tokenizers not installed in standalone env")
    hf = Tokenizer.from_file(str(snap / "tokenizer.json"))
    samples = [
        "What is considered a business expense on a business trip?",
        "café naïve résumé €100 don't won't I'm you're she'll",
        "   multiple   spaces  |||IP_ADDRESS||| [Q] 401(k) IRA-2026",
        "apple\n\nbanana\t\tcherry 😀🚀",
        "a\n\n\x1cb",
        "a\t\t\x1cb",
        "a\r\n\x1cb",
    ]
    for s in samples:
        assert reloaded.encode(s, add_special_tokens=False) == hf.encode(s, add_special_tokens=False).ids
        assert reloaded.encode(s, add_special_tokens=True) == hf.encode(s, add_special_tokens=True).ids


def test_sparseup_doc_and_safe_qe_lut_max_guards(tmp_path: Path) -> None:
    # 1. `agg="sum"` MUST be rejected!
    term_df = np.array([10, 50, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 800, 5], dtype=np.uint32)
    with pytest.raises(ValueError, match="agg='max'"):
        StaticLutExpander.from_mapping(
            {1: [(2, 1.0)]}, vocab_size=16, num_docs=1000, term_df=term_df, agg="sum"
        )
    # 2. Invalid SAFE-QE thresholds MUST be rejected!
    with pytest.raises(ValueError, match="max_df_ratio"):
        StaticLutExpander.from_mapping(
            {}, vocab_size=16, num_docs=1000, term_df=term_df, max_df_ratio=0.10
        )
    with pytest.raises(ValueError, match="max_exp_terms"):
        StaticLutExpander.from_mapping(
            {}, vocab_size=16, num_docs=1000, term_df=term_df, max_exp_terms=12
        )
    with pytest.raises(ValueError, match="w_orig"):
        StaticLutExpander.from_mapping(
            {}, vocab_size=16, num_docs=1000, term_df=term_df, w_orig=0.40
        )

    # 3. Verify ALL 5 SAFE-QE guards on query expansion
    # term 13 has df == 0 (ungrounded!), term 14 has df == 800 / 1000 = 0.80 > 0.05 (high-DF stopword!)
    # terms 2..12 (11 valid terms) exceed max_exp_terms=8 breadth cap!
    # Both query terms 0 and 1 map to term 2 with weights 0.5 and 0.9 -> `max` agg must produce <= 0.9 (not 1.4!)
    exp_map = {
        0: [(2, 0.5), (13, 2.0), (14, 2.0), (3, 0.8), (4, 0.7), (5, 0.6), (6, 0.5), (7, 0.4), (8, 0.3), (9, 0.2), (10, 0.1), (11, 0.05)],
        1: [(2, 0.9), (12, 0.85)],
    }
    lut = StaticLutExpander.from_mapping(
        exp_map,
        vocab_size=16,
        num_docs=1000,
        term_df=term_df,
        agg="max",
        max_df_ratio=0.05,
        max_exp_terms=8,
        w_orig=0.70,
    )

    # Save/open roundtrip
    lut_p = tmp_path / "lut.fslut"
    lut.save(lut_p)
    lut_loaded = StaticLutExpander.open(lut_p)

    base = [(0, 1.0), (1, 1.0)]
    out = dict(lut_loaded.expand("capital gains dividend yield", base))
    # Ungrounded (13) and high-DF (14) MUST be excluded
    assert 13 not in out
    assert 14 not in out
    # Original terms preserved
    assert 0 in out and 1 in out
    # Breadth cap: at most 8 expansion terms added
    exp_keys = set(out.keys()) - {0, 1}
    assert len(exp_keys) <= 8
    # Original weight floor w_orig >= 0.70 strictly respected
    orig_mass = out[0] + out[1]
    total_mass = sum(out.values())
    assert orig_mass / total_mass >= 0.70 - 1e-6

    # Verify `max` aggregation (NOT `sum`) by checking a single high-weight shared expansion with w_orig=0.60
    lut_agg = StaticLutExpander.from_mapping(
        {0: [(2, 0.4)], 1: [(2, 0.4)]},
        vocab_size=16,
        num_docs=1000,
        term_df=term_df,
        w_orig=0.60,
    )
    out_agg = dict(lut_agg.expand("bond yield", [(0, 1.0), (1, 1.0)]))
    # Under max: weight of term 2 is ~0.4 (NOT 0.8 from sum!)
    assert abs(out_agg[2] - 0.4) < 0.02

    # 4. Exact numeric / code / ID pass-through sentinel MUST bypass expansion completely!
    for id_q in (
        "1040",
        "401(k)",
        "IRA-2026",
        "RFC-9110",
        "FS-U9VA",
        "0xdeadbeef",
        "snake_case_symbol",
        "vpack::osq_4b",
        "550e8400-e29b-41d4-a716-446655440000",
        "123-45-6789",
    ):
        assert is_exact_identifier_query(id_q), f"Expected identifier sentinel True for {id_q!r}"
        passed = lut_loaded.expand(id_q, base)
        assert passed == base, f"Identifier query {id_q!r} must NOT be expanded!"

    assert not is_exact_identifier_query("how do municipal bonds work")
    assert lut_loaded.expand("", base) == base

    # 5. SparseUpDocEncoder smoke test (stop-filtering + fail-open)
    single_bytes = bytes(range(32, 127))
    ms = 2 + len(single_bytes)
    # Complete reachable BPE merge chains for " the", " bond", " yield", "!!"
    m_toks = [
        b" t", b" th", b" the",
        b" b", b" bo", b" bon", b" bond",
        b" y", b" yi", b" yie", b" yiel", b" yield",
        b"!!",
    ]
    tid_the = ms + 2
    tid_bond = ms + 6
    tid_yield = ms + 11
    bpe = ImplicitMergeBPE(
        vocab_size=ms + len(m_toks) + 2,
        single_byte_start_id=2,
        single_bytes=single_bytes,
        merge_start_id=ms,
        merge_tokens=m_toks,
        added_tokens=[],
    )
    sp_idx = build_sparse_index(
        [[(tid_the, 1.5), (tid_bond, 2.5), (tid_yield, 3.0)]], vocab_size=ms + len(m_toks) + 2
    )
    doc_enc = SparseUpDocEncoder.from_sparse_index(bpe, sp_idx)
    q_terms = dict(doc_enc.encode_query("the bond yield!!"))
    assert tid_bond in q_terms and tid_yield in q_terms
    assert tid_the not in q_terms  # " the" filtered as stopword when content tokens exist!
    # Fail-open when query has ONLY stopwords
    q_stop_only = dict(doc_enc.encode_query("the"))
    assert tid_the in q_stop_only


def _mut_fssp_header(src: Path, dst: Path, fn) -> Path:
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


def test_fssp0002_container_safety_symlinks_block_size_corrupt_and_no_fd_leak(tmp_path: Path) -> None:
    docs = _make_sparse_docs(num_docs=32, vocab_size=32, seed=7)
    idx_v1 = build_sparse_index(docs, vocab_size=32)
    p_v1 = idx_v1.save(tmp_path / "v1.fssp")
    p_v2 = tmp_path / "v2.fssp"

    # P1-2: block_size must be even in [16, 128]
    for bad_bs in (0, 8, 15, 17, 129, 256, True):
        with pytest.raises(ValueError, match="block_size"):
            pack_sparse_v2_from_index(idx_v1, p_v2, block_size=bad_bs)  # type: ignore[arg-type]

    # P2-2: explicit non-identity doc_id_perm with doc_order='identity' -> 'custom', chmod 0o644
    perm = np.arange(32, dtype=np.uint32)[::-1]
    st = pack_sparse_v2_from_index(
        idx_v1, p_v2, w_min=1.0, doc_order="identity", doc_id_perm=perm, wire_plane="tiered_range"
    )
    assert st.doc_order == "custom"
    assert (p_v2.stat().st_mode & 0o777) == 0o644

    # P1-1: symlinks & non-regular files rejected on open_sparse_index, SparseInvertedIndex, SparseIndexV2
    sym_v1 = tmp_path / "sym_v1.fssp"
    sym_v1.symlink_to(p_v1)
    sym_v2 = tmp_path / "sym_v2.fssp"
    sym_v2.symlink_to(p_v2)
    for opener, target in (
        (open_sparse_index, sym_v1),
        (open_sparse_index, sym_v2),
        (SparseInvertedIndex.open, sym_v1),
        (SparseIndexV2.open, sym_v2),
        (open_sparse_index, tmp_path),
        (SparseInvertedIndex.open, tmp_path),
        (SparseIndexV2.open, tmp_path),
    ):
        with pytest.raises(ValueError):
            opener(target)

    with SparseIndexV2.open(p_v2) as idx2:
        assert idx2.doc_order == "custom"
        # P2-2: term_byte_ranges validates tid range
        with pytest.raises(IndexError):
            idx2.term_byte_ranges(-1)
        with pytest.raises(IndexError):
            idx2.term_byte_ranges(idx2.vocab_size)
        with pytest.raises(ValueError):
            idx2.term_byte_ranges(True)  # type: ignore[arg-type]

    # P1-1: corrupt headers & missing sections raise ValueError (not KeyError)
    bad_cases = [
        _mut_fssp_header(p_v2, tmp_path / "ver.fssp", lambda h: h.__setitem__("schemaVersion", "9")),
        _mut_fssp_header(p_v2, tmp_path / "wp.fssp", lambda h: h.__setitem__("wirePlane", "bogus")),
        _mut_fssp_header(p_v2, tmp_path / "miss.fssp", lambda h: h["sections"].pop("postings_val")),
        _mut_fssp_header(p_v2, tmp_path / "nnz.fssp", lambda h: h.__setitem__("nnz", h["nnz"] + 1)),
        _mut_fssp_header(p_v2, tmp_path / "bool.fssp", lambda h: h.__setitem__("numDocs", True)),
    ]
    for bp in bad_cases:
        with pytest.raises(ValueError):
            SparseIndexV2.open(bp, mmap=True)

    # Corrupt doc_id_perm in file + verify zero fd leak on repeated mmap open failures
    _, hdr, _ = read_sectioned_container_header(p_v2, expected_magic=FSSP_V2_MAGIC)
    pm = hdr["sections"]["doc_id_perm_u32"]
    raw_bad = bytearray(p_v2.read_bytes())
    raw_bad[pm["offset"] : pm["offset"] + pm["nbytes"]] = np.zeros(32, dtype="<u4").tobytes()
    p_corrupt = tmp_path / "corrupt_perm.fssp"
    p_corrupt.write_bytes(bytes(raw_bad))

    fd_dir = Path("/dev/fd")
    before_fds = len(list(fd_dir.iterdir())) if fd_dir.exists() else 0
    for _ in range(16):
        with pytest.raises(ValueError, match="bijection"):
            SparseIndexV2.open(p_corrupt, mmap=True)
    if fd_dir.exists():
        assert len(list(fd_dir.iterdir())) <= before_fds + 1


def test_p1_p2_identifier_sentinel_lut_bounds_and_whitespace_dfa(tmp_path: Path) -> None:
    # P1-3: standalone punctuation must NOT shift zip alignment in is_exact_identifier_query
    assert is_exact_identifier_query("... 1040 hello") is False
    assert is_exact_identifier_query("( 401(k) ) hello") is False
    assert is_exact_identifier_query("... 401(k)") is True
    assert is_exact_identifier_query("( 401(k) )") is True

    # P1-4: out-of-range tid filtered in from_mapping and rejected in __init__ / save()
    term_df = np.array([10, 10, 5, 5, 5, 5], dtype=np.uint32)
    lut = StaticLutExpander.from_mapping(
        {0: [(-1, 1.0), (6, 1.0), (70000, 1.0), (2, 0.9), (3, 0.85)]},
        vocab_size=6,
        num_docs=1000,
        term_df=term_df,
        w_orig=0.60,
    )
    assert lut.lut_tids.tolist() == [2, 3]

    with pytest.raises(ValueError, match="out-of-range"):
        StaticLutExpander(
            vocab_size=6,
            num_docs=1000,
            term_df=term_df,
            lut_offsets=np.array([0, 1, 1, 1, 1, 1, 1], dtype=np.uint32),
            lut_tids=np.array([65537], dtype=np.uint32),
            lut_weights_u8=np.array([100], dtype=np.uint8),
            weight_scale=0.01,
        )
    with pytest.raises(ValueError, match="out-of-range"):
        StaticLutExpander(
            vocab_size=6,
            num_docs=1000,
            term_df=term_df,
            lut_offsets=np.array([0, 1, 1, 1, 1, 1, 1], dtype=np.uint32),
            lut_tids=np.array([-1], dtype=np.int64),
            lut_weights_u8=np.array([100], dtype=np.uint8),
            weight_scale=0.01,
        )

    # Save must also refuse mutated out-of-range tid (preventing uint16 wraparound)
    lut.lut_tids[0] = 65538
    with pytest.raises(ValueError, match="out-of-range"):
        lut.save(tmp_path / "bad_lut.fslut")

    # P1-4: expansion must NEVER evict original query terms even when max_terms is tight
    lut_ok = StaticLutExpander.from_mapping(
        {0: [(2, 5.0), (3, 4.0), (4, 3.0)]},
        vocab_size=6,
        num_docs=1000,
        term_df=term_df,
        w_orig=0.60,
    )
    orig = [(0, 0.2), (1, 0.1)]
    expanded_tight = dict(lut_ok.expand("bond yield", orig, max_terms=3))
    assert 0 in expanded_tight and 1 in expanded_tight
    assert len(expanded_tight) == 3
    assert set(expanded_tight.keys()) == {0, 1, 2}
    expanded_exact = dict(lut_ok.expand("bond yield", orig, max_terms=2))
    assert set(expanded_exact.keys()) == {0, 1}

    # P2-2: num_docs == 0 sets max_df_abs = 0.0 -> admits zero expansions
    lut_empty = StaticLutExpander.from_mapping(
        {0: [(2, 1.0)]}, vocab_size=6, num_docs=0, term_df=term_df
    )
    assert lut_empty.expand("bond yield", [(0, 1.0)]) == [(0, 1.0)]

    # P2-1: Unicode White_Space exact parity excluding 0x1C..0x1F (Rust regex `\s`)
    assert gpt2_bytelevel_pretokenize_dfa("a\n\n\x1cb") == ["a", "\n", "\n", "\x1c", "b"]
    assert gpt2_bytelevel_pretokenize_dfa("a\t\t\x1cb") == ["a", "\t", "\t", "\x1c", "b"]
    assert gpt2_bytelevel_pretokenize_dfa("a\r\n\x1cb") == ["a", "\r", "\n", "\x1c", "b"]

    # P2-2: ImplicitMergeBPE.from_tokenizer_json handles `unk_token_id: null` in config.json
    tok_json = {
        "added_tokens": [],
        "model": {
            "type": "BPE",
            "vocab": {"a": 2, "b": 3, "ab": 4},
            "merges": [["a", "b"]],
        },
    }
    cfg_json = {
        "vocab_size": 10,
        "cls_token_id": 5,
        "sep_token_id": 6,
        "pad_token_id": 7,
        "unk_token_id": None,
        "query_prefix": None,
    }
    tok_p = tmp_path / "tokenizer.json"
    cfg_p = tmp_path / "config.json"
    tok_p.write_text(json.dumps(tok_json), encoding="utf-8")
    cfg_p.write_text(json.dumps(cfg_json), encoding="utf-8")
    bpe = ImplicitMergeBPE.from_tokenizer_json(tok_p, config_json_path=cfg_p)
    assert bpe.unk_token_id == 50280
    assert bpe.query_prefix == "[Q]"

    # Symlink rejection on FSBPE001 and FSLUT001
    bpe_p = bpe.save(tmp_path / "ok.bpe")
    bpe_sym = tmp_path / "sym.bpe"
    bpe_sym.symlink_to(bpe_p)
    with pytest.raises(ValueError, match="symlink"):
        ImplicitMergeBPE.open(bpe_sym)
    lut_p = lut_ok.save(tmp_path / "ok.fslut")
    lut_sym = tmp_path / "sym.fslut"
    lut_sym.symlink_to(lut_p)
    with pytest.raises(ValueError, match="symlink"):
        StaticLutExpander.open(lut_sym)


def test_sparse_v2_zero_heavy_imports() -> None:
    code = (
        "import sys\n"
        "for b in ('mlx', 'fast_shared', 'tokenizers', 'zstandard', 'brotli', 'torch', 'safetensors'):\n"
        "    sys.modules[b] = None\n"
        "import fast_search.sparse_v2 as sv2\n"
        "assert sv2.FSSP_V2_MAGIC == b'FSSP0002'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
