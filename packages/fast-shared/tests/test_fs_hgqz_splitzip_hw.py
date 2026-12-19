"""fs-hgqz SplitZip-Top15-Sentinel: Metal pack/unpack parity with the NumPy oracle, admission gate, payload walkers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import splitzip as sz
from fast_shared.prefix_tree import PrefixTree, payload_nbytes
from fast_shared.sparse_kv import SparsePrefixPagesChunk
import splitzip_cases as cases

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")


def _gpu_pack(flat_u16: np.ndarray, cap: int):
    outs = sz.sz_pack(mx.array(flat_u16), mx.array(cases.DICT15), cap)
    mx.eval(*outs)
    pages = flat_u16.size // sz.PAGE_ELEMS
    lo32, nib16, esc, n_esc = outs
    host = (
        np.asarray(lo32).view(np.uint8).reshape(pages, sz.PAGE_ELEMS),
        np.asarray(nib16).view(np.uint8).reshape(pages, sz.PAGE_ELEMS // 2),
        np.asarray(esc).reshape(pages, cap),
        np.asarray(n_esc),
    )
    return host, outs


def _gpu_unpack(outs, meta: np.ndarray, raw_idx: np.ndarray, flat_u16: np.ndarray, cap: int) -> np.ndarray:
    pages = flat_u16.reshape(-1, sz.PAGE_ELEMS)
    raw64 = mx.array(np.ascontiguousarray(pages[raw_idx]).view(np.uint64).reshape(-1)) if raw_idx.size else None
    lo32, nib16, esc, _ = outs
    out = sz.sz_unpack(lo32, nib16, esc, mx.array(meta), mx.array(cases.DICT15), raw64, cap)
    mx.eval(out)
    return np.asarray(out)


@pytest.mark.parametrize("cap", sz.ESC_CAPS)
def test_gpu_matches_oracle_buffer_for_buffer_over_escape_matrix(cap: int) -> None:
    names, counts, pages = zip(*cases.escape_matrix(), strict=True)
    flat = np.concatenate(pages)
    host, outs = _gpu_pack(flat, cap)
    ref = sz.pack_ref(flat, cases.DICT15, cap)
    for label, got, want in zip(("lo", "nib", "esc", "n_esc"), host, ref, strict=True):
        assert np.array_equal(got, want), f"{label}: Metal pack differs from the oracle"
    assert [int(n) for n in host[3]] == list(counts), "kernel escape count must equal the constructed count"
    meta, raw_idx = sz.finalize_meta(host[3], cap)
    assert set(np.flatnonzero(np.array(counts) > cap)) == set(raw_idx.tolist())
    out = _gpu_unpack(outs, meta, raw_idx, flat, cap)
    bad = [names[i] for i in range(len(names)) if not np.array_equal(out.reshape(len(names), -1)[i], pages[i])]
    assert not bad, f"0.0 ULP round trip failed for {bad[:5]}"


def test_nc1_gpu_u8_narrowing_mutant_corrupts_exactly_the_wrapped_pages() -> None:
    cap = 64
    _, counts, pages = zip(*cases.escape_matrix(), strict=True)
    flat = np.concatenate(pages)
    host, outs = _gpu_pack(flat, cap)
    meta_bad, raw_bad = cases.finalize_narrow_u8_first(host[3], cap)
    out = _gpu_unpack(outs, meta_bad, raw_bad, flat, cap).reshape(len(counts), -1)
    n = np.array(counts)
    expect_bad = (n > cap) & ((n & 0xFF) <= cap)  # u8 wrap hides the overflow (256, 512, 1024 -> 0)
    got_bad = np.array([not np.array_equal(out[i], pages[i]) for i in range(len(counts))])
    assert expect_bad.any(), "matrix must contain wrapping counts"
    assert np.array_equal(got_bad, expect_bad), "mutant must corrupt exactly the pages whose count wraps"


@pytest.mark.parametrize("cap", sz.ESC_CAPS)
def test_nc2_gpu_every_bf16_pattern_through_sentinel_and_raw_paths(cap: int) -> None:
    for flat in (cases.exhaustive_escape_pages(per_page=cap), cases.exhaustive_dense_and_raw_pages()):
        host, outs = _gpu_pack(flat, cap)
        meta, raw_idx = sz.finalize_meta(host[3], cap)
        assert np.array_equal(_gpu_unpack(outs, meta, raw_idx, flat, cap), flat)
    assert raw_idx.size == 4 and (meta & sz.RAW_BIT).all()


def _bf16(u16: np.ndarray, shape: tuple[int, ...]) -> mx.array:
    return mx.array(u16).view(mx.bfloat16).reshape(shape)


def _bits(a: mx.array) -> np.ndarray:
    return np.asarray(mx.contiguous(a).reshape(-1).view(mx.uint16))


def test_codec_round_trip_shrink_and_non_contiguous_input() -> None:
    mx.random.seed(1)
    kv = mx.random.normal((256, 4, 256)).astype(mx.bfloat16)  # [T, H, D] slice layout, 512 KiB
    arr = mx.transpose(kv, (1, 0, 2))  # non-contiguous [H, T, D]
    codec = sz.SplitZipCodec()
    (z,) = codec.compress([("k0", arr)])
    assert z is not None and z.esc_cap == 64 and z.raw64 is None
    slot = sz.PAGE_ELEMS + sz.PAGE_ELEMS // 2 + 4 * z.esc_cap + 4
    assert z.nbytes == z.pages * slot + 15
    assert arr.nbytes / z.nbytes >= 1.319
    got = z.hydrate()
    assert got.shape == arr.shape and got.dtype == mx.bfloat16
    assert np.array_equal(_bits(got), _bits(arr))


def test_codec_odd_tail_and_raw_page_round_trip() -> None:
    rng = np.random.default_rng(21)
    base = np.concatenate([cases.page_with_escapes(rng, np.arange(0)) for _ in range(40)])
    base[:sz.PAGE_ELEMS] = cases.page_with_escapes(rng, np.arange(300))  # page 0 overflows -> RAW backing
    flat = np.concatenate([base, cases.normal_page(rng)[:101]])  # + 101-element odd tail
    arr = _bf16(flat, (flat.size,))
    codec = sz.SplitZipCodec(min_shrink=1.0)  # isolate round-trip from the shrink gate: one RAW page in 40 is ~1.28x
    (z,) = codec.compress([("k", arr)])
    assert z is not None and z.raw64 is not None and z.tail is not None and z.pages == 40
    assert codec.stats["raw_pages"] == 1
    assert np.array_equal(_bits(z.hydrate()), flat)


def test_nc3_low_coverage_slab_is_rejected_with_zero_bloat() -> None:
    rng = np.random.default_rng(9)
    pages = [cases.page_with_escapes(rng, rng.choice(sz.PAGE_ELEMS, 246, replace=False)) for _ in range(32)]  # 1.5%
    flat = np.concatenate(pages)
    dict15, cov = sz.build_codebook(flat)
    assert 0.984 <= cov <= 0.986, f"constructed slab must sit at ~98.5% coverage, got {cov:.4f}"
    host, outs = _gpu_pack(flat, 96)
    assert host[3].mean() > 96 and (host[3] > 96).all(), "mu ~ 245.8 >> C=96: every page would be RAW without the gate"
    arr = _bf16(flat, (32, 64, 256))
    codec = sz.SplitZipCodec()
    (z,) = codec.compress([("k", arr)])
    assert z is None and codec.stats["arrays_rejected_cov"] == 1 and codec.stats["bytes_out"] == 0


def test_stale_cached_codebook_is_rebuilt_once_then_accepted() -> None:
    rng = np.random.default_rng(13)
    a = np.concatenate([cases.normal_page(rng) for _ in range(32)])
    b = (a + (30 << 7)).astype(np.uint16)  # exponents shifted far outside the cached codebook
    codec = sz.SplitZipCodec()
    za, zb = (codec.compress([("k", _bf16(x, (32, 64, 256)))])[0] for x in (a, b))
    assert za is not None and zb is not None
    assert np.array_equal(_bits(za.hydrate()), a) and np.array_equal(_bits(zb.hydrate()), b)
    assert not np.array_equal(np.asarray(za.dict15), np.asarray(zb.dict15)), "codebook must have been rebuilt"


def test_shrink_gate_reports_shrink_rejection() -> None:
    rng = np.random.default_rng(2)
    flat = np.concatenate([cases.normal_page(rng) for _ in range(32)])
    codec = sz.SplitZipCodec(min_shrink=1.40)
    assert codec.compress([("k", _bf16(flat, (32, 64, 256)))]) == [None]
    assert codec.stats["arrays_rejected_shrink"] == 1


def test_nc4_payload_walkers_touch_only_large_bf16_leaves() -> None:
    rng = np.random.default_rng(4)
    big_k = _bf16(np.concatenate([cases.normal_page(rng) for _ in range(32)]), (32, 64, 256))  # 1 MiB
    big_v = _bf16(np.concatenate([cases.normal_page(rng) for _ in range(32)]), (32, 64, 256))
    small = mx.ones((8, 64), dtype=mx.bfloat16)
    quant = (mx.zeros((4096, 128), dtype=mx.uint32), mx.ones((4096, 4), dtype=mx.bfloat16))  # q4_quarot-style tuple
    sparse = SparsePrefixPagesChunk(SimpleNamespace(page_size_bytes=4096), n_tokens=256, layer_pages={0: ((1, 2), (3,))})
    payload = (({"k": big_k, "v": big_v}, [small, quant]), sparse, b"raw-bytes")
    comp = sz.compress_payload(payload, sz.SplitZipCodec())
    assert isinstance(comp[0][0]["k"], sz.SplitZipArray) and isinstance(comp[0][0]["v"], sz.SplitZipArray)
    assert comp[0][1][0] is small and comp[0][1][1] is quant, "small BF16 and quantized tuples must stay untouched"
    assert comp[1] is sparse and getattr(comp[1], "_is_ephemeral_gpu_pages", False) is True, "sparse chunk bypassed"
    assert comp[2] is payload[2]
    assert payload_nbytes(comp) < payload_nbytes(payload), "compressed payload must be smaller by exact accounting"
    back = sz.hydrate_payload(comp)
    assert np.array_equal(_bits(back[0][0]["k"]), _bits(big_k)) and np.array_equal(_bits(back[0][0]["v"]), _bits(big_v))
    assert back[1] is sparse and back[0][1][0] is small
    assert not getattr(comp[0][0]["k"], "_is_ephemeral_gpu_pages", True)


# --- PrefixTree end to end (real Metal codec) -----------------------------------------------------------------------

_CT = 256  # PrefixTree chunk_tokens; one [4 heads, 256 tokens, 256 dim] BF16 array is exactly 512 KiB = 16 pages


def _kv_chunk(seed: int) -> tuple[tuple[mx.array, mx.array], ...]:
    """Two layers of (K, V), each a 512 KiB BF16 array, like `extract_chunk_payload` output."""
    mx.random.seed(seed)
    layers = tuple(
        (mx.random.normal((4, _CT, 256)).astype(mx.bfloat16), mx.random.normal((4, _CT, 256)).astype(mx.bfloat16))
        for _ in range(2)
    )
    mx.eval([a for kv in layers for a in kv])
    return layers


def _chain(tree: PrefixTree, chunks: list, toks: list[int]) -> list[str]:
    keys: list[str] = []
    parent = None
    for d, chunk in enumerate(chunks, 1):
        parent = tree.insert(parent=parent, tokens=toks[(d - 1) * _CT : d * _CT], depth=d, chunk=chunk)
        assert parent is not None, f"insert depth {d} failed"
        keys.append(parent)
    return keys


def _assert_chunks_bit_exact(got: tuple, want: list) -> None:
    assert len(got) == len(want)
    for g_chunk, w_chunk in zip(got, want, strict=True):
        for g_kv, w_kv in zip(g_chunk, w_chunk, strict=True):
            for g, w in zip(g_kv, w_kv, strict=True):
                assert np.array_equal(_bits(g), _bits(w))


def test_tree_l1_codec_shrinks_bytes_held_and_match_is_bit_exact() -> None:
    toks = list(range(4 * _CT))
    chunks = [_kv_chunk(i) for i in range(4)]
    off = PrefixTree(chunk_tokens=_CT, byte_budget=1 << 30)
    on = PrefixTree(chunk_tokens=_CT, byte_budget=1 << 30, l1_bf16_codec="splitzip")
    _chain(off, chunks, toks)
    _chain(on, chunks, toks)
    held_off, held_on = off.stats()["bytes_held"], on.stats()["bytes_held"]
    assert held_off == 4 * 4 * 512 * 1024
    assert held_off / held_on >= 1.30, f"net L1 shrink {held_off / held_on:.4f}x"
    assert on.stats()["l1_splitzip_arrays_compressed"] == 16 and on.stats()["l1_splitzip_arrays_rejected_cov"] == 0
    m = on.match(toks + [0], needs_snapshot=False)
    _assert_chunks_bit_exact(m.chunks, chunks)


def test_tree_spill_hydrates_before_the_disk_write_and_a_cold_tree_reads_exact(tmp_path) -> None:
    from fast_shared.prefix_disk import PrefixDiskStore

    toks = list(range(4 * _CT))
    chunks = [_kv_chunk(10 + i) for i in range(4)]
    store = PrefixDiskStore(tmp_path / "pfx", min_disk_tokens=1024, pin_session=True)
    try:
        warm = PrefixTree(chunk_tokens=_CT, byte_budget=1 << 30, disk_store=store, l1_bf16_codec="splitzip")
        keys = _chain(warm, chunks, toks)
        assert warm.stats()["l1_splitzip_arrays_compressed"] == 16
        assert warm.flush_to_disk() == 1, "the compressed chain must spill (not be skipped as an opaque wrapper)"
        disk_meta = store.peek(keys[-1])
        assert disk_meta is not None
        assert disk_meta.payload_bytes == 4 * 4 * 512 * 1024, "disk payload_bytes must record hydrated raw bytes"
        cold = PrefixTree(chunk_tokens=_CT, byte_budget=1 << 30, disk_store=store)  # codec off, empty RAM
        m = cold.match(toks + [0], needs_snapshot=False)
        assert m.reused_tokens == 4 * _CT and m.disk_tokens > 0, "the chain must come back from the SSD tier"
        _assert_chunks_bit_exact(m.chunks, chunks)
    finally:
        store.close()


def test_nc4_tree_keeps_sparse_chunks_opaque_and_still_spills_the_compressed_node(tmp_path) -> None:
    from fast_shared.prefix_disk import PrefixDiskStore

    sparse = SparsePrefixPagesChunk(SimpleNamespace(page_size_bytes=4096), n_tokens=_CT, layer_pages={0: ((1,), (2,))})
    store = PrefixDiskStore(tmp_path / "pfx", min_disk_tokens=1024, pin_session=True)
    try:
        tree = PrefixTree(chunk_tokens=_CT, byte_budget=1 << 30, disk_store=store, l1_bf16_codec="splitzip")
        k_sparse = tree.insert(parent=None, tokens=list(range(_CT)), depth=1, chunk=sparse)
        assert k_sparse is not None and tree._nodes[k_sparse].chunk is sparse, "ephemeral GPU pages bypass the codec"
        assert tree.stats()["l1_splitzip_arrays_seen"] == 0
        assert tree.flush_to_disk() == 0, "an ephemeral sparse-page chain is never serialised"
        toks = list(range(1000, 1000 + 4 * _CT))
        chunks = [_kv_chunk(30 + i) for i in range(4)]
        _chain(tree, chunks, toks)
        assert tree.flush_to_disk() == 1
        _assert_chunks_bit_exact(tree.match(toks + [0], needs_snapshot=False).chunks, chunks)
    finally:
        store.close()


def test_raw_page_and_odd_tail_do_not_retain_uncompressed_metal_buffer() -> None:
    """P0 regression: `raw64` gather and odd `tail` must detach from `x_u16` so Metal active memory matches `z.nbytes`."""
    rng = np.random.default_rng(99)
    n_pages = 256  # 8 MiB uncompressed

    # 1. One RAW overflow page
    flat_raw = np.concatenate([cases.normal_page(rng) for _ in range(n_pages)])
    flat_raw[: sz.PAGE_ELEMS] = cases.page_with_escapes(rng, np.arange(300))
    # 2. Odd tail (101 elements)
    flat_tail = np.concatenate([cases.normal_page(rng) for _ in range(n_pages)] + [cases.normal_page(rng)[:101]])

    for label, flat in (("raw_page", flat_raw), ("odd_tail", flat_tail)):
        gc.collect()
        mx.clear_cache()
        base_mem = mx.get_active_memory()
        arr = _bf16(flat, (flat.size,))
        mx.eval(arr)
        arr_bytes = int(arr.nbytes)
        (z,) = sz.SplitZipCodec(min_shrink=1.0).compress([(label, arr)])
        assert z is not None
        del arr
        gc.collect()
        mx.clear_cache()
        held_mem = mx.get_active_memory() - base_mem
        assert held_mem <= z.nbytes + 16384, (
            f"{label}: leaked uncompressed buffer (active={held_mem}, z.nbytes={z.nbytes}, raw={arr_bytes})"
        )
        assert np.array_equal(_bits(z.hydrate()), flat)
        z.release()
        del z
        gc.collect()
        mx.clear_cache()


def test_rejected_outlier_does_not_poison_cached_codebook_and_validates_inputs() -> None:
    rng = np.random.default_rng(123)
    good = np.concatenate([cases.normal_page(rng) for _ in range(32)])
    bad = np.concatenate([cases.page_with_escapes(rng, rng.choice(sz.PAGE_ELEMS, 246, replace=False)) for _ in range(32)])
    codec = sz.SplitZipCodec()
    (z1,) = codec.compress([("k", _bf16(good, (32, 64, 256)))])
    assert z1 is not None
    book_before = codec._books["k"][0].copy()
    (z_bad,) = codec.compress([("k", _bf16(bad, (32, 64, 256)))])
    assert z_bad is None and codec.stats["arrays_rejected_cov"] == 1
    assert np.array_equal(codec._books["k"][0], book_before), "rejected outlier must not overwrite cached codebook"
    assert codec.compress([]) == []
    with pytest.raises(ValueError, match="bfloat16"):
        codec.compress([("k", mx.zeros((sz.PAGE_ELEMS,), dtype=mx.float32))])
    with pytest.raises(ValueError, match="elements"):
        codec.compress([("k", mx.zeros((1024,), dtype=mx.bfloat16))])
    z1.release()
    with pytest.raises(RuntimeError, match="released"):
        z1.hydrate()


def test_codec_concurrent_compress_is_thread_safe() -> None:
    codec = sz.SplitZipCodec()
    arrs = [_kv_chunk(50 + i)[0][0] for i in range(4)]

    def _work(idx: int) -> bool:
        (z,) = codec.compress([(f"layer_{idx}", arrs[idx])])
        assert z is not None
        return bool(np.array_equal(_bits(z.hydrate()), _bits(arrs[idx])))

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_work, range(4)))
    assert all(results)
    snap = codec.stats_snapshot()
    assert snap["arrays_seen"] == 4 and snap["arrays_compressed"] == 4


def test_shrink_retry_recovers_from_c64_to_c96_and_persists_cap() -> None:
    """A 512 KiB slab (16 pages) with one 70-escape page overflows C=64 (1 RAW page -> ~1.22x < 1.30x),
    retries at C=96 (0 RAW pages -> 1.3126x >= 1.30x), succeeds bit-exact, and persists C=96 in `_books`."""
    rng = np.random.default_rng(707)
    pages = [cases.normal_page(rng) for _ in range(16)]
    pages[3] = cases.page_with_escapes(rng, np.sort(rng.choice(sz.PAGE_ELEMS, 70, replace=False)))
    flat = np.concatenate(pages)
    # 70 / (16 * 16384) = 0.000267 -> cov = 0.99973 -> mu = 4.375 <= 24 -> initial pick is C=64!
    _, cov = sz.build_codebook(flat)
    assert sz.choose_esc_cap(cov) == 64
    arr = _bf16(flat, (4, 256, 256))
    codec = sz.SplitZipCodec()
    (z,) = codec.compress([("retry_layer", arr)])
    assert z is not None and z.esc_cap == 96 and z.raw64 is None
    assert codec._books["retry_layer"][1] == 96, "wider C=96 cap must be persisted for subsequent chunks"
    assert codec.stats["arrays_compressed"] == 1 and codec.stats["arrays_rejected_shrink"] == 0
    assert np.array_equal(_bits(z.hydrate()), flat)


def test_odd_offset_slice_round_trip_on_gpu() -> None:
    """Odd 2-byte-offset BF16 / uint16 slices must pack and hydrate bit-exact via Metal."""
    rng = np.random.default_rng(808)
    raw = np.concatenate(
        [np.array([0x3F80], dtype=np.uint16)]
        + [cases.normal_page(rng) for _ in range(16)]
        + [np.array([0x4000], dtype=np.uint16)]
    )
    want = raw[1 : 1 + 16 * sz.PAGE_ELEMS]
    big_bf16 = mx.array(raw).view(mx.bfloat16)
    mx.eval(big_bf16)
    (z,) = sz.SplitZipCodec().compress([("odd_off", big_bf16[1 : 1 + 16 * sz.PAGE_ELEMS])])
    assert z is not None and np.array_equal(_bits(z.hydrate()), want)

    big_u16 = mx.array(raw)
    mx.eval(big_u16)
    outs = sz.sz_pack(big_u16[1 : 1 + 16 * sz.PAGE_ELEMS], mx.array(cases.DICT15), 64)
    mx.eval(*outs)
    meta, raw_idx = sz.finalize_meta(np.asarray(outs[3]), 64)
    assert raw_idx.size == 0
    out = sz.sz_unpack(outs[0], outs[1], outs[2], mx.array(meta), mx.array(cases.DICT15), None, 64)
    mx.eval(out)
    assert np.array_equal(np.asarray(out), want)


def test_tree_hybrid_disk_ancestor_plus_splitzip_ram_descendant_round_trip(tmp_path) -> None:
    """Over-budget chain spills older SplitZip chunks to SSD while keeping newer SplitZip chunks in L1 RAM;
    `match()` must seamlessly assemble disk chunks + hydrated RAM chunks bit-exact."""
    from fast_shared.prefix_disk import PrefixDiskStore

    toks = list(range(5 * _CT))
    chunks = [_kv_chunk(80 + i) for i in range(5)]  # 5 chunks x 2 MiB raw (~1.52 MiB compressed each)
    store = PrefixDiskStore(tmp_path / "pfx", min_disk_tokens=1024, pin_session=True)
    try:
        # Budget = 6.5 MiB holds 4 compressed chunks (~6.07 MiB), forcing chunk 1..4 spill when chunk 5 arrives.
        tree = PrefixTree(chunk_tokens=_CT, byte_budget=int(6.5 * (1 << 20)), disk_store=store, l1_bf16_codec="splitzip")
        keys = _chain(tree, chunks, toks)
        assert keys[0] not in tree._nodes and keys[-1] in tree._nodes, "ancestors on SSD, newest chunk in L1 RAM"
        m = tree.match(toks + [0], needs_snapshot=False)
        assert m.reused_tokens == 5 * _CT and 0 < m.disk_tokens < m.reused_tokens
        _assert_chunks_bit_exact(m.chunks, chunks)
    finally:
        store.close()
