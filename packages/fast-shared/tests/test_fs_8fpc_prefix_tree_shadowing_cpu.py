"""Pure-CPU regression tests for `fs-8fpc` Part A: `PrefixTree` mixed-depth RAM-vs-disk shadowing & Qwen3 `.pfxd` mix guard.

Covers:
  1. Direct `PrefixTree` mixed-depth empty-chunk RAM placeholder (`chunk=()`, `snapshot=None`, `not snapshot_on_disk`)
     routing cleanly to an intact `PrefixDiskStore` `.pfxd` segment (both embedded snapshot and `.pfxs` sidecar layouts),
     preserving `disk_tokens == depth * chunk_tokens` and `0.0 ULP` bit-exact chunk/snapshot recovery.
  2. Shallower valid RAM checkpoints (e.g., `d=2`, `512/512`) never shadowed by empty RAM placeholders when no intact
     `.pfxd` exists at `d=4`, when only an orphaned `.pfxs` exists, or when `.pfxd` fails CRC32 fail-closed validation.
  3. `fast-qwen3` HiState `.pfxs` demotion remains intact while non-empty RAM `q4` `uint32` chunks never mix with an
     unrelated `bf16` `.pfxd` segment's embedded snapshot (including stale `snapshot_on_disk=True` after `.pfxs` eviction).
  4. End-to-end live `FastQwen4Engine` (`fs-2uef` `RestoreTracker` mode, dense AND placement-sparse):
     `d=4` disk segment -> deeper `d=5` RAM insert -> same-engine `d=4` query recovers `1024/1024` reused tokens
     (`disk_tokens=1024`, `0.0 ULP` exact greedy token parity), and shallower `d=2` RAM hits (`512/512`) are not shadowed.
  5. Live `FastQwen3Engine` `.pfxs` demotion + cross-precision `.pfxd` isolation, and `fast-gpt-oss` SWA per-depth
     snapshot continuity across disk spill, restart, and deeper RAM extensions.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.prefix_disk import PAGE_ALIGN, PrefixDiskStore
from fast_shared.prefix_tree import ROOT_KEY, PrefixTree, chain_key
from fast_shared.sparse_kv import DEFAULT_SLAB_PAGES, SparseKvCapabilities, SparseKvPagePool


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(127)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _make_tokens(seed_mul: int, n: int, vocab_span: int = 200) -> list[int]:
    return [((i * seed_mul + 7) % vocab_span) + 2 for i in range(n)]


def _split_chunks(toks: Sequence[int], ct: int = 256) -> list[tuple[int, ...]]:
    return [tuple(int(t) for t in toks[i : i + ct]) for i in range(0, (len(toks) // ct) * ct, ct)]


def _chain_keys(chunks: Sequence[Sequence[int]]) -> list[str]:
    out: list[str] = []
    cur = ROOT_KEY
    for ch in chunks:
        cur = chain_key(cur, ch)
        out.append(cur)
    return out


def _dummy_qsa(tag: float) -> dict[int, dict[str, mx.array]]:
    arr = mx.full((1, 4, 2, 8), tag, dtype=mx.bfloat16)
    mx.eval(arr)
    return {0: {"k": arr}}


def _dummy_snap(tag: float, *, extra_qsa: Any = None) -> dict[str, Any]:
    gdn = mx.full((1, 2, 4), tag, dtype=mx.float32)
    last_streams = mx.full((1, 4), tag, dtype=mx.bfloat16)
    mx.eval(gdn, last_streams)
    out: dict[str, Any] = {
        "gdn": {0: gdn},
        "ple": {},
        "last_streams": last_streams,
    }
    if extra_qsa is not None:
        out["qsa"] = extra_qsa
    return out


def _qwen4_extract_qsa(match: Any) -> dict[int, Any] | None:
    if match.is_empty or not match.chunks:
        return None
    qsa = match.chunks[-1]
    if not isinstance(qsa, dict) and isinstance(match.snapshot, dict) and isinstance(match.snapshot.get("qsa"), dict):
        qsa = match.snapshot["qsa"]
    return qsa if isinstance(qsa, dict) and len(qsa) > 0 else None


def _assert_mx_zero_ulp(a: mx.array, b: mx.array) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    au = mx.contiguous(a).reshape(-1).view(mx.uint8)
    bu = mx.contiguous(b).reshape(-1).view(mx.uint8)
    mx.eval(au, bu)
    assert bool(mx.array_equal(au, bu).item())


# --- Self-contained physical-page CPU mock backend for placement-sparse FastQwen4Engine tests ---

_MX_DTYPES = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "uint32": mx.uint32,
    "int8": mx.int8,
    "uint8": mx.uint8,
}
_NP_RAW_DTYPES = {
    "bfloat16": np.uint16,
    "float16": np.uint16,
    "uint32": np.uint32,
    "int8": np.int8,
    "uint8": np.uint8,
}


def _arr_to_raw_bytes(arr: mx.array, dtype_name: str) -> bytes:
    if dtype_name in ("bfloat16", "float16"):
        return np.ascontiguousarray(np.asarray(arr.view(mx.uint16))).tobytes()
    return np.ascontiguousarray(np.asarray(arr)).tobytes()


def _raw_bytes_to_arr(raw: bytes, shape: tuple[int, ...], dtype_name: str) -> mx.array:
    arr_np = np.frombuffer(raw, dtype=_NP_RAW_DTYPES[dtype_name]).reshape(shape).copy()
    if dtype_name == "bfloat16":
        return mx.array(arr_np, dtype=mx.uint16).view(mx.bfloat16)
    if dtype_name == "float16":
        return mx.array(arr_np, dtype=mx.uint16).view(mx.float16)
    return mx.array(arr_np, dtype=_MX_DTYPES[dtype_name])


class _SparseKvCpuMockBackend:
    """Minimal physical-page-accurate CPU mock of `_fast_sparse_kv_ext` for `FastQwen4Engine` sparse tests."""

    def __init__(self, *, page_size_bytes: int = 4096) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        self._ctxs[cid] = {
            "max_phys_pages": int(max_phys_pages),
            "slab_pages": sp,
            "allocated_slabs": set(),
            "phys_mem": np.zeros((max(1, int(max_phys_pages)), self._page_size_bytes), dtype=np.uint8),
            "vbufs": {},
            "next_buf": 0,
        }
        return cid

    def destroy_ctx(self, ctx_ptr: int) -> None:
        c = self._ctxs[ctx_ptr]
        c["allocated_slabs"].clear()
        for vb in c["vbufs"].values():
            arr_id = vb.get("arr_id")
            if arr_id is not None:
                self._arr_to_buf.pop(arr_id, None)
                self._keep_arrays.pop(arr_id, None)
        c["vbufs"].clear()

    def destroy_ctx_nosync(self, ctx_ptr: int) -> None:
        self.destroy_ctx(ctx_ptr)

    def supports_placement_sparse(self, ctx_ptr: int) -> bool:
        del ctx_ptr
        return True

    def same_as_default_device(self, ctx_ptr: int) -> bool:
        del ctx_ptr
        return True

    def page_size_bytes(self, ctx_ptr: int) -> int:
        del ctx_ptr
        return self._page_size_bytes

    def allocated_slab_count(self, ctx_ptr: int) -> int:
        return len(self._ctxs[ctx_ptr]["allocated_slabs"])

    def heap_size_bytes(self, ctx_ptr: int) -> int:
        c = self._ctxs[ctx_ptr]
        sp = c["slab_pages"]
        total_pages = sum(min(sp, max(0, c["max_phys_pages"] - s * sp)) for s in c["allocated_slabs"])
        return total_pages * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, sync_reclaim: bool) -> None:
        del sync_reclaim
        self._ctxs[ctx_ptr]["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, ctx_ptr: int, sync_wait: bool) -> int:
        del ctx_ptr, sync_wait
        return 0

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {"n_pages": int(n_pages), "v2p": {}, "shape": None, "dtype_name": None, "arr_id": None}
        return bid, 0, 0x200000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)
        if vb is not None and vb.get("arr_id") is not None:
            self._arr_to_buf.pop(vb["arr_id"], None)
            self._keep_arrays.pop(vb["arr_id"], None)

    def _materialize_vbuf(self, ctx_ptr: int, buf_id: int) -> mx.array:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        raw = np.zeros((vb["n_pages"], self._page_size_bytes), dtype=np.uint8)
        for vp, pp in vb["v2p"].items():
            raw[vp] = c["phys_mem"][pp]
        shape = vb["shape"]
        dtype_name = vb["dtype_name"]
        n_bytes = int(np.prod(shape)) * np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        arr = _raw_bytes_to_arr(raw.reshape(-1)[:n_bytes].tobytes(), shape, dtype_name)
        old_id = vb.get("arr_id")
        if old_id is not None:
            self._arr_to_buf.pop(old_id, None)
            self._keep_arrays.pop(old_id, None)
        new_id = id(arr)
        vb["arr_id"] = new_id
        self._arr_to_buf[new_id] = (ctx_ptr, int(buf_id))
        self._keep_arrays[new_id] = arr
        return arr

    def map_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], sync_mode: int) -> None:
        del sync_mode
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            vi, pi = int(v), int(p)
            c["allocated_slabs"].add(pi // sp)
            vb["v2p"][vi] = pi

    def commit_map_fence(self, ctx_ptr: int) -> None:
        del ctx_ptr

    def begin_unmap_fence(self, ctx_ptr: int) -> None:
        del ctx_ptr

    def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], sync_mode: int) -> None:
        del sync_mode
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for v in vp:
            vb["v2p"].pop(int(v), None)

    def cow_copy_and_remap(
        self,
        ctx_ptr: int,
        buf_id: int,
        src_arr: Any,
        src_vpages: Sequence[int],
        dst_phys_pages: Sequence[int],
        old_phys_pages: Sequence[int] = (),
    ) -> None:
        del src_arr, old_phys_pages
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for vp, dp in zip(src_vpages, dst_phys_pages):
            vpi, dpi = int(vp), int(dp)
            old_p = vb["v2p"][vpi]
            c["allocated_slabs"].add(dpi // sp)
            c["phys_mem"][dpi] = c["phys_mem"][old_p].copy()
            vb["v2p"][vpi] = dpi

    def wrap_sparse_buffer(self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str) -> mx.array:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        vb["shape"] = tuple(int(d) for d in shape)
        vb["dtype_name"] = str(dtype_name)
        return self._materialize_vbuf(ctx_ptr, int(buf_id))

    def _scatter_into_buf(
        self,
        dst_arr: mx.array,
        src_arr: mx.array,
        slot_ids: Sequence[int],
        pos_ids: Sequence[int],
        valid_lens: Sequence[int] | None,
        *,
        src_is_bthd: bool,
        dst_is_bhtd: bool,
    ) -> mx.array:
        assert not dst_is_bhtd
        ctx_ptr, buf_id = self._arr_to_buf[id(dst_arr)]
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][buf_id]
        b_slots, cap_aligned, n_kv, d_plane = vb["shape"]
        dtype_name = vb["dtype_name"]
        tok_bytes = n_kv * d_plane * np.dtype(_NP_RAW_DTYPES[dtype_name]).itemsize
        tpp = self._page_size_bytes // tok_bytes
        pages_per_slot = cap_aligned // tpp
        src_bthd = src_arr if src_is_bthd else src_arr.transpose(0, 2, 1, 3)
        s_len = int(src_bthd.shape[1])
        src_bytes = np.frombuffer(_arr_to_raw_bytes(src_bthd, dtype_name), dtype=np.uint8).reshape(
            int(src_bthd.shape[0]), s_len, tok_bytes
        )
        for r, (sid, p0) in enumerate(zip(slot_ids, pos_ids)):
            vi = s_len if valid_lens is None else int(valid_lens[r])
            assert 0 <= sid < b_slots
            for t in range(vi):
                lp, off_in_page = divmod(int(p0) + t, tpp)
                vp = sid * pages_per_slot + lp
                pp = vb["v2p"][vp]
                b0 = off_in_page * tok_bytes
                c["phys_mem"][pp, b0 : b0 + tok_bytes] = src_bytes[r, t]
        return self._materialize_vbuf(ctx_ptr, buf_id)

    def scatter_prefill(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        start_pos: int,
        valid_lens: Any | None = None,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        vlens = (
            None
            if valid_lens is None
            else [int(x) for x in (valid_lens.tolist() if hasattr(valid_lens, "tolist") else list(valid_lens))]
        )
        pos_ids = [int(start_pos)] * len(sids)
        k_out = self._scatter_into_buf(k_dst, k_src, sids, pos_ids, vlens, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd)
        if single_buffer:
            return k_out, None
        v_out = self._scatter_into_buf(v_dst, v_src, sids, pos_ids, vlens, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd)
        return k_out, v_out

    def scatter_decode(
        self,
        k_dst: Any,
        v_dst: Any,
        k_src: Any,
        v_src: Any,
        slot_ids: Any,
        pos_ids: Any,
        *,
        src_is_bthd: bool = False,
        dst_is_bhtd: bool = False,
        single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        pids = [int(x) for x in (pos_ids.tolist() if hasattr(pos_ids, "tolist") else list(pos_ids))]
        k_out = self._scatter_into_buf(k_dst, k_src, sids, pids, None, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd)
        if single_buffer:
            return k_out, None
        v_out = self._scatter_into_buf(v_dst, v_src, sids, pids, None, src_is_bthd=src_is_bthd, dst_is_bhtd=dst_is_bhtd)
        return k_out, v_out

    def alias_fence(self, ctx_ptr: int, a: Any, b: Any) -> tuple[Any, Any]:
        _, bid_a = self._arr_to_buf[id(a)]
        a_out = self._materialize_vbuf(ctx_ptr, bid_a)
        if a is b:
            return a_out, a_out
        _, bid_b = self._arr_to_buf[id(b)]
        return a_out, self._materialize_vbuf(ctx_ptr, bid_b)

    def alias_fence_eager(self, ctx_ptr: int) -> None:
        del ctx_ptr


# --- 1. Direct PrefixTree tests: empty RAM placeholder routing to disk `.pfxd` (embedded & sidecar `.pfxs`) ---


@pytest.mark.parametrize("sidecar_snap", [False, True])
def test_prefix_tree_empty_ram_placeholder_routes_to_intact_disk_pfxd_cpu(
    tmp_path: Path, sidecar_snap: bool
) -> None:
    """Empty RAM placeholder parents `d=1..4` from a deeper `d=5` insert must route `d=4` queries to disk `.pfxd`."""
    base_1024 = _make_tokens(19, 1024)
    p_d4 = base_1024 + _make_tokens(31, 24)
    p_d5 = base_1024 + _make_tokens(29, 264)
    ch_d4 = _split_chunks(base_1024, 256)
    ch_d5 = _split_chunks(p_d5, 256)
    keys_d4 = _chain_keys(ch_d4)
    k1, _, k3, k4 = keys_d4

    ds = PrefixDiskStore(
        tmp_path / f"disk_sidecar_{sidecar_snap}",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    pt = PrefixTree(byte_budget=64 << 20, chunk_tokens=256, disk_store=ds)
    qsa4 = _dummy_qsa(4.0)
    snap4 = _dummy_snap(4.0)
    ds.observe(k1, count=2)
    assert ds.put(
        chain_key=k4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=ch_d4,
        chunks=[(), (), (), qsa4],
        snapshot=None if sidecar_snap else snap4,
        payload_bytes=1024,
        pin_session=True,
    )
    if sidecar_snap:
        assert ds.put_snapshot(
            chain_key=k4,
            first_chunk_key=k1,
            depth=4,
            chunk_tokens=256,
            tokens=ch_d4[-1],
            snapshot=snap4,
            payload_bytes=1024,
            total_tokens=1024,
            pin_session=True,
        )

    # Insert deeper d=5 into RAM with empty d=1..4 placeholders (fast-qwen4 publish pattern).
    qsa5 = _dummy_qsa(5.0)
    snap5 = _dummy_snap(5.0)
    parent_k: str | None = None
    for d_idx in range(1, 6):
        parent_k = pt.insert(
            parent=parent_k,
            depth=d_idx,
            tokens=ch_d5[d_idx - 1],
            chunk=qsa5 if d_idx == 5 else (),
        )
        assert parent_k is not None
    assert pt.attach_snapshot(parent_k, snap5) is True

    # Confirm n4 is indeed an empty RAM placeholder while disk holds intact d=4.
    n4 = pt._nodes[k4]
    assert n4.chunk == () and n4.chunk_bytes == 0 and n4.snapshot is None and not n4.snapshot_on_disk
    assert pt.has_snapshot(k4) is True
    assert pt.has_snapshot(k3) is False

    # Subsequent d=4 query recovers full 1024/1024 tokens from intact disk `.pfxd` (disk_tokens=1024, 0.0 ULP)!
    m4 = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert not m4.is_empty
    assert m4.reused_tokens == 1024
    assert m4.disk_tokens == 1024
    assert m4.replayed_tokens == 0
    assert m4.keys == tuple(keys_d4)
    qsa_out = _qwen4_extract_qsa(m4)
    assert qsa_out is not None
    _assert_mx_zero_ulp(qsa_out[0]["k"], qsa4[0]["k"])
    _assert_mx_zero_ulp(m4.snapshot["gdn"][0], snap4["gdn"][0])
    _assert_mx_zero_ulp(m4.snapshot["last_streams"], snap4["last_streams"])

    # Verify `restore_deepest_snapshot_from_disk=False`:
    # - embedded `.pfxd` snapshot still resolves from disk (`meta.has_snapshot=True`);
    # - sidecar `.pfxs` respects `restore_deepest_snapshot_from_disk=False` and skips.
    m4_no_sidecar = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=False)
    if sidecar_snap:
        assert m4_no_sidecar.is_empty
        assert m4_no_sidecar.replayed_tokens == 1024
    else:
        assert m4_no_sidecar.reused_tokens == 1024 and m4_no_sidecar.disk_tokens == 1024
        assert _qwen4_extract_qsa(m4_no_sidecar) is not None

    # `needs_snapshot=False`: d=4 routes to intact `.pfxd` (real qsa4 payload); d=3 (no `.pfxd`) still resolves RAM keys.
    m4_nosnap = pt.match(p_d4, limit=1024, needs_snapshot=False)
    assert m4_nosnap.reused_tokens == 1024 and m4_nosnap.disk_tokens == 1024
    assert isinstance(m4_nosnap.chunks[-1], dict) and 0 in m4_nosnap.chunks[-1]
    m3_nosnap = pt.match(p_d4, limit=768, needs_snapshot=False)
    assert m3_nosnap.reused_tokens == 768 and m3_nosnap.disk_tokens == 0

    # Deepest d=5 RAM hit stays hot in RAM with 0 disk reads!
    hits_before = ds.disk_hits
    m5 = pt.match(p_d5, limit=1280, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert ds.disk_hits == hits_before
    assert m5.reused_tokens == 1280 and m5.disk_tokens == 0
    _assert_mx_zero_ulp(m5.chunks[-1][0]["k"], qsa5[0]["k"])
    _assert_mx_zero_ulp(m5.snapshot["gdn"][0], snap5["gdn"][0])


# --- 2. Direct PrefixTree tests: shallower d=2 RAM hit is NEVER shadowed by empty d=3/d=4 placeholders ---


def test_prefix_tree_empty_ram_placeholder_never_shadows_shallower_d2_ram_hit_cpu(tmp_path: Path) -> None:
    """Empty RAM placeholders at d=3/d=4 (with orphan `.pfxs` or corrupt `.pfxd`) must fall back to valid d=2 RAM."""
    base_1024 = _make_tokens(19, 1024)
    p_d4 = base_1024 + _make_tokens(31, 24)
    p_d5 = base_1024 + _make_tokens(29, 264)
    ch_d4 = _split_chunks(base_1024, 256)
    ch_d5 = _split_chunks(p_d5, 256)
    k1, k2, _k3, k4 = _chain_keys(ch_d4)

    ds = PrefixDiskStore(
        tmp_path / "shadow_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    pt = PrefixTree(byte_budget=64 << 20, chunk_tokens=256, disk_store=ds)

    qsa5 = _dummy_qsa(5.0)
    snap5 = _dummy_snap(5.0)
    parent_k: str | None = None
    for d_idx in range(1, 6):
        parent_k = pt.insert(parent=parent_k, depth=d_idx, tokens=ch_d5[d_idx - 1], chunk=qsa5 if d_idx == 5 else ())
        assert parent_k is not None
    assert pt.attach_snapshot(parent_k, snap5) is True

    # Attach valid d=2 RAM checkpoint (Qwen4 `leaf_exists_without_qsa` snapshot["qsa"] form).
    qsa2 = _dummy_qsa(2.0)
    snap2 = _dummy_snap(2.0, extra_qsa=qsa2)
    assert pt.attach_snapshot(k2, snap2) is True

    # 2a) Orphan `.pfxs` at k4 WITHOUT `.pfxd`: must NOT read SSD or shadow valid d=2 RAM hit!
    ds.observe(k1, count=2)
    assert ds.put_snapshot(
        chain_key=k4,
        first_chunk_key=k1,
        depth=4,
        chunk_tokens=256,
        tokens=ch_d4[-1],
        snapshot=_dummy_snap(4.0),
        payload_bytes=1024,
        total_tokens=1024,
        pin_session=True,
    )
    assert pt.has_snapshot(k4) is False
    assert pt.has_snapshot(k2) is True

    hits0 = ds.disk_hits
    m_fallback = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert ds.disk_hits == hits0  # zero wasted SSD reads!
    assert m_fallback.reused_tokens == 512
    assert m_fallback.disk_tokens == 0
    assert m_fallback.replayed_tokens == 512
    qsa_d2 = _qwen4_extract_qsa(m_fallback)
    assert qsa_d2 is not None
    _assert_mx_zero_ulp(qsa_d2[0]["k"], qsa2[0]["k"])

    # 2b) Corrupt `.pfxd` at k4: fail-closed unlink + clean fallback to valid d=2 RAM hit!
    assert ds.put(
        chain_key=k4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=ch_d4,
        chunks=[(), (), (), _dummy_qsa(4.0)],
        snapshot=_dummy_snap(4.0),
        payload_bytes=1024,
        pin_session=True,
    )
    pfxd_path = tmp_path / "shadow_disk" / f"{k4}.pfxd"
    raw = bytearray(pfxd_path.read_bytes())
    raw[PAGE_ALIGN + 8] ^= 0xFF
    pfxd_path.write_bytes(bytes(raw))

    corr0 = ds.disk_corruptions
    m_after_corrupt = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert ds.disk_corruptions == corr0 + 1
    assert not pfxd_path.exists()
    assert m_after_corrupt.reused_tokens == 512
    assert m_after_corrupt.disk_tokens == 0
    qsa_d2_corrupt = _qwen4_extract_qsa(m_after_corrupt)
    assert qsa_d2_corrupt is not None
    _assert_mx_zero_ulp(qsa_d2_corrupt[0]["k"], qsa2[0]["k"])


# --- 3. Direct PrefixTree tests: fast-qwen3 `.pfxs` intact + `.pfxd` cross-precision mix guard ---


def test_prefix_tree_qwen3_pfxs_intact_and_blocks_pfxd_cross_precision_mix_cpu(tmp_path: Path) -> None:
    """Non-empty RAM `q4` nodes keep `.pfxs` reload intact and NEVER mix with a disk `bf16` `.pfxd` snapshot."""
    base_1024 = _make_tokens(19, 1024)
    p_d4 = base_1024 + _make_tokens(31, 24)
    p_d5 = base_1024 + _make_tokens(29, 264)
    ch_d4 = _split_chunks(base_1024, 256)
    ch_d5 = _split_chunks(p_d5, 256)
    k1, k2, _k3, k4 = _chain_keys(ch_d4)

    # 3a) Qwen3 HiState `.pfxs` demotion stays 100% intact.
    ds_pfxs = PrefixDiskStore(tmp_path / "q3_pfxs", disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt_pfxs = PrefixTree(byte_budget=64 << 20, chunk_tokens=256, disk_store=ds_pfxs)
    q4_chunks_4 = [(mx.full((1, 2, 4, 2), d, dtype=mx.uint32),) for d in range(1, 5)]
    gdn_snap_4 = (mx.full((1, 2, 4), 44.5, dtype=mx.float32),)
    mx.eval(*[c[0] for c in q4_chunks_4], gdn_snap_4[0])

    parent_k: str | None = None
    for d_idx in range(1, 5):
        parent_k = pt_pfxs.insert(parent=parent_k, depth=d_idx, tokens=ch_d4[d_idx - 1], chunk=q4_chunks_4[d_idx - 1])
        assert parent_k is not None
    ds_pfxs.observe(k1, count=2)
    assert pt_pfxs.demote_snapshot_to_disk(k4, snapshot=gdn_snap_4, session_tokens=1024, pin_session=True) is True
    assert pt_pfxs.has_snapshot(k4) is True

    hits0 = ds_pfxs.disk_hits
    m_pfxs = pt_pfxs.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert ds_pfxs.disk_hits == hits0 + 1
    assert m_pfxs.reused_tokens == 1024 and m_pfxs.disk_tokens == 0 and len(m_pfxs.chunks) == 4
    assert m_pfxs.chunks[-1][0].dtype == mx.uint32
    _assert_mx_zero_ulp(m_pfxs.snapshot[0], gdn_snap_4[0])

    # 3b) Disk holds `bf16` `.pfxd` at k4 (no `.pfxs`); RAM holds `q4` `uint32` chunks d=1..5 (no snapshot at d=4).
    ds_mix = PrefixDiskStore(tmp_path / "q3_mix", disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt_mix = PrefixTree(byte_budget=64 << 20, chunk_tokens=256, disk_store=ds_mix)
    bf16_chunks = [(mx.full((1, 2, 4, 8), float(d), dtype=mx.bfloat16),) for d in range(1, 5)]
    bf16_snap = (mx.full((1, 2, 4), 100.0, dtype=mx.float32),)
    q4_chunks_5 = [(mx.full((1, 2, 4, 2), d, dtype=mx.uint32),) for d in range(1, 6)]
    q4_snap_2 = (mx.full((1, 2, 4), 22.0, dtype=mx.float32),)
    q4_snap_5 = (mx.full((1, 2, 4), 200.0, dtype=mx.float32),)
    mx.eval(*[c[0] for c in bf16_chunks], bf16_snap[0], *[c[0] for c in q4_chunks_5], q4_snap_2[0], q4_snap_5[0])

    ds_mix.observe(k1, count=2)
    assert ds_mix.put(
        chain_key=k4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=ch_d4,
        chunks=bf16_chunks,
        snapshot=bf16_snap,
        payload_bytes=sum(int(c[0].nbytes) for c in bf16_chunks) + int(bf16_snap[0].nbytes),
        pin_session=True,
    )
    parent_k = None
    for d_idx in range(1, 6):
        parent_k = pt_mix.insert(parent=parent_k, depth=d_idx, tokens=ch_d5[d_idx - 1], chunk=q4_chunks_5[d_idx - 1])
        assert parent_k is not None
    assert pt_mix.attach_snapshot(parent_k, q4_snap_5) is True

    # Without d=2 snapshot, d=4 MUST miss (0 disk reads, never stitching RAM uint32 chunks with disk bf16 snapshot!).
    assert pt_mix.has_snapshot(k4) is False
    hits_mix0 = ds_mix.disk_hits
    m_blocked = pt_mix.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert ds_mix.disk_hits == hits_mix0
    assert m_blocked.is_empty and m_blocked.replayed_tokens == 1024

    # With a valid shallower d=2 RAM q4 snapshot, query falls back cleanly to d=2 (no cross-precision mix!).
    assert pt_mix.attach_snapshot(k2, q4_snap_2) is True
    m_fb_q4 = pt_mix.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert ds_mix.disk_hits == hits_mix0
    assert m_fb_q4.reused_tokens == 512 and m_fb_q4.disk_tokens == 0
    assert m_fb_q4.chunks[-1][0].dtype == mx.uint32
    _assert_mx_zero_ulp(m_fb_q4.snapshot[0], q4_snap_2[0])

    # 3c) Stale `snapshot_on_disk=True` after `.pfxs` eviction alongside a `bf16` `.pfxd` must fail closed & clear flag!
    q4_snap_4 = (mx.full((1, 2, 4), 400.0, dtype=mx.float32),)
    mx.eval(q4_snap_4[0])
    assert pt_mix.demote_snapshot_to_disk(k4, snapshot=q4_snap_4, session_tokens=1280, pin_session=True) is True
    assert pt_mix._nodes[k4].snapshot_on_disk is True
    # Evict only the `.pfxs` sidecar (leaving the `bf16` `.pfxd` intact on disk).
    with ds_mix._lock:
        ds_mix._remove_snapshot_unlocked(k4, unlink_file=True, count_eviction=True)
    assert ds_mix.peek_snapshot(k4) is None
    assert ds_mix.peek(k4) is not None and ds_mix.peek(k4).has_snapshot is True
    assert pt_mix.has_snapshot(k4) is False
    assert pt_mix._nodes[k4].snapshot_on_disk is False
    # Re-arm stale flag directly to verify match() itself also refuses `.pfxd` fallback and clears the stale flag.
    pt_mix._nodes[k4].snapshot_on_disk = True
    hits_mix1 = ds_mix.disk_hits
    m_evicted = pt_mix.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert ds_mix.disk_hits == hits_mix1
    assert pt_mix._nodes[k4].snapshot_on_disk is False
    assert m_evicted.reused_tokens == 512
    _assert_mx_zero_ulp(m_evicted.snapshot[0], q4_snap_2[0])


# --- 4. End-to-end live FastQwen4Engine (`fs-2uef` mode, dense & placement-sparse) ---


def _build_toy_qwen4_tokenizer(tok_dir: Path) -> Any:
    from fast_qwen4 import Qwen4Tokenizer
    from fast_qwen4.tokenizer import PAT_STR

    tok_dir.mkdir(parents=True, exist_ok=True)
    pieces = [bytes([b]) for b in range(256)]
    specials = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
    (tok_dir / "tiktoken.model").write_bytes(
        b"".join(base64.b64encode(p) + f" {i}\n".encode() for i, p in enumerate(pieces))
    )
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pretokenize_regex": PAT_STR,
                "added_tokens_decoder": {
                    i: {"content": t, "special": True} for i, t in enumerate(specials, len(pieces))
                },
            }
        ),
        encoding="utf-8",
    )
    return Qwen4Tokenizer(tok_dir)


def _fresh_toy_qwen4_model(vocab_size: int, eos_id: int) -> Any:
    from fast_qwen4 import Qwen4Config, Qwen4LanguageModel

    mx.random.seed(127)
    cfg = Qwen4Config(
        hidden_size=64,
        vocab_size=vocab_size,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        eos_token_id=eos_id,
        bos_token_id=eos_id,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    m = Qwen4LanguageModel(cfg)
    m.apply(lambda w: w.astype(mx.bfloat16))
    mx.eval(m.parameters())
    return m


@pytest.mark.parametrize("use_placement_sparse", [False, True])
def test_fast_qwen4_engine_fs_2uef_mixed_depth_disk_recovery_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_placement_sparse: bool,
) -> None:
    """E2E `FastQwen4Engine` (`fs-2uef` dense & sparse): d=4 disk -> d=5 RAM insert -> d=4 recovers 1024/1024 & 0.0 ULP."""
    fast_qwen4 = pytest.importorskip("fast_qwen4")
    FastQwen4Engine = fast_qwen4.FastQwen4Engine
    from fast_shared.batch_cache import RestoreTracker

    if use_placement_sparse:
        avail_caps = SparseKvCapabilities(
            available=True,
            platform="darwin/arm64",
            supports_placement_sparse=True,
            same_as_default_device=True,
            page_size_bytes=4096,
            mlx_version="0.31.1",
            reason="ok",
        )
        monkeypatch.setattr("fast_qwen4.rolling.probe_sparse_kv_capabilities", lambda: avail_caps)

        def _pool_factory(*, budget_bytes: int, **kw: Any) -> SparseKvPagePool:
            del kw
            return SparseKvPagePool(
                budget_bytes=int(budget_bytes),
                page_size_bytes=4096,
                slab_pages=64,
                backend=_SparseKvCpuMockBackend(page_size_bytes=4096),
            )

        monkeypatch.setattr("fast_qwen4.rolling.SparseKvPagePool", _pool_factory)

    tok = _build_toy_qwen4_tokenizer(tmp_path / f"tok_sp_{use_placement_sparse}")
    vocab_span = max(8, tok.vocab_size - 4)
    base_1024 = _make_tokens(19, 1024, vocab_span=vocab_span)
    p_base = base_1024 + _make_tokens(23, 264, vocab_span=vocab_span)  # 1288 -> d=4 (1024) + d=5 (1280)
    p_edited = base_1024 + _make_tokens(29, 264, vocab_span=vocab_span)  # 1288 -> shares d=4, new d=5
    p_short = base_1024 + _make_tokens(31, 24, vocab_span=vocab_span)  # 1048 -> wants d=4 (1024)
    p_d2_a = base_1024[:512] + _make_tokens(37, 24, vocab_span=vocab_span)  # 536 -> shares d=2 (512)
    p_d2_b = base_1024[:512] + _make_tokens(41, 24, vocab_span=vocab_span)  # 536 -> shares d=2 (512)

    chunks_4 = _split_chunks(base_1024, 256)
    keys_4 = _chain_keys(chunks_4)
    k4 = keys_4[-1]
    k5_ed = _chain_keys(_split_chunks(p_edited[:1280], 256))[-1]
    disk_dir = tmp_path / f"q4_disk_sp_{use_placement_sparse}"

    # Cold uncached reference for exact greedy token parity (0.0 ULP).
    with FastQwen4Engine(
        model=_fresh_toy_qwen4_model(tok.vocab_size, tok.eos_token_id),
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=512,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_cache_mb=0,
    ) as ref_eng:
        cold_edited = ref_eng.generate_batch([p_edited], max_tokens=4, use_chat_template=False, loop_abort=False)
        cold_short = ref_eng.generate_batch([p_short], max_tokens=4, use_chat_template=False, loop_abort=False)
        cold_d2_b = ref_eng.generate_batch([p_d2_b], max_tokens=4, use_chat_template=False, loop_abort=False)

    # Engine 1 (`fs-2uef` mode via RestoreTracker): publishes d=4 & d=5, flushes linked strided segments to SSD on close.
    with FastQwen4Engine(
        model=_fresh_toy_qwen4_model(tok.vocab_size, tok.eos_token_id),
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=512,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        use_placement_sparse=use_placement_sparse,
    ) as e1:
        _ = RestoreTracker(e1)
        assert e1.prefix_tree is not None and e1.prefix_tree.disk_checkpoint_chunks == 4
        r1 = e1.generate_batch(
            [p_base],
            max_tokens=4,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
        )
        if use_placement_sparse:
            assert r1.stats["sparse_kv"]["active"] is True

    # Engine 2 (fresh RAM, same disk_dir, `fs-2uef` mode):
    with FastQwen4Engine(
        model=_fresh_toy_qwen4_model(tok.vocab_size, tok.eos_token_id),
        tokenizer=tok,
        kv_mode="bf16",
        indexer_mode="bf16",
        prefill_chunk_size=512,
        gdn_state_mode="int8_ef4",
        load_mtp=False,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        use_placement_sparse=use_placement_sparse,
    ) as e2:
        _ = RestoreTracker(e2)
        assert e2.prefix_tree is not None and e2.prefix_disk_store is not None

        # Step 1: p_edited hits d=4 (1024) from disk and inserts new d=5 into RAM anchored directly
        # onto disk-resident k4 (`fs-8fpc` Part B — zero empty RAM d=1..4 placeholders created!).
        r_ed = e2.generate_batch(
            [p_edited],
            max_tokens=4,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
        )
        assert r_ed.items[0].cache_read_input_tokens == 1024
        assert r_ed.items[0].token_ids == cold_edited.items[0].token_ids
        if use_placement_sparse:
            assert r_ed.stats["sparse_kv"]["active"] is True

        for anc_k in keys_4:
            assert anc_k not in e2.prefix_tree._nodes
        assert k5_ed in e2.prefix_tree._nodes
        assert e2.prefix_tree._nodes[k5_ed].parent == k4
        assert e2.prefix_tree.node_count == 1

        # Direct match check confirms disk_tokens=1024 before running Step 2.
        m_direct = e2.prefix_tree.match(p_short, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
        assert m_direct.reused_tokens == 1024 and m_direct.disk_tokens == 1024
        assert _qwen4_extract_qsa(m_direct) is not None

        # Step 2: same-engine p_short recovers 1024/1024 tokens with exact 0.0 ULP greedy parity!
        disk_restored_before = e2.prefix_tree.disk_restored_tokens
        r_sh = e2.generate_batch(
            [p_short],
            max_tokens=4,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
        )
        assert r_sh.items[0].cache_read_input_tokens == 1024
        assert r_sh.stats["prefix_hits"] == 1
        assert r_sh.stats["prefix_reused_tokens"] == 1024
        assert e2.prefix_tree.disk_restored_tokens - disk_restored_before == 1024
        assert r_sh.items[0].token_ids == cold_short.items[0].token_ids
        if use_placement_sparse:
            assert r_sh.stats["sparse_kv"]["active"] is True

        # Step 3: publish a valid shallower d=2 (512) RAM checkpoint (with empty d=3/d=4 RAM placeholders still present)
        # and confirm shallower d=2 hits 512/512 cleanly with exact greedy parity!
        _ = e2.generate_batch(
            [p_d2_a, p_d2_b],
            batch_size=2,
            max_tokens=4,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
        )
        r_d2_repeat = e2.generate_batch(
            [p_d2_b],
            max_tokens=4,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
        )
        assert r_d2_repeat.items[0].cache_read_input_tokens == 512
        assert r_d2_repeat.stats["prefix_hits"] == 1
        assert r_d2_repeat.items[0].token_ids == cold_d2_b.items[0].token_ids

        # Step 4: after clearing disk `.pfxd` and explicitly planting empty RAM d=3/d=4 placeholders
        # (defense-in-depth coverage for Part A's placeholder fallback alongside Part B's anchoring),
        # querying 1048-tok `p_short` (limit=1024) must skip empty d=4/d=3 placeholders and recover
        # the shallower valid d=2 RAM hit (512/512 reused tokens, 0.0 ULP exact greedy parity)!
        e2.prefix_disk_store.clear()
        k2 = keys_4[1]
        k3_ins = e2.prefix_tree.insert(parent=k2, depth=3, tokens=chunks_4[2], chunk=())
        k4_ins = e2.prefix_tree.insert(parent=k3_ins, depth=4, tokens=chunks_4[3], chunk=())
        assert k3_ins == keys_4[2] and k4_ins == k4
        assert e2.prefix_tree._nodes[k4].chunk == ()
        r_sh_fallback_d2 = e2.generate_batch(
            [p_short],
            max_tokens=4,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=1.0,
        )
        assert r_sh_fallback_d2.items[0].cache_read_input_tokens == 512
        assert r_sh_fallback_d2.stats["prefix_hits"] == 1
        assert r_sh_fallback_d2.stats["prefix_reused_tokens"] == 512
        assert r_sh_fallback_d2.items[0].token_ids == cold_short.items[0].token_ids


# --- 5. Live FastQwen3Engine `.pfxs` + `.pfxd` isolation & fast-gpt-oss SWA snapshot continuity ---


def _build_toy_qwen3_engine_components(tmp_path: Path) -> tuple[Any, Any]:
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    from fast_qwen3.model import FastQwen3Model, Qwen3Config
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tk = Tokenizer(BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tk.decoder = ByteLevelDecoder(add_prefix_space=False)
    specials = [
        AddedToken("<|endoftext|>", special=True),
        AddedToken("<|im_start|>", special=True),
        AddedToken("<|im_end|>", special=True),
        AddedToken("<think>", special=True),
        AddedToken("</think>", special=True),
    ]
    while len(vocab) + len(specials) < 320:
        specials.append(AddedToken(f"<|extra_{len(specials)}|>", special=True))
    tk.add_special_tokens(specials)
    tok_path = tmp_path / "qwen3_tok.json"
    tk.save(str(tok_path))
    tok = FastQwen3Tokenizer(tok_path, full_vocab_size=tk.get_vocab_size(with_added_tokens=True))

    cfg = Qwen3Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=tok.vocab_size,
        tie_word_embeddings=True,
        full_attention_interval=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=0,
    )
    mx.random.seed(53)
    h, v, inter = cfg.hidden_size, cfg.vocab_size, cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (mx.full((dim,), 1.0, dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16)

    w: dict[str, mx.array] = {"model.embed_tokens.weight": r_w(v, h), "model.norm.weight": r_n(h)}
    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(mx.bfloat16)
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)
        mpx = f"{px}.mlp"
        w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.down_proj.weight"] = r_w(h, inter)
    mx.eval(*w.values())
    return tok, FastQwen3Model(cfg, w)


def test_fast_qwen3_live_pfxs_and_cross_precision_pfxd_guard_cpu(tmp_path: Path) -> None:
    """Live `FastQwen3Engine` keeps `.pfxs` O(1) reload 0.0 ULP exact and rejects unrelated `bf16` `.pfxd` mixing."""
    q3_engine = pytest.importorskip("fast_qwen3.engine")
    FastQwen3Engine = q3_engine.FastQwen3Engine

    tok, model = _build_toy_qwen3_engine_components(tmp_path)
    trunk = [(i * 19 + 7) % (tok.vocab_size - 10) + 5 for i in range(6 * 256)]  # 1536 tokens (d=6)
    trunk_prompt = trunk + [11, 12, 13, 14]
    branch_d4 = trunk[: 4 * 256] + [41, 42, 43, 44]  # d=4 (demoted `.pfxs` at stride=2)
    branch_d5 = trunk[: 5 * 256] + [51, 52, 53, 54]  # d=5 (NO `.pfxs` at stride=2)
    ch_d5 = _split_chunks(trunk[: 5 * 256], 256)
    keys_d5 = _chain_keys(ch_d5)
    k1, k5 = keys_d5[0], keys_d5[-1]

    # Cold reference logits at d=4 & d=5 (exact 256-tok non-deferred boundary).
    eng_cold = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
        kv_i8="q4_quarot",
        mlx_cache_limit_mb=64,
    )
    try:
        c4 = model.make_cache(kv_step=max(256, len(branch_d4) + 68), kv_i8="q4_quarot")
        l_ref_d4 = model.project_logits(eng_cold._prefill_tail_chunked(c4, branch_d4, chunk_size=256, defer_seal=False)[:, -1:, :])
        c5 = model.make_cache(kv_step=max(256, len(branch_d5) + 68), kv_i8="q4_quarot")
        l_ref_d5 = model.project_logits(eng_cold._prefill_tail_chunked(c5, branch_d5, chunk_size=256, defer_seal=False)[:, -1:, :])
        mx.eval(l_ref_d4, l_ref_d5)
    finally:
        eng_cold.close()

    disk_dir = tmp_path / "q3_live_guard"
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=32,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=128,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        prefix_disk_snapshot_stride=2,
        prefix_disk_snapshot_precision="fp32",
        max_prefix_cache_entries=0,
        kv_i8="q4_quarot",
        mlx_cache_limit_mb=64,
    )
    try:
        assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
        _, h_tr, _ = eng._prefill_single_with_caches(trunk_prompt, prefix_snap=None, suffix_ids=trunk_prompt, max_tokens=4)
        mx.eval(h_tr)
        assert eng.prefix_tree.node_count == 6
        assert eng.prefix_tree.snapshot_count == 1  # only d=6 in RAM
        assert eng.prefix_disk_store.snapshot_entry_count == 2  # d=2 and d=4 `.pfxs`

        # Inject a foreign `bf16` `.pfxd` segment at d=5 (where RAM holds `q4_quarot` chunks with snapshot=None).
        foreign_bf16_chunks = [(mx.full((1, 1, 256, 64), 9.0, dtype=mx.bfloat16),) for _ in range(5)]
        foreign_bf16_snap = (
            (mx.zeros((1, 3, 256), dtype=mx.bfloat16), mx.full((1, 4, 32, 32), 999.0, dtype=mx.float32)),
            (mx.zeros((1, 3, 256), dtype=mx.bfloat16), mx.full((1, 4, 32, 32), 999.0, dtype=mx.float32)),
            (mx.zeros((1, 3, 256), dtype=mx.bfloat16), mx.full((1, 4, 32, 32), 999.0, dtype=mx.float32)),
        )
        mx.eval(*[c[0] for c in foreign_bf16_chunks], *[x for pair in foreign_bf16_snap for x in pair])
        assert eng.prefix_disk_store.put(
            chain_key=k5,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=k1,
            start_depth=1,
            end_depth=5,
            chunk_tokens=256,
            tokens=ch_d5,
            chunks=foreign_bf16_chunks,
            snapshot=foreign_bf16_snap,
            payload_bytes=4096,
            pin_session=True,
        )
        assert eng.prefix_tree.has_snapshot(k5) is False

        # Branch at d=5 MUST NOT pull the foreign `bf16` `.pfxd` snapshot onto RAM `q4` chunks;
        # instead it falls back cleanly to demoted `.pfxs` at d=4 (1024 tok) and matches cold d=5 at 0.0 ULP!
        re0 = eng.prefix_tree.reused_tokens
        _, h_b5, _ = eng._prefill_single_with_caches(branch_d5, prefix_snap=None, suffix_ids=branch_d5, max_tokens=4)
        l_b5 = model.project_logits(h_b5[:, -1:, :])
        mx.eval(l_b5)
        assert eng.prefix_tree.reused_tokens - re0 == 1024
        assert float(mx.max(mx.abs(l_ref_d5.astype(mx.float32) - l_b5.astype(mx.float32))).item()) == 0.0

        # Direct branch at d=4 hits `.pfxs` (1024 tok) with 0.0 ULP parity!
        re1 = eng.prefix_tree.reused_tokens
        _, h_b4, _ = eng._prefill_single_with_caches(branch_d4, prefix_snap=None, suffix_ids=branch_d4, max_tokens=4)
        l_b4 = model.project_logits(h_b4[:, -1:, :])
        mx.eval(l_b4)
        assert eng.prefix_tree.reused_tokens - re1 == 1024
        assert float(mx.max(mx.abs(l_ref_d4.astype(mx.float32) - l_b4.astype(mx.float32))).item()) == 0.0
    finally:
        eng.close()
        mx.clear_cache()


def test_gpt_oss_swa_per_depth_snapshot_continuity_cpu(tmp_path: Path) -> None:
    """`fast-gpt-oss` stores non-empty KV chunks + SWA snapshots at every depth; disk spill & RAM extensions stay 0.0 ULP."""
    # Mirrors `FastGptOssEngine`: chunk_tokens=128, non-empty tuple((k, v)) & SWA snapshot attached at every depth d=1..N.
    # With min_disk_tokens=1024 (min_cut_depth=8) and disk_checkpoint_chunks=4, a 12-chunk (1536-tok) chain cuts at d=8 & d=12.
    ct = 128
    base_1536 = _make_tokens(23, 12 * ct)  # d=1..12 (1536 tokens)
    ext_d13 = base_1536 + _make_tokens(37, ct)  # d=13 (1664 tokens)
    ch_12 = _split_chunks(base_1536, ct)
    ch_13 = _split_chunks(ext_d13, ct)
    keys_12 = _chain_keys(ch_12)

    disk_dir = tmp_path / "gpt_oss_swa_disk"
    ds1 = PrefixDiskStore(disk_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2, pin_session=True)
    pt1 = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, disk_store=ds1)
    pt1.disk_checkpoint_chunks = 4  # strided cuts at d=8 (1024) and d=12 (1536)

    kv_by_d: dict[int, tuple[tuple[mx.array, mx.array], ...]] = {}
    swa_by_d: dict[int, tuple[tuple[mx.array, mx.array], ...]] = {}
    parent_k: str | None = None
    for d in range(1, 13):
        k_arr = mx.full((1, 1, ct, 8), float(d), dtype=mx.float16)
        v_arr = mx.full((1, 1, ct, 8), float(-d), dtype=mx.float16)
        sk_arr = mx.full((1, 1, 16, 8), float(d * 10), dtype=mx.float16)
        sv_arr = mx.full((1, 1, 16, 8), float(-d * 10), dtype=mx.float16)
        mx.eval(k_arr, v_arr, sk_arr, sv_arr)
        kv_by_d[d] = ((k_arr, v_arr),)
        swa_by_d[d] = ((sk_arr, sv_arr),)
        parent_k = pt1.insert(parent=parent_k, depth=d, tokens=ch_12[d - 1], chunk=kv_by_d[d])
        assert parent_k is not None
        assert pt1.attach_snapshot(parent_k, swa_by_d[d]) is True
    assert pt1.flush_to_disk() == 1

    # Fresh tree (restart) reloads d=8/d=12 from disk, extends to d=13 in RAM (parent=k12 on disk), and preserves all!
    ds2 = PrefixDiskStore(disk_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2, pin_session=True)
    pt2 = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, disk_store=ds2)

    k13_arr = mx.full((1, 1, ct, 8), 13.0, dtype=mx.float16)
    v13_arr = mx.full((1, 1, ct, 8), -13.0, dtype=mx.float16)
    sk13 = mx.full((1, 1, 16, 8), 130.0, dtype=mx.float16)
    sv13 = mx.full((1, 1, 16, 8), -130.0, dtype=mx.float16)
    mx.eval(k13_arr, v13_arr, sk13, sv13)
    k13 = pt2.insert(parent=keys_12[-1], depth=13, tokens=ch_13[12], chunk=((k13_arr, v13_arr),))
    assert k13 is not None and pt2.attach_snapshot(k13, ((sk13, sv13),)) is True

    assert pt2.has_snapshot(keys_12[7]) is True  # d=8 strided cut on disk
    assert pt2.has_snapshot(keys_12[11]) is True  # d=12 on disk
    assert pt2.has_snapshot(k13) is True  # d=13 in RAM

    m8 = pt2.match(base_1536[: 8 * ct], needs_snapshot=True)
    assert m8.reused_tokens == 8 * ct and m8.disk_tokens == 8 * ct
    _assert_mx_zero_ulp(m8.snapshot[0][0], swa_by_d[8][0][0])
    _assert_mx_zero_ulp(m8.chunks[-1][0][0], kv_by_d[8][0][0])

    m12 = pt2.match(base_1536, needs_snapshot=True)
    assert m12.reused_tokens == 12 * ct and m12.disk_tokens == 12 * ct
    _assert_mx_zero_ulp(m12.snapshot[0][0], swa_by_d[12][0][0])
    _assert_mx_zero_ulp(m12.chunks[-1][0][0], kv_by_d[12][0][0])

    m13 = pt2.match(ext_d13, needs_snapshot=True)
    assert m13.reused_tokens == 13 * ct and m13.disk_tokens == 12 * ct
    _assert_mx_zero_ulp(m13.snapshot[0][0], sk13)
    _assert_mx_zero_ulp(m13.chunks[-1][0][0], k13_arr)


# --- 6. Blind-review regression tests (Findings 1, 2, 5, 6, 7) ---


def test_prefix_tree_stale_snapshot_on_disk_empty_placeholder_call1_idempotent_cpu(tmp_path: Path) -> None:
    """Finding 1: stale `snapshot_on_disk=True` on an empty-chunk RAM node must hit intact `.pfxd` on Call 1."""
    base_1024 = _make_tokens(19, 1024)
    p_d4 = base_1024 + _make_tokens(31, 24)
    p_d5 = base_1024 + _make_tokens(29, 264)
    ch_d4 = _split_chunks(base_1024, 256)
    ch_d5 = _split_chunks(p_d5, 256)
    keys_d4 = _chain_keys(ch_d4)
    k1, _k2, _k3, k4 = keys_d4

    ds = PrefixDiskStore(tmp_path / "f1_disk", disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt = PrefixTree(byte_budget=64 << 20, chunk_tokens=256, disk_store=ds)
    qsa4 = _dummy_qsa(4.0)
    snap4 = _dummy_snap(4.0)
    ds.observe(k1, count=2)
    assert ds.put(
        chain_key=k4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=ch_d4,
        chunks=[(), (), (), qsa4],
        snapshot=snap4,
        payload_bytes=1024,
        pin_session=True,
    )

    parent_k: str | None = None
    for d_idx in range(1, 6):
        parent_k = pt.insert(
            parent=parent_k,
            depth=d_idx,
            tokens=ch_d5[d_idx - 1],
            chunk=_dummy_qsa(5.0) if d_idx == 5 else (),
        )
        assert parent_k is not None
    assert pt.attach_snapshot(parent_k, _dummy_snap(5.0)) is True

    # 1a) Stale `snapshot_on_disk=True` (no `.pfxs` on disk): `has_snapshot` returns True on Call 1 AND Call 2.
    pt._nodes[k4].snapshot_on_disk = True
    assert pt.has_snapshot(k4) is True
    assert pt._nodes[k4].snapshot_on_disk is False
    assert pt.has_snapshot(k4) is True

    # 1b) Stale `snapshot_on_disk=True`: `match(..., restore_deepest_snapshot_from_disk=True)` hits `.pfxd` on Call 1!
    pt._nodes[k4].snapshot_on_disk = True
    m1 = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert pt._nodes[k4].snapshot_on_disk is False
    assert m1.reused_tokens == 1024 and m1.disk_tokens == 1024
    qsa_m1 = _qwen4_extract_qsa(m1)
    assert qsa_m1 is not None
    _assert_mx_zero_ulp(qsa_m1[0]["k"], qsa4[0]["k"])
    _assert_mx_zero_ulp(m1.snapshot["gdn"][0], snap4["gdn"][0])
    m2 = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m2.reused_tokens == 1024 and m2.disk_tokens == 1024

    # 1c) Stale `snapshot_on_disk=True` with `restore_deepest_snapshot_from_disk=False` also hits embedded `.pfxd` on Call 1!
    pt._nodes[k4].snapshot_on_disk = True
    m3 = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=False)
    assert pt._nodes[k4].snapshot_on_disk is False
    assert m3.reused_tokens == 1024 and m3.disk_tokens == 1024

    # 1d) Corrupt `.pfxs` on an empty-chunk RAM node alongside intact embedded `.pfxd`: Call 1 unlinks `.pfxs` & recovers `.pfxd`!
    assert pt.demote_snapshot_to_disk(k4, snapshot=_dummy_snap(4.5), session_tokens=1024, pin_session=True) is True
    assert pt._nodes[k4].snapshot_on_disk is True
    pfxs_path = tmp_path / "f1_disk" / f"{k4}.pfxs"
    raw = bytearray(pfxs_path.read_bytes())
    raw[-PAGE_ALIGN + 16] ^= 0x5A
    pfxs_path.write_bytes(bytes(raw))
    corr0 = ds.disk_corruptions
    m_corrupt_pfxs = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert ds.disk_corruptions == corr0 + 1
    assert not pfxs_path.exists()
    assert pt._nodes[k4].snapshot_on_disk is False
    assert m_corrupt_pfxs.reused_tokens == 1024 and m_corrupt_pfxs.disk_tokens == 1024
    qsa_rec = _qwen4_extract_qsa(m_corrupt_pfxs)
    assert qsa_rec is not None
    _assert_mx_zero_ulp(qsa_rec[0]["k"], qsa4[0]["k"])


def test_prefix_tree_snapshot_known_keys_excludes_empty_ram_placeholders_cpu(tmp_path: Path) -> None:
    """Finding 2: `snapshot_known_keys()` must omit empty RAM placeholders so intra-batch publishes report 0 pre-existing."""
    base_1024 = _make_tokens(19, 1024)
    p_d4 = base_1024 + _make_tokens(31, 24)
    p_d5 = base_1024 + _make_tokens(29, 264)
    ch_d4 = _split_chunks(base_1024, 256)
    ch_d5 = _split_chunks(p_d5, 256)
    k1, k2, k3, k4 = _chain_keys(ch_d4)

    ds = PrefixDiskStore(tmp_path / "f2_disk", disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt = PrefixTree(byte_budget=64 << 20, chunk_tokens=256, disk_store=ds)
    ds.observe(k1, count=2)
    assert ds.put(
        chain_key=k4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=ch_d4,
        chunks=[(), (), (), _dummy_qsa(4.0)],
        snapshot=_dummy_snap(4.0),
        payload_bytes=1024,
        pin_session=True,
    )

    parent_k: str | None = None
    for d_idx in range(1, 6):
        parent_k = pt.insert(
            parent=parent_k,
            depth=d_idx,
            tokens=ch_d5[d_idx - 1],
            chunk=_dummy_qsa(5.0) if d_idx == 5 else (),
        )
        assert parent_k is not None
    k5 = parent_k
    assert pt.attach_snapshot(k5, _dummy_snap(5.0)) is True

    pre_keys, _ = pt.snapshot_known_keys()
    assert k1 not in pre_keys and k2 not in pre_keys and k3 not in pre_keys
    assert k4 in pre_keys  # intact `.pfxd` exists on disk
    assert k5 in pre_keys  # real RAM leaf

    # Publish a NEW intra-batch snapshot at placeholder depth d=2 (k2).
    assert pt.attach_snapshot(k2, _dummy_snap(2.0, extra_qsa=_dummy_qsa(2.0))) is True
    m2 = pt.match(p_d4, limit=512, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m2.reused_tokens == 512 and m2.disk_tokens == 0
    assert pt.preexisting_reused_tokens(m2, pre_keys) == 0

    # Pre-existing disk `.pfxd` at k4 still reports full 1024 pre-existing tokens.
    m4 = pt.match(p_d4, limit=1024, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m4.reused_tokens == 1024 and m4.disk_tokens == 1024
    assert pt.preexisting_reused_tokens(m4, pre_keys) == 1024

    # On a subsequent batch, k2 is now pre-existing because it holds a real RAM snapshot.
    post_keys, _ = pt.snapshot_known_keys()
    assert k2 in post_keys
    assert pt.preexisting_reused_tokens(m2, post_keys) == 512


def test_prefix_tree_spill_skips_orphaned_empty_ram_placeholder_chains_cpu(tmp_path: Path) -> None:
    """Finding 5: `_spill_segment_unlocked` / `flush_to_disk` must never write zero-payload `.pfxd` for orphaned placeholders."""
    base_1024 = _make_tokens(19, 1024)
    p_d5 = base_1024 + _make_tokens(29, 264)
    ch_d4 = _split_chunks(base_1024, 256)
    ch_d5 = _split_chunks(p_d5, 256)
    k1, _k2, _k3, k4 = _chain_keys(ch_d4)

    ds = PrefixDiskStore(tmp_path / "f5_disk", disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt = PrefixTree(byte_budget=64 << 20, chunk_tokens=256, disk_store=ds)
    ds.observe(k1, count=2)
    # Place an orphaned `.pfxs` sidecar at k4 (no `.pfxd`).
    assert ds.put_snapshot(
        chain_key=k4,
        first_chunk_key=k1,
        depth=4,
        chunk_tokens=256,
        tokens=ch_d4[-1],
        snapshot=_dummy_snap(4.0),
        payload_bytes=1024,
        total_tokens=1024,
        pin_session=True,
    )

    # Insert d=1..5 and then roll back leaf d=5, leaving orphaned empty RAM placeholders d=1..4 with 0 snapshots in RAM.
    keys_5: list[str] = []
    parent_k: str | None = None
    for d_idx in range(1, 6):
        parent_k = pt.insert(
            parent=parent_k,
            depth=d_idx,
            tokens=ch_d5[d_idx - 1],
            chunk=_dummy_qsa(5.0) if d_idx == 5 else (),
        )
        assert parent_k is not None
        keys_5.append(parent_k)
    assert pt.rollback_keys([keys_5[-1]]) == 1
    assert pt.node_count == 4 and pt.snapshot_count == 0

    written_before = ds.written_bytes
    assert pt.flush_to_disk() == 0
    assert ds.written_bytes == written_before
    assert ds.peek(k4) is None
    assert len(list((tmp_path / "f5_disk").glob("*.pfxd"))) == 0
    assert pt.has_snapshot(k4) is False

    # Valid QSA chain (empty parents d=1..4 + real leaf d=5 with snapshot) still spills cleanly!
    k5 = pt.insert(parent=k4, depth=5, tokens=ch_d5[4], chunk=_dummy_qsa(5.0))
    assert k5 is not None and pt.attach_snapshot(k5, _dummy_snap(5.0)) is True
    assert pt.flush_to_disk() == 1
    assert ds.peek(k5) is not None and ds.written_bytes > written_before


def test_prefix_tree_needs_snapshot_false_consistency_and_pin_tokens_skips_placeholders_cpu(tmp_path: Path) -> None:
    """Findings 6 & 7: `needs_snapshot=False` falls back consistently on corrupt `.pfxd`, and `pin_tokens` skips placeholders."""
    base_1024 = _make_tokens(19, 1024)
    p_d4 = base_1024 + _make_tokens(31, 24)
    p_d5 = base_1024 + _make_tokens(29, 264)
    ch_d4 = _split_chunks(base_1024, 256)
    ch_d5 = _split_chunks(p_d5, 256)
    keys_d4 = _chain_keys(ch_d4)
    k1, k2, _k3, k4 = keys_d4

    ds = PrefixDiskStore(tmp_path / "f67_disk", disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt = PrefixTree(byte_budget=64 << 20, chunk_tokens=256, disk_store=ds)
    ds.observe(k1, count=2)
    assert ds.put(
        chain_key=k4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=ch_d4,
        chunks=[(), (), (), _dummy_qsa(4.0)],
        snapshot=_dummy_snap(4.0),
        payload_bytes=1024,
        pin_session=True,
    )

    parent_k: str | None = None
    for d_idx in range(1, 6):
        parent_k = pt.insert(
            parent=parent_k,
            depth=d_idx,
            tokens=ch_d5[d_idx - 1],
            chunk=_dummy_qsa(5.0) if d_idx == 5 else (),
        )
        assert parent_k is not None
    k5 = parent_k
    assert pt.attach_snapshot(k5, _dummy_snap(5.0)) is True

    # Finding 6: corrupt `.pfxd` at k4 with `needs_snapshot=False` unlinks corrupt file and consistently returns
    # structural RAM keys on Call 1 and Call 2 (matching the missing-`.pfxd` / broken-parent-chain behavior).
    pfxd_path = tmp_path / "f67_disk" / f"{k4}.pfxd"
    raw = bytearray(pfxd_path.read_bytes())
    raw[PAGE_ALIGN + 8] ^= 0xFF
    pfxd_path.write_bytes(bytes(raw))
    corr0 = ds.disk_corruptions
    m_c1 = pt.match(p_d4, limit=1024, needs_snapshot=False)
    assert ds.disk_corruptions == corr0 + 1
    assert not pfxd_path.exists()
    assert m_c1.reused_tokens == 1024 and m_c1.disk_tokens == 0 and m_c1.keys == tuple(keys_d4)
    m_c2 = pt.match(p_d4, limit=1024, needs_snapshot=False)
    assert m_c2.reused_tokens == 1024 and m_c2.disk_tokens == 0 and m_c2.keys == tuple(keys_d4)

    # Finding 7: `pin_tokens` skips 0-byte empty RAM placeholders rather than pinning them.
    pin_miss = pt.pin_tokens(p_d5, breakpoint_tokens=1024)
    assert pin_miss.admitted is False and pin_miss.key is None and pin_miss.reason == "prefix_not_cached"

    # Once a real shallower d=2 RAM snapshot exists, `pin_tokens(..., breakpoint_tokens=1024)` skips empty d=3/d=4
    # and pins d=2 (k2), while `breakpoint_tokens=1280` walks past empty placeholders to pin d=5 (k5)!
    assert pt.attach_snapshot(k2, _dummy_snap(2.0, extra_qsa=_dummy_qsa(2.0))) is True
    pin_d2 = pt.pin_tokens(p_d5, breakpoint_tokens=1024)
    assert pin_d2.admitted is True and pin_d2.key == k2
    pin_d5 = pt.pin_tokens(p_d5, breakpoint_tokens=1280)
    assert pin_d5.admitted is True and pin_d5.key == k5
