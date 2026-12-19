"""fs-hgqz opt-in L1 BF16 codec wiring in PrefixTree, exercised with a fake 2x codec (no GPU)."""

from __future__ import annotations

import numpy as np
import pytest

from fast_shared import splitzip as sz
from fast_shared.prefix_tree import PrefixTree

_KIB = 1024
_ARR_ELEMS = 256 * _KIB  # 512 KiB of uint16 = exactly the codec's minimum array size


class _FakeZ:
    """Stands in for `SplitZipArray`: half the bytes, hydrates to the original array."""

    _is_ephemeral_gpu_pages = False

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = arr
        self.nbytes = arr.nbytes // 2
        self.released = False

    def hydrate(self) -> np.ndarray:
        return self.arr

    def release(self) -> None:
        self.released = True


class _FakeCodec:
    stats = {"arrays_compressed": 7}


class _Opaque:
    """Uncompressible payload leaf that tracks release (like `SparsePrefixPagesChunk`)."""

    _is_ephemeral_gpu_pages = False

    def __init__(self, nbytes: int) -> None:
        self.nbytes = nbytes
        self.released = False

    def release(self) -> None:
        self.released = True


def _is_big_array(x: object) -> bool:
    return isinstance(x, np.ndarray) and x.nbytes >= sz.MIN_ARRAY_BYTES


@pytest.fixture
def fake_codec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sz, "SplitZipCodec", _FakeCodec)
    monkeypatch.setattr(sz, "compress_payload", lambda payload, _codec: sz._map_leaves(payload, _FakeZ, _is_big_array))
    monkeypatch.setattr(
        sz, "hydrate_payload", lambda payload: sz._map_leaves(payload, _FakeZ.hydrate, lambda x: isinstance(x, _FakeZ))
    )


def _payload(i: int) -> tuple[np.ndarray, np.ndarray]:
    return np.full(_ARR_ELEMS, i, dtype=np.uint16), np.full(_ARR_ELEMS, i + 100, dtype=np.uint16)  # 1 MiB


def _toks(i: int) -> list[int]:
    return [i * 4 + j for j in range(4)]


def _chain(tree: PrefixTree, n: int) -> list[str | None]:
    keys: list[str | None] = []
    parent = None
    for d in range(1, n + 1):
        parent = tree.insert(parent=parent, tokens=_toks(d), depth=d, chunk=_payload(d))
        keys.append(parent)
        if parent is None:
            break
    return keys


def test_codec_off_returns_the_stored_payload_object_untouched() -> None:
    tree = PrefixTree(chunk_tokens=4, byte_budget=8 << 20)
    payload = _payload(1)
    assert tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=payload) is not None
    m = tree.match(_toks(1) + [0], needs_snapshot=False)
    assert m.chunks[0] is payload and "l1_splitzip_arrays_compressed" not in tree.stats()


def test_unknown_codec_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="l1_bf16_codec"):
        PrefixTree(chunk_tokens=4, byte_budget=1 << 20, l1_bf16_codec="zstd")


def test_accounting_uses_compressed_bytes_and_match_hydrates(fake_codec: None) -> None:
    tree = PrefixTree(chunk_tokens=4, byte_budget=8 << 20, l1_bf16_codec="splitzip")
    keys = _chain(tree, 3)
    assert all(keys)
    st = tree.stats()
    assert st["bytes_held"] == 3 * 512 * _KIB, "node bytes must be the compressed size (2 x 256 KiB per chunk)"
    assert st["l1_splitzip_arrays_compressed"] == 7
    m = tree.match(sum((_toks(d) for d in (1, 2, 3)), []) + [0], needs_snapshot=False)
    assert len(m.chunks) == 3
    for d, chunk in enumerate(m.chunks, 1):
        assert all(isinstance(a, np.ndarray) for a in chunk), "match() must hand back hydrated arrays"
        assert np.array_equal(chunk[0], _payload(d)[0]) and np.array_equal(chunk[1], _payload(d)[1])


def test_shrink_defers_the_eviction_cliff(fake_codec: None) -> None:
    budget = 3 << 20  # three raw chunks
    off = PrefixTree(chunk_tokens=4, byte_budget=budget)
    on = PrefixTree(chunk_tokens=4, byte_budget=budget, l1_bf16_codec="splitzip")
    keys_off, keys_on = _chain(off, 5), _chain(on, 5)
    assert keys_off[:3] == [k for k in keys_off[:3] if k] and keys_off[3] is None, "raw tree cannot hold a 4th chunk"
    assert all(keys_on) and len(keys_on) == 5, "2x-compressed tree holds all five"


def test_lazy_factory_is_not_called_when_even_the_best_case_cannot_fit(fake_codec: None) -> None:
    tree = PrefixTree(chunk_tokens=4, byte_budget=300 * _KIB, l1_bf16_codec="splitzip")
    calls: list[int] = []

    def factory() -> tuple[np.ndarray, np.ndarray]:
        calls.append(1)
        return _payload(1)

    assert tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=factory, byte_size=2 * 512 * _KIB) is None
    assert calls == [], "1 MiB / 1.4 = 748 KiB cannot fit 300 KiB: the factory must not run"


def test_lazy_factory_runs_once_and_stores_the_compressed_size(fake_codec: None) -> None:
    tree = PrefixTree(chunk_tokens=4, byte_budget=800 * _KIB, l1_bf16_codec="splitzip")
    calls: list[int] = []

    def factory() -> tuple[np.ndarray, np.ndarray]:
        calls.append(1)
        return _payload(1)

    assert tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=factory, byte_size=2 * 512 * _KIB) is not None
    assert calls == [1] and tree.stats()["bytes_held"] == 512 * _KIB


def test_regression_uncompressed_factory_payload_is_held_to_its_raw_size(fake_codec: None) -> None:
    """The early check uses a lower bound (600 KiB / 1.4); an uncompressible payload must still face its real size."""
    tree = PrefixTree(chunk_tokens=4, byte_budget=500 * _KIB, l1_bf16_codec="splitzip")
    leaf = _Opaque(600 * _KIB)
    assert tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=lambda: leaf, byte_size=600 * _KIB) is None
    assert tree.stats()["bytes_held"] == 0 and tree.stats()["node_count"] == 0
    assert leaf.released, "the tree owns factory products and must release them when admission fails"


def test_factory_payload_is_released_when_the_compressed_size_still_does_not_fit(fake_codec: None) -> None:
    # Budget clears the early lower bound (1012 KiB / 1.4 = 723 KiB) but not the real stored size (500 + 256 = 756 KiB).
    tree = PrefixTree(chunk_tokens=4, byte_budget=740 * _KIB, l1_bf16_codec="splitzip")
    leaf = _Opaque(500 * _KIB)
    big = np.zeros(_ARR_ELEMS, dtype=np.uint16)  # compresses 512 -> 256 KiB
    size = 1012 * _KIB
    assert tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=lambda: (big, leaf), byte_size=size) is None
    assert leaf.released and tree.stats()["bytes_held"] == 0


def test_eager_admission_failure_leaves_the_callers_payload_alone(fake_codec: None) -> None:
    tree = PrefixTree(chunk_tokens=4, byte_budget=100 * _KIB, l1_bf16_codec="splitzip")
    leaf = _Opaque(900 * _KIB)
    assert tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=(_payload(1), leaf)) is None
    assert not leaf.released, "on eager failure the caller still owns its payload"


def test_eviction_releases_compressed_leaves(fake_codec: None) -> None:
    tree = PrefixTree(chunk_tokens=4, byte_budget=1 << 20, l1_bf16_codec="splitzip")
    k1 = tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=_payload(1))
    assert k1 is not None
    stored = tree._nodes[k1].chunk
    assert all(isinstance(z, _FakeZ) for z in stored)
    tree.clear()
    assert all(z.released for z in stored), "clear() must release compressed leaves via the .release() protocol"


def test_failed_factory_admission_does_not_evict_live_nodes_and_releases_compressed_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: lower-bound check must be non-destructive; rejecting an uncompressible/over-budget factory chunk
    must neither evict healthy live nodes nor leak newly created compressed leaves."""
    created: list[_FakeZ] = []

    def _make_z(arr: np.ndarray) -> _FakeZ:
        z = _FakeZ(arr)
        created.append(z)
        return z

    monkeypatch.setattr(sz, "SplitZipCodec", _FakeCodec)
    monkeypatch.setattr(sz, "compress_payload", lambda payload, _codec: sz._map_leaves(payload, _make_z, _is_big_array))
    monkeypatch.setattr(
        sz, "hydrate_payload", lambda payload: sz._map_leaves(payload, _FakeZ.hydrate, lambda x: isinstance(x, _FakeZ))
    )

    # Budget = 1100 KiB: pinned = 400 KiB, unprotected sibling = 500 KiB + 100 KiB tail snapshot (bytes_held = 1000 KiB).
    # Factory declares 980 KiB: lower bound 980 / 1.4 = 700 KiB fits alongside 400 KiB pinned (400 + 700 <= 1100),
    # while real stored size is 256 KiB (compressed array) + 468 KiB (opaque) = 724 KiB (400 + 724 > 1100 -> reject).
    # Rejection must leave the live 500 KiB sibling AND its 100 KiB tail snapshot completely untouched.
    tree = PrefixTree(chunk_tokens=4, byte_budget=1100 * _KIB, max_pinned_ratio=0.50, l1_bf16_codec="splitzip")
    k_pin = tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=_Opaque(400 * _KIB))
    assert k_pin is not None and tree.pin_key(k_pin).admitted
    k_sib = tree.insert(parent=None, tokens=_toks(2), depth=1, chunk=_Opaque(500 * _KIB))
    assert k_sib is not None
    # Also attach a tail snapshot (100 KiB) to k_sib to verify Priority 1.5 is NOT triggered prematurely.
    assert tree.attach_snapshot(k_sib, _Opaque(100 * _KIB), is_tail_checkpoint=True)
    assert tree.stats()["bytes_held"] == 1000 * _KIB

    opaque = _Opaque(468 * _KIB)
    big = np.zeros(_ARR_ELEMS, dtype=np.uint16)  # 512 KiB -> 256 KiB compressed
    res = tree.insert(parent=None, tokens=_toks(3), depth=1, chunk=lambda: (big, opaque), byte_size=980 * _KIB)
    assert res is None
    assert k_sib in tree._nodes, "failed factory admission must NOT evict healthy sibling nodes"
    assert tree._nodes[k_sib].snapshot is not None, "failed factory admission must NOT drop tail snapshots"
    assert tree.stats()["evicted_nodes"] == 0 and tree.stats()["tail_snapshots_evicted"] == 0
    assert tree.stats()["bytes_held"] == 1000 * _KIB
    assert opaque.released, "factory-owned opaque leaf must be released on failure"
    assert len(created) == 1 and created[0].released, "newly created compressed leaf must be released on failure"


def test_failed_eager_admission_releases_only_compressed_leaves_and_fast_fails_oversize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eager insert must fail fast before compressing when oversize, and on post-compress failure must release
    only the newly created compressed leaves without touching caller-owned raw leaves."""
    created: list[_FakeZ] = []
    compress_calls = 0

    def _comp(payload, _codec):
        nonlocal compress_calls
        compress_calls += 1

        def _wrap(arr: np.ndarray) -> _FakeZ:
            z = _FakeZ(arr)
            created.append(z)
            return z

        return sz._map_leaves(payload, _wrap, _is_big_array)

    monkeypatch.setattr(sz, "SplitZipCodec", _FakeCodec)
    monkeypatch.setattr(sz, "compress_payload", _comp)
    monkeypatch.setattr(
        sz, "hydrate_payload", lambda payload: sz._map_leaves(payload, _FakeZ.hydrate, lambda x: isinstance(x, _FakeZ))
    )

    # 1. Oversize fast-fail: 1024 KiB / 1.4 = 731 KiB > 300 KiB budget -> must NOT call compress_payload at all.
    tiny = PrefixTree(chunk_tokens=4, byte_budget=300 * _KIB, l1_bf16_codec="splitzip")
    assert tiny.insert(parent=None, tokens=_toks(1), depth=1, chunk=_payload(1)) is None
    assert compress_calls == 0

    # 2. Post-compress reject: passes lower bound (1012 / 1.4 = 722 <= 740) but real stored size (500 + 256 = 756) > 740.
    tree = PrefixTree(chunk_tokens=4, byte_budget=740 * _KIB, l1_bf16_codec="splitzip")
    leaf = _Opaque(500 * _KIB)
    big = np.zeros(_ARR_ELEMS, dtype=np.uint16)  # 512 KiB -> 256 KiB
    assert tree.insert(parent=None, tokens=_toks(2), depth=1, chunk=(big, leaf)) is None
    assert compress_calls == 1
    assert not leaf.released, "caller still owns raw leaf on eager failure"
    assert len(created) == 1 and created[0].released, "newly created compressed leaf must be released on eager failure"


def test_authority_tiers_and_tail_eviction_interop_with_l1_codec(fake_codec: None) -> None:
    """Wave 3 fs-34pk 3-tier authority eviction and fs-n20i Priority 1.5 tail eviction use compressed L1 accounting."""
    # Budget = 1600 KiB: holds two compressed 512 KiB nodes (1024 KiB) + one 300 KiB tail snapshot = 1324 KiB.
    tree = PrefixTree(chunk_tokens=4, byte_budget=1600 * _KIB, max_pinned_ratio=0.50, l1_bf16_codec="splitzip")
    k_prot = tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=_payload(1), authority_tier="protected")
    k_dem = tree.insert(parent=None, tokens=_toks(2), depth=1, chunk=_payload(2), authority_tier="demoted")
    assert k_prot is not None and k_dem is not None
    assert tree.stats()["bytes_held"] == 1024 * _KIB
    assert tree.pinned_bytes_held == 512 * _KIB, "pinned accounting must reflect compressed L1 bytes"
    assert tree.attach_snapshot(k_dem, _Opaque(300 * _KIB), is_tail_checkpoint=True)
    assert tree.stats()["bytes_held"] == 1324 * _KIB

    # Insert a 3rd compressed 512 KiB chunk (needs 512 KiB; 1324 + 512 = 1836 > 1600):
    # Priority 1.5 drops the 300 KiB tail snapshot first -> 1024 + 512 = 1536 <= 1600 -> keeps BOTH nodes!
    k_norm = tree.insert(parent=None, tokens=_toks(3), depth=1, chunk=_payload(3), authority_tier="normal")
    assert k_norm is not None
    assert tree.stats()["tail_snapshots_evicted"] == 1
    assert k_dem in tree._nodes and k_prot in tree._nodes and k_norm in tree._nodes
    assert tree.stats()["bytes_held"] == 1536 * _KIB

    # Insert a 4th compressed 512 KiB chunk: tiered Priority 3 must evict `demoted` (k_dem) before `normal`/`protected`.
    dem_stored = tree._nodes[k_dem].chunk
    k_new = tree.insert(parent=None, tokens=_toks(4), depth=1, chunk=_payload(4), authority_tier="normal")
    assert k_new is not None
    assert k_dem not in tree._nodes and k_prot in tree._nodes and k_norm in tree._nodes
    assert tree.stats()["authority_evicted_demoted"] == 1
    assert all(z.released for z in dem_stored), "tiered eviction must release evicted compressed leaves"


def test_disk_spill_reports_hydrated_payload_bytes(fake_codec: None) -> None:
    """When spilling compressed L1 nodes to PrefixDiskStore, `payload_bytes` must reflect the hydrated chunks."""
    recorded: list[int] = []

    class _FakeDisk:
        min_disk_tokens = 4
        entry_count = 0

        def observe(self, *_a, **_kw) -> None:
            pass

        def contains(self, _k: str) -> bool:
            return False

        def peek(self, _k: str):
            return None

        def peek_snapshot(self, _k: str):
            return None

        def is_chain_intact(self, _k: str) -> bool:
            return False

        def put(self, *, payload_bytes: int, chunks, **_kw) -> bool:
            assert all(isinstance(a, np.ndarray) for ch in chunks for a in ch), "chunks must be hydrated"
            recorded.append(payload_bytes)
            return True

    tree = PrefixTree(chunk_tokens=4, byte_budget=8 << 20, disk_store=_FakeDisk(), l1_bf16_codec="splitzip")
    assert tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=_payload(1)) is not None
    assert tree.bytes_held == 512 * _KIB  # compressed in L1 RAM
    assert tree.flush_to_disk() == 1
    assert recorded == [1024 * _KIB], "disk store payload_bytes must be hydrated raw bytes (1 MiB), not L1 512 KiB"


class _MemoryDiskStore:
    """Minimal in-memory `PrefixDiskStore` stub for pure-CPU hybrid disk+RAM & parent-spill tests."""

    def __init__(self, *, min_disk_tokens: int = 4) -> None:
        self.min_disk_tokens = min_disk_tokens
        self.entries: dict[str, dict] = {}
        self.put_calls = 0

    @property
    def entry_count(self) -> int:
        return len(self.entries)

    def observe(self, *_a, **_kw) -> None:
        pass

    def pin_session(self, *_a, **_kw) -> None:
        pass

    def contains(self, k: str) -> bool:
        return k in self.entries

    def peek(self, k: str):
        from types import SimpleNamespace

        e = self.entries.get(k)
        return None if e is None else SimpleNamespace(**e)

    def peek_snapshot(self, _k: str):
        return None

    def is_chain_intact(self, k: str) -> bool:
        cur = k
        while cur in self.entries:
            parent = self.entries[cur]["parent_chain_key"]
            if parent == "root":
                return True
            cur = parent
        return False

    def collect_chain_keys(self, k: str) -> list:
        from types import SimpleNamespace

        out = []
        cur = k
        while cur in self.entries:
            e = self.entries[cur]
            out.append(SimpleNamespace(**e))
            cur = e["parent_chain_key"]
            if cur == "root":
                out.reverse()
                return out
        return []

    def get(self, k: str, *, load_snapshot: bool = True):
        from types import SimpleNamespace

        e = self.entries.get(k)
        if e is None:
            return None
        return SimpleNamespace(
            tokens=tuple(e["tokens"]),
            chunks=tuple(e["chunks"]),
            snapshot=e["snapshot"] if load_snapshot else None,
        )

    def put(
        self,
        *,
        chain_key: str,
        parent_chain_key: str,
        first_chunk_key: str,
        start_depth: int,
        end_depth: int,
        chunk_tokens: int,
        tokens,
        chunks,
        snapshot,
        payload_bytes: int,
        sessions=None,
    ) -> bool:
        self.put_calls += 1
        self.entries[chain_key] = {
            "chain_key": chain_key,
            "parent_chain_key": parent_chain_key,
            "first_chunk_key": first_chunk_key,
            "start_depth": start_depth,
            "end_depth": end_depth,
            "chunk_tokens": chunk_tokens,
            "tokens": tuple(tokens),
            "chunks": tuple(chunks),
            "snapshot": snapshot,
            "has_snapshot": snapshot is not None,
            "payload_bytes": payload_bytes,
            "sessions": sessions,
        }
        return True


def test_disk_backed_failed_admission_does_not_spill_or_evict_parent(fake_codec: None) -> None:
    """Regression (R1 P1-1): when `disk_store` is attached and post-compression `stored_size` exceeds `byte_budget`
    or `byte_budget - pinned_floor`, `_ensure_room` must NOT destructively spill & evict `parent` before returning None."""
    # Case 1: stored_size (800 KiB uncompressible) > byte_budget (700 KiB), even though 800 / 1.4 = 571 <= 700.
    ds = _MemoryDiskStore()
    tree = PrefixTree(chunk_tokens=4, byte_budget=700 * _KIB, disk_store=ds, l1_bf16_codec="splitzip")
    k1 = tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=_Opaque(400 * _KIB))
    assert k1 is not None
    leaf800 = _Opaque(800 * _KIB)
    assert tree.insert(parent=k1, tokens=_toks(2), depth=2, chunk=lambda: leaf800, byte_size=800 * _KIB) is None
    assert k1 in tree._nodes, "parent must stay resident in L1 RAM when child cannot fit byte_budget"
    assert ds.put_calls == 0 and tree.evicted_nodes == 0
    assert leaf800.released

    # Case 2: stored_size (800 KiB) <= byte_budget (1000 KiB), but pinned_floor (300 KiB) + 800 > 1000.
    ds2 = _MemoryDiskStore()
    tree2 = PrefixTree(
        chunk_tokens=4, byte_budget=1000 * _KIB, max_pinned_ratio=0.50, disk_store=ds2, l1_bf16_codec="splitzip"
    )
    k_pin = tree2.insert(parent=None, tokens=_toks(1), depth=1, chunk=_Opaque(300 * _KIB))
    assert k_pin is not None and tree2.pin_key(k_pin).admitted
    k_par = tree2.insert(parent=None, tokens=_toks(2), depth=1, chunk=_Opaque(400 * _KIB))
    assert k_par is not None
    leaf800_b = _Opaque(800 * _KIB)
    assert tree2.insert(parent=k_par, tokens=_toks(3), depth=2, chunk=leaf800_b) is None
    assert k_par in tree2._nodes, "parent must NOT be spilled when pinned_floor + stored_size > byte_budget"
    assert ds2.put_calls == 0 and tree2.evicted_nodes == 0 and not leaf800_b.released


def test_over_budget_parent_spill_and_hybrid_disk_plus_compressed_ram_match(fake_codec: None) -> None:
    """Over-budget chain spills compressed parent to disk (hydrated) and matches disk ancestor + compressed RAM child."""
    ds = _MemoryDiskStore()
    # Budget = 900 KiB: holds one compressed 512 KiB chunk, NOT two (1024 > 900).
    tree = PrefixTree(chunk_tokens=4, byte_budget=900 * _KIB, disk_store=ds, l1_bf16_codec="splitzip")
    k1 = tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=_payload(1))
    assert k1 is not None and tree.bytes_held == 512 * _KIB
    k2 = tree.insert(parent=k1, tokens=_toks(2), depth=2, chunk=_payload(2))
    assert k2 is not None
    assert k1 not in tree._nodes and k2 in tree._nodes, "parent spilled to disk; child compressed in RAM"
    assert ds.put_calls == 1 and ds.entries[k1]["payload_bytes"] == 1024 * _KIB
    assert tree.bytes_held == 512 * _KIB
    m = tree.match(_toks(1) + _toks(2) + [0], needs_snapshot=False)
    assert m.reused_tokens == 8 and m.disk_tokens == 4 and len(m.chunks) == 2
    for d, ch in enumerate(m.chunks, 1):
        assert all(isinstance(a, np.ndarray) for a in ch)
        assert np.array_equal(ch[0], _payload(d)[0]) and np.array_equal(ch[1], _payload(d)[1])


def test_can_fit_lower_bound_with_disk_store_and_pinned_ancestor(fake_codec: None) -> None:
    """When `disk_store` is attached and `parent` is pinned, lower bound accounts for pinned ancestor without evicting."""
    ds = _MemoryDiskStore()
    tree = PrefixTree(
        chunk_tokens=4, byte_budget=1000 * _KIB, max_pinned_ratio=0.50, disk_store=ds, l1_bf16_codec="splitzip"
    )
    k_pin = tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=_Opaque(450 * _KIB))
    assert k_pin is not None and tree.pin_key(k_pin).admitted
    calls: list[int] = []

    def _fac():
        calls.append(1)
        return _Opaque(900 * _KIB)

    # 900 / 1.4 = 642 KiB; pinned ancestor 450 + 642 = 1092 > 1000 -> must reject early without running factory!
    assert tree.insert(parent=k_pin, tokens=_toks(2), depth=2, chunk=_fac, byte_size=900 * _KIB) is None
    assert calls == [] and ds.put_calls == 0 and k_pin in tree._nodes


def test_factory_and_eager_exception_paths_release_owned_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression (R1 P1-2): exceptions after `chunk()` or `compress_payload()` must release tree-owned leaves."""
    created: list[_FakeZ] = []
    fail_compress = False

    def _comp(payload, _codec):
        if fail_compress:
            raise RuntimeError("boom-compress")

        def _wrap(arr: np.ndarray) -> _FakeZ:
            z = _FakeZ(arr)
            created.append(z)
            return z

        return sz._map_leaves(payload, _wrap, _is_big_array)

    monkeypatch.setattr(sz, "SplitZipCodec", _FakeCodec)
    monkeypatch.setattr(sz, "compress_payload", _comp)
    monkeypatch.setattr(
        sz, "hydrate_payload", lambda payload: sz._map_leaves(payload, _FakeZ.hydrate, lambda x: isinstance(x, _FakeZ))
    )

    tree = PrefixTree(chunk_tokens=4, byte_budget=2 << 20, l1_bf16_codec="splitzip")

    # 1. Factory byte_size mismatch (ValueError) must release factory-owned payload.
    leaf1 = _Opaque(600 * _KIB)
    with pytest.raises(ValueError, match="byte_size mismatch"):
        tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=lambda: leaf1, byte_size=550 * _KIB)
    assert leaf1.released

    # 2. Exception inside compress_payload must release factory-owned payload.
    fail_compress = True
    leaf2 = _Opaque(600 * _KIB)
    with pytest.raises(RuntimeError, match="boom-compress"):
        tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=lambda: leaf2, byte_size=600 * _KIB)
    assert leaf2.released
    fail_compress = False

    # 3. Exception inside _make_room after compress_payload must release compressed leaves (and NOT eager raw leaf).
    class _BoomDisk(_MemoryDiskStore):
        def put(self, **_kw) -> bool:
            raise OSError("disk-io-boom")

    tree_boom = PrefixTree(chunk_tokens=4, byte_budget=800 * _KIB, disk_store=_BoomDisk(), l1_bf16_codec="splitzip")
    k_old = tree_boom.insert(parent=None, tokens=_toks(1), depth=1, chunk=_Opaque(600 * _KIB))
    assert k_old is not None
    raw_leaf = _Opaque(200 * _KIB)
    big = np.zeros(_ARR_ELEMS, dtype=np.uint16)  # 512 KiB -> 256 KiB; total stored = 456 KiB triggers spill of k_old
    created.clear()
    with pytest.raises(OSError, match="disk-io-boom"):
        tree_boom.insert(parent=None, tokens=_toks(2), depth=1, chunk=(big, raw_leaf))
    assert not raw_leaf.released, "eager raw leaf still belongs to caller"
    assert len(created) == 1 and created[0].released, "newly created compressed leaf must be released on exception"


def test_duplicate_insert_on_compressed_node_skips_recompression(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def _comp(payload, _codec):
        nonlocal calls
        calls += 1
        return sz._map_leaves(payload, _FakeZ, _is_big_array)

    monkeypatch.setattr(sz, "SplitZipCodec", _FakeCodec)
    monkeypatch.setattr(sz, "compress_payload", _comp)
    monkeypatch.setattr(
        sz, "hydrate_payload", lambda payload: sz._map_leaves(payload, _FakeZ.hydrate, lambda x: isinstance(x, _FakeZ))
    )
    tree = PrefixTree(chunk_tokens=4, byte_budget=8 << 20, l1_bf16_codec="splitzip")
    k1 = tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=_payload(1))
    assert k1 is not None and calls == 1
    stored_chunk = tree._nodes[k1].chunk
    dup_opaque = _Opaque(1024 * _KIB)
    k1_dup = tree.insert(parent=None, tokens=_toks(1), depth=1, chunk=dup_opaque)
    assert k1_dup == k1 and calls == 1, "duplicate insert must not re-compress"
    assert tree._nodes[k1].chunk is stored_chunk and dup_opaque.released
