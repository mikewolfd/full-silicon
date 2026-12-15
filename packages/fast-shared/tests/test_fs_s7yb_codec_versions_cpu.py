"""Pure-CPU tests for `fs-s7yb`: unified quantized `codec_versions` header map in `PrefixDiskStore`."""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
from pathlib import Path
import statistics
import struct
import time
import zlib

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import prefix_disk as pd
from fast_shared.gdn_cache import DeltaSlotSnapshot
from fast_shared.kv_quant import QuantizedKVCache
from fast_shared.prefix_disk import (
    CODEC_VERSIONS,
    EF4_GEOMETRY_TAG,
    PAGE_ALIGN,
    PrefixDiskStore,
    _PREAMBLE_FMT,
    _PREAMBLE_SIZE,
    register_codec_version,
)
from fast_shared.prefix_tree import ROOT_KEY, chain_key
from fast_shared.qsa_indexer_32b import QSAIndexer32BSnapshot


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    prev = mx.default_device()
    if os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _read_header(path: Path) -> tuple[dict[str, object], bytes]:
    raw = path.read_bytes()
    hdr_len = struct.unpack(_PREAMBLE_FMT, raw[:_PREAMBLE_SIZE])[3]
    hdr_bytes = raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_len]
    return json.loads(hdr_bytes.decode("utf-8")), hdr_bytes


def _rewrite_header(path: Path, mutator) -> None:
    raw = bytearray(path.read_bytes())
    magic, version, flags, hdr_len, c_off, c_len, s_off, s_len, c_crc, s_crc, _hdr_crc = struct.unpack(
        _PREAMBLE_FMT, raw[:_PREAMBLE_SIZE]
    )
    hdr = json.loads(bytes(raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_len]).decode("utf-8"))
    mutator(hdr)
    new_hdr_bytes = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert _PREAMBLE_SIZE + len(new_hdr_bytes) <= c_off
    pre_no_crc = struct.pack(
        "<8sIIIQQQQII", magic, version, flags, len(new_hdr_bytes), c_off, c_len, s_off, s_len, c_crc, s_crc
    )
    new_crc = zlib.crc32(new_hdr_bytes, zlib.crc32(pre_no_crc) & 0xFFFFFFFF) & 0xFFFFFFFF
    raw[:_PREAMBLE_SIZE] = pre_no_crc + struct.pack("<I", new_crc)
    raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + len(new_hdr_bytes)] = new_hdr_bytes
    raw[_PREAMBLE_SIZE + len(new_hdr_bytes) : c_off] = bytes(c_off - _PREAMBLE_SIZE - len(new_hdr_bytes))
    path.write_bytes(bytes(raw))


def _make_key(seed: int) -> tuple[str, list[list[int]]]:
    rows = [[seed * 10000 + i * 256 + j for j in range(256)] for i in range(4)]
    k = ROOT_KEY
    for row in rows:
        k = chain_key(k, row)
    return k, rows


def _make_store(root: Path) -> PrefixDiskStore:
    return PrefixDiskStore(root, disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True)


def _sample_payloads() -> dict[str, tuple[str, object]]:
    rng = np.random.default_rng(707)
    k_in = mx.array(rng.standard_normal((1, 2, 128, 128)).astype(np.float32)).astype(mx.bfloat16)
    v_in = mx.array(rng.standard_normal((1, 2, 128, 128)).astype(np.float32)).astype(mx.bfloat16)
    q4_cache = QuantizedKVCache(bits=4, group_size=64, use_quarot=True, n_sinks=8, n_hot=16, page_size=16)
    q4_cache.write(k_in, v_in)
    q8_cache = QuantizedKVCache(bits=8, group_size=64, use_quarot=False, n_sinks=0, n_hot=0)
    q8_cache.write(k_in, v_in)

    ef4_snap = DeltaSlotSnapshot(
        kind="gdn_i8ef4",
        conv=mx.zeros((1, 3, 16), dtype=mx.bfloat16),
        rec=(
            mx.zeros((1, 2, 16, 32), dtype=mx.int8),
            mx.ones((1, 2, 16, 1), dtype=mx.bfloat16),
            mx.zeros((1, 2, 16, 8), dtype=mx.uint16),
        ),
    )
    blk32_snap = DeltaSlotSnapshot(
        kind="gdn_i8",
        conv=mx.zeros((1, 3, 16), dtype=mx.bfloat16),
        rec=(
            mx.zeros((1, 2, 16, 32), dtype=mx.int8),
            mx.ones((1, 2, 16, 1), dtype=mx.bfloat16),
        ),
    )
    unlabeled_blk32 = (
        (
            mx.zeros((1, 3, 16), dtype=mx.bfloat16),
            mx.zeros((1, 2, 16, 32), dtype=mx.int8),
            mx.ones((1, 2, 16, 1), dtype=mx.bfloat16),
        ),
    )
    idx32 = QSAIndexer32BSnapshot(
        mode="rb2_112_32b",
        compress_ratio=4,
        jensen_beta=0.0,
        axis_mode="pc1",
        cal_blocks=8,
        seed=13,
        n_blocks=16,
        calibrated=True,
        keys_u64=mx.array(rng.integers(0, 1 << 60, size=(1, 16, 4), dtype=np.uint64)),
    )
    return {
        "gdn_int8_ef4_dc": ("gdn_int8_ef4", ef4_snap),
        "gdn_int8_blk32_dc": ("gdn_int8_blk32", blk32_snap),
        "gdn_int8_blk32_unlabeled": ("gdn_int8_blk32", unlabeled_blk32),
        "gdn_int8_blk32_genrm": (
            "gdn_int8_blk32",
            (mx.zeros((1, 2, 16, 32), dtype=mx.int8), mx.ones((1, 2, 16, 1), dtype=mx.bfloat16), mx.float32),
        ),
        "kv_q4_quarot_win": ("kv_q4_quarot", q4_cache.extract_window_payload(0, 128)),
        "kv_q4_quarot_raw": ("kv_q4_quarot", (b"q4_quarot",) + q4_cache.slice_quantized(0, 128)),
        "kv_q4_quarot_str": ("kv_q4_quarot", ("kv_qwin", "q4_quarot", 128, q4_cache.extract_window_payload(0, 128))),
        "kv_q8_raw": ("kv_q8", (b"q8",) + q8_cache.slice_quantized(0, 128)),
        "kv_q8_str": ("kv_q8", ("kv_q", "q8", 128) + q8_cache.slice_quantized(0, 128)),
        "qsa_idx32_snap": ("qsa_idx32_snap", idx32),
    }


@pytest.mark.parametrize("ext_kind", ("pfxd", "pfxs"))
def test_all_quantized_payloads_stamp_and_roundtrip_cpu(tmp_path: Path, ext_kind: str) -> None:
    store = _make_store(tmp_path / ext_kind)
    payloads = _sample_payloads()
    for i, (label, (codec_key, payload)) in enumerate(payloads.items(), start=1):
        k, rows = _make_key(i)
        if ext_kind == "pfxd":
            assert store.put(
                chain_key=k,
                parent_chain_key=ROOT_KEY,
                first_chunk_key=chain_key(ROOT_KEY, rows[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows,
                chunks=[payload, (), (), ()],
            ), label
            path = store.root_dir / f"{k}.pfxd"
        else:
            assert store.put_snapshot(
                chain_key=k,
                first_chunk_key=k,
                depth=4,
                chunk_tokens=256,
                tokens=rows[0],
                snapshot=payload,
            ), label
            path = store.root_dir / f"{k}.pfxs"

        hdr, hdr_bytes = _read_header(path)
        cv = hdr.get("codec_versions")
        assert isinstance(cv, dict), f"{label}: missing codec_versions"
        assert cv == {codec_key: CODEC_VERSIONS[codec_key]}, f"{label}: got {cv!r}"
        if codec_key == "gdn_int8_ef4":
            assert hdr.get("ef4_geom") == EF4_GEOMETRY_TAG
        else:
            assert "ef4_geom" not in hdr

        # Header JSON delta strictly < 100 B when adding codec_versions
        hdr_without = {hk: hv for hk, hv in hdr.items() if hk != "codec_versions"}
        delta = len(hdr_bytes) - len(json.dumps(hdr_without, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
        assert 0 < delta < 100, f"{label}: header delta {delta} >= 100 B"

        if ext_kind == "pfxd":
            assert store.get(k) is not None, label
        else:
            assert store.get_snapshot(k) is not None, label


def test_combined_qwen4_header_delta_under_100b_and_qsa_snap_modes_cpu(tmp_path: Path) -> None:
    from fast_qwen4.qsa import QSASnapshot

    store = _make_store(tmp_path / "q4_combined")
    rng = np.random.default_rng(19)
    idx32 = QSAIndexer32BSnapshot(
        mode="composed_jensen_32b",
        compress_ratio=4,
        jensen_beta=0.5,
        axis_mode="mu",
        cal_blocks=4,
        seed=3,
        n_blocks=8,
        calibrated=False,
    )
    qsa_q4 = QSASnapshot(
        k=(
            mx.zeros((1, 8, 2, 16), dtype=mx.uint32),
            mx.ones((1, 8, 2, 2), dtype=mx.bfloat16),
            mx.zeros((1, 8, 2, 2), dtype=mx.bfloat16),
        ),
        v=(
            mx.zeros((1, 8, 2, 16), dtype=mx.uint32),
            mx.ones((1, 8, 2, 2), dtype=mx.bfloat16),
            mx.zeros((1, 8, 2, 2), dtype=mx.bfloat16),
        ),
        index_keys=mx.zeros((1, 0, 128), dtype=mx.bfloat16),
        positions=mx.zeros((1, 8, 3), dtype=mx.int32),
        pooled_keys=mx.zeros((1, 0, 128), dtype=mx.bfloat16),
        kv_mode="q4_quarot",
        indexer_32b=idx32,
    )
    ef4 = DeltaSlotSnapshot(
        kind="gdn_i8ef4",
        conv=mx.zeros((1, 3, 16), dtype=mx.bfloat16),
        rec=(
            mx.zeros((1, 2, 16, 32), dtype=mx.int8),
            mx.ones((1, 2, 16, 1), dtype=mx.bfloat16),
            mx.zeros((1, 2, 16, 8), dtype=mx.uint16),
        ),
    )
    k, rows = _make_key(101)
    assert store.put(
        chain_key=k,
        first_chunk_key=chain_key(ROOT_KEY, rows[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=rows,
        chunks=[(), (), (), (qsa_q4,)],
        snapshot=(ef4,),
    )
    hdr, hdr_bytes = _read_header(store.root_dir / f"{k}.pfxd")
    assert hdr["codec_versions"] == {
        "gdn_int8_ef4": EF4_GEOMETRY_TAG,
        "kv_q4_quarot": CODEC_VERSIONS["kv_q4_quarot"],
        "qsa_idx32_snap": CODEC_VERSIONS["qsa_idx32_snap"],
    }
    hdr_without = {hk: hv for hk, hv in hdr.items() if hk != "codec_versions"}
    delta = len(hdr_bytes) - len(json.dumps(hdr_without, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    assert delta < 100

    # QSASnapshot kv_mode="q8" without indexer_32b stamps only kv_q8
    qsa_q8 = QSASnapshot(
        k=mx.zeros((1, 8, 2, 16), dtype=mx.uint32),
        v=mx.zeros((1, 8, 2, 16), dtype=mx.uint32),
        index_keys=mx.zeros((1, 0, 128), dtype=mx.bfloat16),
        positions=mx.zeros((1, 8, 3), dtype=mx.int32),
        pooled_keys=mx.zeros((1, 0, 128), dtype=mx.bfloat16),
        kv_mode="q8",
        indexer_32b=None,
    )
    k2, rows2 = _make_key(102)
    assert store.put_snapshot(
        chain_key=k2, first_chunk_key=k2, depth=4, chunk_tokens=256, tokens=rows2[0], snapshot=qsa_q8
    )
    hdr2, _ = _read_header(store.root_dir / f"{k2}.pfxs")
    assert hdr2["codec_versions"] == {"kv_q8": CODEC_VERSIONS["kv_q8"]}

    # Unquantized QSASnapshot kv_mode="bf16" adds 0 bytes (no codec_versions key)
    qsa_bf16 = QSASnapshot(
        k=mx.array(rng.standard_normal((1, 8, 2, 16)).astype(np.float32)).astype(mx.bfloat16),
        v=mx.array(rng.standard_normal((1, 8, 2, 16)).astype(np.float32)).astype(mx.bfloat16),
        index_keys=mx.zeros((1, 0, 128), dtype=mx.bfloat16),
        positions=mx.zeros((1, 8, 3), dtype=mx.int32),
        pooled_keys=mx.zeros((1, 0, 128), dtype=mx.bfloat16),
        kv_mode="bf16",
    )
    k3, rows3 = _make_key(103)
    assert store.put_snapshot(
        chain_key=k3, first_chunk_key=k3, depth=4, chunk_tokens=256, tokens=rows3[0], snapshot=qsa_bf16
    )
    hdr3, _ = _read_header(store.root_dir / f"{k3}.pfxs")
    assert "codec_versions" not in hdr3
    assert "ef4_geom" not in hdr3


@pytest.mark.parametrize("mode", ("mutate", "remove_key", "drop_map", "bad_type"))
def test_fail_closed_on_missing_or_mutated_codec_version_live_and_scan_cpu(tmp_path: Path, mode: str) -> None:
    payloads = _sample_payloads()
    for via_scan in (False, True):
        store = _make_store(tmp_path / f"{mode}_{int(via_scan)}")
        expected_rejects = 0
        for i, (label, (codec_key, payload)) in enumerate(payloads.items(), start=1):
            k, rows = _make_key(200 + i)
            assert store.put(
                chain_key=k,
                first_chunk_key=chain_key(ROOT_KEY, rows[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows,
                chunks=[payload, (), (), ()],
            )
            p = store.root_dir / f"{k}.pfxd"

            def _mut(hdr: dict[str, object], ck: str = codec_key) -> None:
                if mode == "mutate":
                    hdr["codec_versions"][ck] = "stale_v0"  # type: ignore[index]
                elif mode == "remove_key":
                    hdr["codec_versions"].pop(ck, None)  # type: ignore[union-attr]
                elif mode == "drop_map":
                    hdr.pop("codec_versions", None)
                    if ck == "gdn_int8_ef4":
                        # Stripping both codec_versions and ef4_geom drops the sole EF4 version tag.
                        hdr.pop("ef4_geom", None)
                elif mode == "bad_type":
                    hdr["codec_versions"] = ["not-a-dict"]

            _rewrite_header(p, _mut)
            expected_rejects += 1
            if not via_scan:
                before_c = store.disk_corruptions
                before_m = store.disk_misses
                assert store.get(k) is None, f"{label} ({mode}) should fail closed"
                assert not p.exists(), f"{label} ({mode}) should be unlinked"
                assert store.disk_corruptions == before_c + 1
                assert store.disk_misses == before_m + 1

        if via_scan:
            store2 = _make_store(store.root_dir)
            assert store2.disk_corruptions == expected_rejects
            assert store2.entry_count == 0
            assert list(store.root_dir.glob("*.pfxd")) == []


def test_mixed_kv_win_q4_and_q8_rejects_partial_tag_drop_cpu(tmp_path: Path) -> None:
    """When a segment mixes `kv_win_v1` (q4_quarot) and `(b'q8', ...)`, dropping only `kv_q4_quarot` fails closed."""
    store = _make_store(tmp_path / "mixed_kv")
    rng = np.random.default_rng(42)
    k_in = mx.array(rng.standard_normal((1, 2, 128, 128)).astype(np.float32)).astype(mx.bfloat16)
    v_in = mx.array(rng.standard_normal((1, 2, 128, 128)).astype(np.float32)).astype(mx.bfloat16)
    # Non-default group_size=32 also round-trips cleanly.
    q4_cache = QuantizedKVCache(bits=4, group_size=32, use_quarot=True, n_sinks=8, n_hot=16, page_size=16)
    q4_cache.write(k_in, v_in)
    q8_cache = QuantizedKVCache(bits=8, group_size=32, use_quarot=False, n_sinks=0, n_hot=0)
    q8_cache.write(k_in, v_in)

    k, rows = _make_key(301)
    assert store.put(
        chain_key=k,
        first_chunk_key=chain_key(ROOT_KEY, rows[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=rows,
        chunks=[q4_cache.extract_window_payload(0, 128), (b"q8",) + q8_cache.slice_quantized(0, 128), (), ()],
    )
    p = store.root_dir / f"{k}.pfxd"
    hdr, _ = _read_header(p)
    assert hdr["codec_versions"] == {"kv_q4_quarot": "v1", "kv_q8": "v1"}
    assert store.get(k) is not None

    _rewrite_header(p, lambda h: h["codec_versions"].pop("kv_q4_quarot"))
    assert store.get(k) is None and not p.exists()
    assert store.disk_corruptions == 1

    # Snapshot `.pfxs` live mutation & unknown future codec on unquantized entry also fail closed.
    k_s, rows_s = _make_key(302)
    snap_blk = _sample_payloads()["gdn_int8_blk32_dc"][1]
    assert store.put_snapshot(
        chain_key=k_s, first_chunk_key=k_s, depth=4, chunk_tokens=256, tokens=rows_s[0], snapshot=snap_blk
    )
    ps = store.root_dir / f"{k_s}.pfxs"
    _rewrite_header(ps, lambda h: h["codec_versions"].__setitem__("gdn_int8_blk32", "v99"))
    assert store.get_snapshot(k_s) is None and not ps.exists()
    assert store.disk_corruptions == 2

    k_u, rows_u = _make_key(303)
    assert store.put_snapshot(
        chain_key=k_u,
        first_chunk_key=k_u,
        depth=4,
        chunk_tokens=256,
        tokens=rows_u[0],
        snapshot=mx.zeros((4, 4), dtype=mx.bfloat16),
    )
    pu = store.root_dir / f"{k_u}.pfxs"
    _rewrite_header(pu, lambda h: h.__setitem__("codec_versions", {"future_unknown_codec": "v1"}))
    assert store.get_snapshot(k_u) is None and not pu.exists()
    assert store.disk_corruptions == 3


def test_legacy_ef4_geom_and_unquantized_backward_compat_cpu(tmp_path: Path) -> None:
    """Pre-`fs-s7yb` PFXD0001 files with `ef4_geom='1.00_c15'` (no `codec_versions`) and BF16/FP32 load cleanly."""
    store = _make_store(tmp_path / "compat")
    ef4_snap = DeltaSlotSnapshot(
        kind="gdn_i8ef4",
        conv=mx.zeros((1, 3, 16), dtype=mx.bfloat16),
        rec=(
            mx.zeros((1, 2, 16, 32), dtype=mx.int8),
            mx.ones((1, 2, 16, 1), dtype=mx.bfloat16),
            mx.zeros((1, 2, 16, 8), dtype=mx.uint16),
        ),
    )
    raw_snap = DeltaSlotSnapshot(
        kind="gdn_raw",
        conv=mx.zeros((1, 3, 16), dtype=mx.bfloat16),
        rec=mx.zeros((1, 2, 16, 32), dtype=mx.float32),
    )
    k_ef4, rows_ef4 = _make_key(401)
    k_raw, rows_raw = _make_key(402)
    k_ef4_bad, rows_bad = _make_key(403)
    k_ef4_kv, rows_mix = _make_key(404)

    assert store.put_snapshot(
        chain_key=k_ef4, first_chunk_key=k_ef4, depth=4, chunk_tokens=256, tokens=rows_ef4[0], snapshot=ef4_snap
    )
    assert store.put_snapshot(
        chain_key=k_raw, first_chunk_key=k_raw, depth=4, chunk_tokens=256, tokens=rows_raw[0], snapshot=raw_snap
    )
    assert store.put_snapshot(
        chain_key=k_ef4_bad,
        first_chunk_key=k_ef4_bad,
        depth=4,
        chunk_tokens=256,
        tokens=rows_bad[0],
        snapshot=ef4_snap,
    )
    rng = np.random.default_rng(5)
    q8_cache = QuantizedKVCache(bits=8, group_size=64, use_quarot=False)
    q8_cache.write(
        mx.array(rng.standard_normal((1, 2, 64, 64)).astype(np.float32)).astype(mx.bfloat16),
        mx.array(rng.standard_normal((1, 2, 64, 64)).astype(np.float32)).astype(mx.bfloat16),
    )
    assert store.put(
        chain_key=k_ef4_kv,
        first_chunk_key=chain_key(ROOT_KEY, rows_mix[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=rows_mix,
        chunks=[(b"q8",) + q8_cache.slice_quantized(0, 64), (), (), ()],
        snapshot=ef4_snap,
    )

    # Simulate legacy PFXD0001 files: no `codec_versions` key at all.
    _rewrite_header(store.root_dir / f"{k_ef4}.pfxs", lambda h: h.pop("codec_versions", None))
    p_bad = store.root_dir / f"{k_ef4_bad}.pfxs"
    _rewrite_header(p_bad, lambda h: (h.pop("codec_versions", None), h.__setitem__("ef4_geom", "0.95_14")))
    p_mix = store.root_dir / f"{k_ef4_kv}.pfxd"
    _rewrite_header(p_mix, lambda h: h.pop("codec_versions", None))

    store2 = _make_store(store.root_dir)
    assert store2.get_snapshot(k_ef4) is not None
    assert store2.get_snapshot(k_raw) is not None
    assert store2.get_snapshot(k_ef4_bad) is None and not p_bad.exists()
    # Legacy ef4_geom does NOT excuse a missing kv_q8 codec version in the same file.
    assert store2.get(k_ef4_kv) is None and not p_mix.exists()
    assert store2.disk_corruptions == 2


def test_extensible_future_gdn_codecs_and_version_bump_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_versions = dict(pd.CODEC_VERSIONS)
    orig_markers = dict(pd._CODEC_STRING_MARKERS)
    monkeypatch.setattr(pd, "CODEC_VERSIONS", dict(orig_versions))
    monkeypatch.setattr(pd, "_CODEC_STRING_MARKERS", dict(orig_markers))

    store = _make_store(tmp_path / "ext")
    fovea_snap = DeltaSlotSnapshot(kind="gdn_fovea", conv=None, rec=mx.zeros((1, 2, 4, 32), dtype=mx.int8))
    log12_snap = DeltaSlotSnapshot(kind="log_int12_blk32", conv=None, rec=mx.zeros((1, 2, 4, 32), dtype=mx.int8))

    # Unregistered future codecs cannot be stamped silently.
    k0, rows0 = _make_key(500)
    with pytest.raises(ValueError, match="Unregistered quantized codec"):
        store.put_snapshot(
            chain_key=k0, first_chunk_key=k0, depth=4, chunk_tokens=256, tokens=rows0[0], snapshot=fovea_snap
        )

    register_codec_version("gdn_fovea", "v1")
    register_codec_version("gdn_log_int12_blk32", "v1")
    assert store.put_snapshot(
        chain_key=k0, first_chunk_key=k0, depth=4, chunk_tokens=256, tokens=rows0[0], snapshot=fovea_snap
    )
    k1, rows1 = _make_key(501)
    assert store.put_snapshot(
        chain_key=k1, first_chunk_key=k1, depth=4, chunk_tokens=256, tokens=rows1[0], snapshot=log12_snap
    )
    assert _read_header(store.root_dir / f"{k0}.pfxs")[0]["codec_versions"] == {"gdn_fovea": "v1"}
    assert _read_header(store.root_dir / f"{k1}.pfxs")[0]["codec_versions"] == {"gdn_log_int12_blk32": "v1"}
    assert store.get_snapshot(k0) is not None
    assert store.get_snapshot(k1) is not None

    # Bumping the active version or unloading the codec turns prior files into clean misses.
    register_codec_version("gdn_fovea", "v2")
    pd.CODEC_VERSIONS.pop("gdn_log_int12_blk32")
    store2 = _make_store(store.root_dir)
    assert store2.get_snapshot(k0) is None
    assert store2.get_snapshot(k1) is None
    assert store2.disk_corruptions == 2


def test_unknown_kv_win_and_bytearray_tags_fovea_tuple_and_non_string_cv_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown kv_win_v1/7-tuple tags, bytearray tags, (`gdn_fovea`, c, s), marker TypeError, and non-str values."""
    monkeypatch.setattr(pd, "CODEC_VERSIONS", dict(pd.CODEC_VERSIONS))
    monkeypatch.setattr(pd, "_CODEC_STRING_MARKERS", dict(pd._CODEC_STRING_MARKERS))

    def _replace_payload_bytes(path: Path, old: bytes, new: bytes) -> None:
        assert len(old) == len(new)
        raw = bytearray(path.read_bytes())
        magic, version, flags, hdr_len, c_off, c_len, s_off, s_len, _c_crc, s_crc, _hdr_crc = struct.unpack(
            _PREAMBLE_FMT, raw[:_PREAMBLE_SIZE]
        )
        sec = bytes(raw[c_off : c_off + c_len])
        assert old in sec
        sec2 = sec.replace(old, new, 1)
        raw[c_off : c_off + c_len] = sec2
        new_c_crc = zlib.crc32(sec2) & 0xFFFFFFFF
        hdr_bytes = bytes(raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_len])
        pre_no_crc = struct.pack(
            "<8sIIIQQQQII", magic, version, flags, hdr_len, c_off, c_len, s_off, s_len, new_c_crc, s_crc
        )
        new_hdr_crc = zlib.crc32(hdr_bytes, zlib.crc32(pre_no_crc) & 0xFFFFFFFF) & 0xFFFFFFFF
        raw[:_PREAMBLE_SIZE] = pre_no_crc + struct.pack("<I", new_hdr_crc)
        path.write_bytes(bytes(raw))

    rng = np.random.default_rng(123)
    k_in = mx.array(rng.standard_normal((1, 2, 64, 64)).astype(np.float32)).astype(mx.bfloat16)
    v_in = mx.array(rng.standard_normal((1, 2, 64, 64)).astype(np.float32)).astype(mx.bfloat16)
    q4_cache = QuantizedKVCache(bits=4, group_size=64, use_quarot=True, n_sinks=8, n_hot=16, page_size=16)
    q4_cache.write(k_in, v_in)
    q8_cache = QuantizedKVCache(bits=8, group_size=64, use_quarot=False)
    q8_cache.write(k_in, v_in)
    q4_win = q4_cache.extract_window_payload(0, 64)
    q8_slice = q8_cache.slice_quantized(0, 64)
    bad_win = (b"kv_win_v1", b"q2_future:4:64:8:16:16:1", q4_win[2])
    bad_empty_win = (b"kv_win_v1", b"q2_future:4:64:8:16:16:1", ())

    with _make_store(tmp_path / "strict") as store:
        # 1. Unknown kv_win_v1 prefix rejected on put() (solo, empty, and mixed with kv_q8), writing 0 files.
        for seed, chunks in (
            (700, [bad_win, (), (), ()]),
            (701, [bad_empty_win, (), (), ()]),
            (702, [bad_win, (b"q8",) + q8_slice, (), ()]),
            (703, [(b"q2_future",) + q8_slice, (), (), ()]),
            (704, [(b"quant",) + q8_slice, (), (), ()]),
            (705, [(memoryview(b"q2_future"),) + q8_slice, (), (), ()]),
        ):
            k, rows = _make_key(seed)
            with pytest.raises(ValueError, match="Unknown"):
                store.put(
                    chain_key=k,
                    first_chunk_key=chain_key(ROOT_KEY, rows[0]),
                    start_depth=1,
                    end_depth=4,
                    chunk_tokens=256,
                    tokens=rows,
                    chunks=chunks,
                )
            assert not (store.root_dir / f"{k}.pfxd").exists()

        # 2. Tampered on-disk kv_win_v1 prefix (solo & mixed with kv_q8) and 7-tuple tag fail closed on get().
        for seed, chunks, old_b, new_b in (
            (710, [q4_win, (), (), ()], b"q4_quarot", b"q2_future"),
            (711, [q4_win, (b"q8",) + q8_slice, (), ()], b"q4_quarot", b"q2_future"),
            (712, [(b"q4_quarot",) + q4_cache.slice_quantized(0, 64), (), (), ()], b"q4_quarot", b"q2_future"),
        ):
            k, rows = _make_key(seed)
            assert store.put(
                chain_key=k,
                first_chunk_key=chain_key(ROOT_KEY, rows[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows,
                chunks=chunks,
            )
            p = store.root_dir / f"{k}.pfxd"
            _replace_payload_bytes(p, old_b, new_b)
            before_c = store.disk_corruptions
            assert store.get(k) is None and not p.exists()
            assert store.disk_corruptions == before_c + 1

        # 3. _stamp_header_codec_versions fails closed on unlabeled KV schema when codec_hints omit KV mode.
        enc = pd._SectionEncoder()
        win_schema = enc.encode(q4_win)
        with pytest.raises(ValueError, match="missing recognized codec mode tag"):
            pd._stamp_header_codec_versions({}, chunks_schema=win_schema, snap_schema=None, codec_hints=set())

        # 4. bytearray tags for 7-tuple and kv_win_v1 stamp, round-trip, and fail closed when dropped.
        ba_q8 = (bytearray(b"q8"),) + q8_slice
        ba_win = (bytearray(b"kv_win_v1"), bytearray(q4_win[1]), q4_win[2])
        for seed, payload, expected_cv in (
            (720, ba_q8, {"kv_q8": "v1"}),
            (721, ba_win, {"kv_q4_quarot": "v1"}),
        ):
            k, rows = _make_key(seed)
            assert store.put(
                chain_key=k,
                first_chunk_key=chain_key(ROOT_KEY, rows[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows,
                chunks=[payload, (), (), ()],
            )
            p = store.root_dir / f"{k}.pfxd"
            assert _read_header(p)[0]["codec_versions"] == expected_cv
            assert store.get(k) is not None
            _rewrite_header(p, lambda h: h.pop("codec_versions", None))
            assert store.get(k) is None and not p.exists()

        # 5. (`gdn_fovea`, c_i8, s_bf16) and 4-tuple with EF4 must inspect vals[0] instead of skipping `gdn_fovea`.
        c_i8 = mx.zeros((1, 2, 16, 32), dtype=mx.int8)
        s_bf16 = mx.ones((1, 2, 16, 1), dtype=mx.bfloat16)
        e_u16 = mx.zeros((1, 2, 16, 8), dtype=mx.uint16)
        kf1, rf1 = _make_key(730)
        kf2, rf2 = _make_key(731)
        for k, rows, tup in ((kf1, rf1, ("gdn_fovea", c_i8, s_bf16)), (kf2, rf2, ("gdn_fovea", c_i8, s_bf16, e_u16))):
            with pytest.raises(ValueError, match="Unregistered quantized codec 'gdn_fovea'"):
                store.put_snapshot(
                    chain_key=k, first_chunk_key=k, depth=4, chunk_tokens=256, tokens=rows[0], snapshot=tup
                )
        register_codec_version("gdn_fovea", "v1")
        assert store.put_snapshot(
            chain_key=kf1,
            first_chunk_key=kf1,
            depth=4,
            chunk_tokens=256,
            tokens=rf1[0],
            snapshot=("gdn_fovea", c_i8, s_bf16),
        )
        assert _read_header(store.root_dir / f"{kf1}.pfxs")[0]["codec_versions"] == {
            "gdn_fovea": "v1",
            "gdn_int8_blk32": "v1",
        }
        assert store.put_snapshot(
            chain_key=kf2,
            first_chunk_key=kf2,
            depth=4,
            chunk_tokens=256,
            tokens=rf2[0],
            snapshot=("gdn_fovea", c_i8, s_bf16, e_u16),
        )
        assert _read_header(store.root_dir / f"{kf2}.pfxs")[0]["codec_versions"] == {
            "gdn_fovea": "v1",
            "gdn_int8_ef4": EF4_GEOMETRY_TAG,
        }

        # 6. register_codec_version rejects bare str/bytes markers with TypeError (no 1-char marker pollution).
        markers_before = dict(pd._CODEC_STRING_MARKERS)
        for bad_m in ("gdn_fovea", b"gdn_fovea", bytearray(b"gdn_fovea")):
            with pytest.raises(TypeError, match="sequence of strings"):
                register_codec_version("gdn_fovea", "v1", markers=bad_m)  # type: ignore[arg-type]
        assert pd._CODEC_STRING_MARKERS == markers_before

        # 7. Non-string / bool / None values in codec_versions fail closed.
        for seed, bad_val in ((740, 1), (741, True), (742, None)):
            k, rows = _make_key(seed)
            assert store.put(
                chain_key=k,
                first_chunk_key=chain_key(ROOT_KEY, rows[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows,
                chunks=[(b"q8",) + q8_slice, (), (), ()],
            )
            p = store.root_dir / f"{k}.pfxd"
            _rewrite_header(p, lambda h, bv=bad_val: h["codec_versions"].__setitem__("kv_q8", bv))
            before_c = store.disk_corruptions
            assert store.get(k) is None and not p.exists()
            assert store.disk_corruptions == before_c + 1


def test_scan_existing_64_files_validation_overhead_budget_cpu(tmp_path: Path) -> None:
    """Header codec validation must add <= 0.05 ms/file (median over 50 rounds) across 64 files."""
    headers: list[dict[str, object]] = []
    with _make_store(tmp_path / "perf64") as store:
        payload = _sample_payloads()["gdn_int8_ef4_dc"][1]
        for i in range(64):
            k, rows = _make_key(600 + i)
            assert store.put_snapshot(
                chain_key=k, first_chunk_key=k, depth=4, chunk_tokens=256, tokens=rows[0], snapshot=payload
            )
            hdr, _ = _read_header(store.root_dir / f"{k}.pfxs")
            headers.append(hdr)
        assert (store.root_dir / f"{k}.pfxs").stat().st_size % PAGE_ALIGN == 0

    for h in headers:
        pd._validate_header_codec_versions(h, has_snap=True)
    round_ms_per_file: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        for h in headers:
            pd._validate_header_codec_versions(h, has_snap=True)
        round_ms_per_file.append((time.perf_counter() - t0) * 1000.0 / len(headers))
    median_ms_per_file = statistics.median(round_ms_per_file)
    assert median_ms_per_file < 0.05, f"Validation median {median_ms_per_file:.4f} ms/file (> 0.05 ms/file)"
