"""Pure-CPU tests for `fs-lpq4` Arm A: persistent staging/pools, spanning-blob bypass, and direct `mx.cpu` alloc."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import mmap
import os
from pathlib import Path
import struct
import threading
import zlib

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import prefix_disk as pd
from fast_shared.prefix_disk import (
    BLOB_ALIGN,
    PAGE_ALIGN,
    PrefixDiskStore,
    _PREAMBLE_FMT,
    _PREAMBLE_SIZE,
)
from fast_shared.prefix_tree import ROOT_KEY, chain_key


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    prev = mx.default_device()
    if os.environ.get("FAST_SILICON_CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_key(seed: int) -> tuple[str, list[list[int]]]:
    rows = [[seed * 10000 + i * 256 + j for j in range(256)] for i in range(4)]
    k = ROOT_KEY
    for row in rows:
        k = chain_key(k, row)
    return k, rows


def _assert_mx_bit_exact(a: mx.array, b: mx.array, label: str = "") -> None:
    assert isinstance(a, mx.array) and isinstance(b, mx.array), label
    assert a.dtype == b.dtype and a.shape == b.shape, f"{label}: {(a.dtype, a.shape)} != {(b.dtype, b.shape)}"
    if a.size == 0:
        return
    au = mx.contiguous(a).reshape(-1).view(mx.uint8)
    bu = mx.contiguous(b).reshape(-1).view(mx.uint8)
    mx.eval(au, bu)  # guard: allow-eval
    assert bool(mx.array_equal(au, bu).item()), f"{label}: bit mismatch"


def _pfxd_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith(("pfxd_io", "pfxd_crc"))]


def _baseline_read_single_window(path: Path) -> tuple[object, object]:
    """Reference decode via `_AlignedPosixIOBackend` in a single large staging window (no spanning/direct path)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        raw = path.read_bytes()
        _, _, flags, hdr_len, c_off, c_len, s_off, s_len, c_crc, s_crc, _ = struct.unpack(
            _PREAMBLE_FMT, raw[:_PREAMBLE_SIZE]
        )
        hdr = json.loads(raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_len].decode("utf-8"))
        big_stage_sz = pd._align_up(max(c_len, s_len, PAGE_ALIGN) + PAGE_ALIGN, PAGE_ALIGN)
        stage = mmap.mmap(-1, big_stage_sz)
        mx_out: list[mx.array] = []
        try:
            chunks_obj = None
            if c_len > 0:
                c_blobs, _ = pd._stream_read_section(
                    fd, c_off, c_len, c_crc, hdr["chunks_schema"], stage, big_stage_sz, mx_out
                )
                _, chunks_obj = pd._reconstruct_from_schema(hdr["chunks_schema"], c_blobs, [0])
            snap_obj = None
            if flags & pd._FLAG_HAS_SNAPSHOT:
                s_blobs, _ = pd._stream_read_section(
                    fd, s_off, s_len, s_crc, hdr["snapshot_schema"], stage, big_stage_sz, mx_out
                )
                snap_obj = pd._reconstruct_from_schema(hdr["snapshot_schema"], s_blobs, [0])
            if mx_out:
                mx.eval(*mx_out)  # guard: allow-eval
            return chunks_obj, snap_obj
        finally:
            stage.close()
    finally:
        os.close(fd)


def test_spanning_blob_roundtrip_mixed_codecs_empty_and_parity_cpu(tmp_path: Path) -> None:
    """Spanning blobs (>2x stage_size), empty blobs, mixed raw + LoomKV + StateTier + RHT-128, and 0.0 ULP parity."""
    stage_sz = 64 * 1024
    rng = np.random.default_rng(20261215)

    # Smooth BF16 matrix (>2x stage_size) so LoomKV compresses it when available.
    bf16_smooth = mx.array((rng.standard_normal((1, 4, 256, 128)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    # Raw spanning MLX tensors (>2.5x and >3x stage_size) across dtypes, incl. odd unaligned length.
    raw_f32_big = mx.array(rng.standard_normal((1, 1, 256, 200)).astype(np.float32))  # 204,800 B (>3x 64 KiB)
    raw_u32_big = mx.array(rng.integers(0, 1 << 32, size=(42000,), dtype=np.uint32))  # 168,000 B (>2.5x 64 KiB)
    raw_u8_odd = mx.array(rng.integers(0, 256, size=(2 * stage_sz + 137,), dtype=np.uint8))  # unaligned length
    # Small straddling raw mx + raw np + bytes + bytearray + empty blobs.
    raw_np_big = rng.standard_normal((40000,)).astype(np.float32)  # 160,000 B
    raw_bytes_big = rng.bytes(2 * stage_sz + 19)
    raw_ba_big = bytearray(rng.bytes(stage_sz + 333))
    small_odd_u8 = mx.array(rng.integers(0, 256, size=(17,), dtype=np.uint8))
    empty_mx = mx.zeros((1, 0, 16), dtype=mx.bfloat16)
    empty_np = np.empty((0,), dtype=np.float32)

    # StateTier snapshot: Layer 0 lossless FP32, Layer 1+ StateTier-compressed spanning (>2x stage_size when raw,
    # and >stage_size when compressed: 1*4*128*256 int8 = 131,072 B).
    gdn_l0 = mx.array(rng.standard_normal((1, 2, 64, 128)).astype(np.float32))
    gdn_l1 = mx.array(rng.standard_normal((1, 8, 128, 128)).astype(np.float32))  # 512 KiB FP32 -> 128 KiB int8

    k1, rows1 = _make_key(1)
    chunks = [
        (empty_mx, empty_np, b"", bytearray(), small_odd_u8, raw_f32_big),
        (raw_u32_big, raw_u8_odd),
        (raw_np_big, raw_bytes_big, raw_ba_big),
        (bf16_smooth,),
    ]
    with PrefixDiskStore(
        tmp_path / "mixed_st",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
        bf16_codec="auto",
        loomkv_min_bytes=16 * 1024,
        snapshot_codec="statetier_vint8",
    ) as store:
        assert store.put(
            chain_key=k1,
            first_chunk_key=chain_key(ROOT_KEY, rows1[0]),
            start_depth=1,
            end_depth=4,
            chunk_tokens=256,
            tokens=rows1,
            chunks=chunks,
            snapshot=(gdn_l0, gdn_l1),
        )
        assert store.statetier_encoded_tensors >= 1

        # Record sequential read extents: every read must be strictly ascending, <= stage_sz, and PAGE_ALIGN-aligned.
        seen_reads: list[tuple[int, int]] = []
        orig_read = pd._DEFAULT_IO_BACKEND.read_aligned

        def _spy_read(fd: int, buf: object, nbytes: int, file_off: int) -> int:
            seen_reads.append((file_off, nbytes))
            return orig_read(fd, buf, nbytes, file_off)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(pd._DEFAULT_IO_BACKEND, "read_aligned", _spy_read)
            loaded = store.get(k1, load_snapshot=True)

        assert loaded is not None
        assert store.spanning_mx_blobs >= 3
        assert store.spanning_direct_windows >= 3
        assert store.statetier_decoded_tensors >= 1
        if store.loomkv_encoded_tensors > 0:
            assert store.loomkv_decoded_tensors == store.loomkv_encoded_tensors

        for off, n in seen_reads:
            assert (off % PAGE_ALIGN) == 0 and (n % PAGE_ALIGN) == 0 and 0 < n <= stage_sz

        # Verify strictly ascending, contiguous sequential offsets within each section (no striping).
        raw_hdr = (store.root_dir / f"{k1}.pfxd").read_bytes()[:_PREAMBLE_SIZE]
        _, _, _, _, c_off, c_len, s_off, s_len, _, _, _ = struct.unpack(_PREAMBLE_FMT, raw_hdr)
        c_reads = [(off, n) for off, n in seen_reads if c_off <= off < s_off]
        s_reads = [(off, n) for off, n in seen_reads if off >= s_off]
        assert len(c_reads) >= 4 and len(s_reads) >= 2
        for sec_start, sec_len, sec_reads in ((c_off, c_len, c_reads), (s_off, s_len, s_reads)):
            cursor = sec_start
            for off, n in sec_reads:
                assert off == cursor, f"Non-sequential read in section: got {off}, expected {cursor}"
                cursor += n
            assert cursor == sec_start + pd._align_up(sec_len, PAGE_ALIGN)

        # 0.0 ULP parity against single-window `_AlignedPosixIOBackend` reference read.
        ref_chunks, ref_snap = _baseline_read_single_window(store.root_dir / f"{k1}.pfxd")
        assert loaded.chunks[0][0].shape == (1, 0, 16) and loaded.chunks[0][0].size == 0
        assert loaded.chunks[0][1].shape == (0,)
        assert loaded.chunks[0][2] == b"" and type(loaded.chunks[0][3]) is bytearray and loaded.chunks[0][3] == b""
        _assert_mx_bit_exact(loaded.chunks[0][4], small_odd_u8, "small_odd_u8")
        _assert_mx_bit_exact(loaded.chunks[0][5], raw_f32_big, "raw_f32_big")
        _assert_mx_bit_exact(loaded.chunks[1][0], raw_u32_big, "raw_u32_big")
        _assert_mx_bit_exact(loaded.chunks[1][1], raw_u8_odd, "raw_u8_odd")
        assert np.array_equal(loaded.chunks[2][0].view(np.uint8), raw_np_big.view(np.uint8))
        assert loaded.chunks[2][1] == raw_bytes_big
        assert type(loaded.chunks[2][2]) is bytearray and loaded.chunks[2][2] == raw_ba_big
        _assert_mx_bit_exact(loaded.chunks[3][0], bf16_smooth, "bf16_smooth")
        _assert_mx_bit_exact(loaded.chunks[3][0], ref_chunks[3][0], "bf16_smooth_vs_ref")  # type: ignore[index]
        _assert_mx_bit_exact(loaded.snapshot[0], ref_snap[0], "gdn_l0_vs_ref")  # type: ignore[index]
        _assert_mx_bit_exact(loaded.snapshot[1], ref_snap[1], "gdn_l1_vs_ref")  # type: ignore[index]

    # RHT-128 resting snapshot + spanning raw mx blob (when `_state_codec_neon` is installed).
    if pd._import_state_codec() is not None:
        k2, rows2 = _make_key(2)
        with PrefixDiskStore(
            tmp_path / "mixed_rht",
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            pin_session=True,
            io_chunk_bytes=stage_sz,
            snapshot_codec="rht128_vint8_g32_fp16",
        ) as store_r:
            assert store_r.put_snapshot(
                chain_key=k2,
                first_chunk_key=k2,
                depth=4,
                chunk_tokens=256,
                tokens=rows2[0],
                snapshot=(gdn_l0, gdn_l1, raw_f32_big),
            )
            got_r = store_r.get_snapshot(k2)
            assert got_r is not None
            _, ref_r = _baseline_read_single_window(store_r.root_dir / f"{k2}.pfxs")
            for idx in range(3):
                _assert_mx_bit_exact(got_r[idx], ref_r[idx], f"rht[{idx}]")  # type: ignore[index]


def test_exact_boundary_offset_zero_and_all_empty_and_unaligned_schema_cpu(tmp_path: Path) -> None:
    """Exact offset-0 + boundary-aligned spanning blob, empty section, and non-64B-aligned schema offsets."""
    stage_sz = 32 * 1024
    rng = np.random.default_rng(77)

    # 1. Exact offset-0 and exact 3 * stage_size boundary in `.pfxs`
    exact_arr = mx.array(rng.standard_normal((3 * stage_sz // 4,)).astype(np.float32))
    k_ex, rows_ex = _make_key(10)
    k_emp, rows_emp = _make_key(11)
    with PrefixDiskStore(
        tmp_path / "edge",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
    ) as store:
        assert store.put_snapshot(
            chain_key=k_ex, first_chunk_key=k_ex, depth=4, chunk_tokens=256, tokens=rows_ex[0], snapshot=exact_arr
        )
        got = store.get_snapshot(k_ex)
        assert got is not None
        assert store.spanning_direct_windows == 3
        _assert_mx_bit_exact(got, exact_arr, "exact_0_3x")

        # 1b. Exact blob == stage_size (boundary-aligned and straddling a window boundary) + raw bf16/f16/i32 spanning
        eq_arr = mx.array(rng.integers(0, 256, size=(stage_sz,), dtype=np.uint8))
        k_eq, rows_eq = _make_key(12)
        assert store.put_snapshot(
            chain_key=k_eq, first_chunk_key=k_eq, depth=4, chunk_tokens=256, tokens=rows_eq[0], snapshot=eq_arr
        )
        got_eq = store.get_snapshot(k_eq)
        assert got_eq is not None
        _assert_mx_bit_exact(got_eq, eq_arr, "exact_1x")

        filler = mx.zeros((stage_sz // 2,), dtype=mx.uint8)
        k_eq_str, rows_eq_str = _make_key(13)
        assert store.put_snapshot(
            chain_key=k_eq_str,
            first_chunk_key=k_eq_str,
            depth=4,
            chunk_tokens=256,
            tokens=rows_eq_str[0],
            snapshot=(filler, eq_arr),
        )
        got_eq_str = store.get_snapshot(k_eq_str)
        assert got_eq_str is not None
        _assert_mx_bit_exact(got_eq_str[1], eq_arr, "straddle_1x")

        raw_bf16 = mx.array(rng.integers(0, 65536, size=(stage_sz + 13,), dtype=np.uint16)).view(mx.bfloat16)
        raw_f16 = mx.array(rng.standard_normal((stage_sz + 19,)).astype(np.float16))
        raw_i32 = mx.array(rng.integers(-1 << 30, 1 << 30, size=(stage_sz // 2 + 11,), dtype=np.int32))
        with PrefixDiskStore(
            tmp_path / "edge_raw_dtypes",
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            pin_session=True,
            io_chunk_bytes=stage_sz,
            bf16_codec="none",
        ) as raw_store:
            k_dt, rows_dt = _make_key(14)
            assert raw_store.put_snapshot(
                chain_key=k_dt,
                first_chunk_key=k_dt,
                depth=4,
                chunk_tokens=256,
                tokens=rows_dt[0],
                snapshot=(raw_bf16, raw_f16, raw_i32),
            )
            got_dt = raw_store.get_snapshot(k_dt)
            assert got_dt is not None
            assert raw_store.loomkv_encoded_tensors == 0 and raw_store.spanning_direct_windows >= 3
            _assert_mx_bit_exact(got_dt[0], raw_bf16, "raw_bf16")
            _assert_mx_bit_exact(got_dt[1], raw_f16, "raw_f16")
            _assert_mx_bit_exact(got_dt[2], raw_i32, "raw_i32")

        # 1c. Partial os.preadv (returning <= 4096 B per call) loops cleanly with zero BufferError
        if hasattr(os, "preadv"):
            real_preadv = os.preadv
            partial_calls = 0

            def _partial_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
                nonlocal partial_calls
                partial_calls += 1
                first = buffers[0]
                cap = min(4096, len(first))
                sub = first[:cap]
                try:
                    return real_preadv(fd, [sub], offset)
                finally:
                    sub.release()

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(os, "preadv", _partial_preadv)
                got_p = store.get_snapshot(k_ex)
            assert got_p is not None and partial_calls >= (3 * stage_sz) // 4096
            _assert_mx_bit_exact(got_p, exact_arr, "partial_preadv")

        # 2. All-empty / zero-byte snapshot (section_len == 0)
        assert store.put_snapshot(
            chain_key=k_emp,
            first_chunk_key=k_emp,
            depth=4,
            chunk_tokens=256,
            tokens=rows_emp[0],
            snapshot=(b"", bytearray(), mx.zeros((0,), dtype=mx.uint8)),
        )
        got_e = store.get_snapshot(k_emp)
        assert got_e is not None and got_e[0] == b"" and got_e[1] == b"" and got_e[2].size == 0

    # 3. Synthetic unaligned offset (not divisible by PAGE_ALIGN or BLOB_ALIGN) and unaligned length
    u8_data = rng.bytes(2 * stage_sz + 37)
    f32_data = rng.bytes(2 * stage_sz + 44)
    off1 = 17
    off2 = off1 + len(u8_data) + 3  # 20 mod 64, 4-byte aligned for float32
    sec_len = off2 + len(f32_data)
    aligned = pd._align_up(sec_len, PAGE_ALIGN)
    buf = bytearray(aligned)
    buf[off1 : off1 + len(u8_data)] = u8_data
    buf[off2 : off2 + len(f32_data)] = f32_data
    expected_crc = zlib.crc32(bytes(buf[:sec_len])) & 0xFFFFFFFF
    p = tmp_path / "unaligned.bin"
    p.write_bytes(bytes(buf))
    schema = {
        "__t": "tup",
        "v": [
            {"__t": "mx", "dt": "uint8", "sh": [len(u8_data)], "o": off1, "n": len(u8_data)},
            {"__t": "mx", "dt": "float32", "sh": [len(f32_data) // 4], "o": off2, "n": len(f32_data)},
        ],
    }
    stage = mmap.mmap(-1, stage_sz)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        mx_out: list[mx.array] = []
        stats: dict[str, int] = {}
        blobs, read_n = pd._stream_read_section(fd, 0, sec_len, expected_crc, schema, stage, stage_sz, mx_out, stats)
        assert read_n == aligned
        assert stats.get("spanning_direct_windows", 0) == 0  # unaligned offsets must skip direct preadv safely
        assert stats.get("spanning_mx_blobs", 0) == 2
        if mx_out:
            mx.eval(*mx_out)  # guard: allow-eval
        assert memoryview(blobs[0]).tobytes() == u8_data
        assert memoryview(blobs[1].view(mx.uint8)).tobytes() == f32_data

        # 4. Overlapping malformed schema (two blobs sharing identical range) also skips direct preadv cleanly
        overlap_off = BLOB_ALIGN
        overlap_schema = {
            "__t": "tup",
            "v": [
                {"__t": "mx", "dt": "uint8", "sh": [2 * stage_sz], "o": overlap_off, "n": 2 * stage_sz},
                {"__t": "mx", "dt": "uint8", "sh": [2 * stage_sz], "o": overlap_off, "n": 2 * stage_sz},
            ],
        }
        stats_ov: dict[str, int] = {}
        mx_out2: list[mx.array] = []
        blobs_ov, _ = pd._stream_read_section(
            fd, 0, sec_len, expected_crc, overlap_schema, stage, stage_sz, mx_out2, stats_ov
        )
        assert stats_ov.get("spanning_direct_windows", 0) == 0
        mx.eval(*mx_out2)  # guard: allow-eval
        expected_slice = bytes(buf[overlap_off : overlap_off + 2 * stage_sz])
        assert memoryview(blobs_ov[0]).tobytes() == expected_slice
        assert memoryview(blobs_ov[1]).tobytes() == expected_slice
    finally:
        os.close(fd)
        stage.close()


def test_fail_closed_crc32_corruption_inside_spanning_blob_and_truncation_cpu(tmp_path: Path) -> None:
    """Bit-flips in head, middle direct-read, and tail windows of a spanning blob fail closed with zero BufferError."""
    stage_sz = 32 * 1024
    rng = np.random.default_rng(99)
    big = mx.array(rng.integers(0, 256, size=(4 * stage_sz + 123,), dtype=np.uint8))

    with PrefixDiskStore(
        tmp_path / "crc",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
    ) as store:
        for seed, flip_rel in ((20, 16), (21, 2 * stage_sz + 500), (22, 4 * stage_sz + 50)):
            k, rows = _make_key(seed)
            assert store.put(
                chain_key=k,
                first_chunk_key=chain_key(ROOT_KEY, rows[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows,
                chunks=[big, (), (), ()],
            )
            p = store.root_dir / f"{k}.pfxd"
            raw = bytearray(p.read_bytes())
            c_off = struct.unpack(_PREAMBLE_FMT, raw[:_PREAMBLE_SIZE])[4]
            raw[c_off + flip_rel] ^= 0x5A
            p.write_bytes(bytes(raw))
            before_c = store.disk_corruptions
            assert store.get(k) is None
            assert not p.exists()
            assert store.disk_corruptions == before_c + 1

        # Short read inside a direct-read window (EOFError mid-pipeline) also fails closed with zero BufferError.
        k_sh, rows_sh = _make_key(24)
        assert store.put(
            chain_key=k_sh,
            first_chunk_key=chain_key(ROOT_KEY, rows_sh[0]),
            start_depth=1,
            end_depth=4,
            chunk_tokens=256,
            tokens=rows_sh,
            chunks=[big, (), (), ()],
        )
        p_sh = store.root_dir / f"{k_sh}.pfxd"
        orig_read = pd._DEFAULT_IO_BACKEND.read_aligned

        def _short_on_direct(fd: int, buf: object, nbytes: int, file_off: int) -> int:
            if isinstance(buf, memoryview):
                return nbytes // 2
            return orig_read(fd, buf, nbytes, file_off)

        before_sh = store.disk_corruptions
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(pd._DEFAULT_IO_BACKEND, "read_aligned", _short_on_direct)
            assert store.get(k_sh) is None
        assert not p_sh.exists() and store.disk_corruptions == before_sh + 1

        # Store remains fully usable after failed direct-read CRC rejections.
        k_ok, rows_ok = _make_key(23)
        assert store.put_snapshot(
            chain_key=k_ok, first_chunk_key=k_ok, depth=4, chunk_tokens=256, tokens=rows_ok[0], snapshot=big
        )
        got = store.get_snapshot(k_ok)
        assert got is not None
        _assert_mx_bit_exact(got, big, "after_corruption")


def test_bytearray_spy_confirms_bypass_for_raw_spanning_blobs_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raw spanning `mx.array` and `np.ndarray` blobs perform zero `bytearray` allocations during reload."""
    stage_sz = 32 * 1024
    rng = np.random.default_rng(314)
    big_mx = mx.array(rng.standard_normal((3 * stage_sz // 4 + 5,)).astype(np.float32))
    straddle_mx = mx.array(rng.integers(0, 256, size=(8192,), dtype=np.uint8))  # < stage_size, straddles boundary
    big_np = rng.integers(0, 256, size=(2 * stage_sz + 77,), dtype=np.uint8)
    k, rows = _make_key(30)

    with PrefixDiskStore(
        tmp_path / "spy",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
        bf16_codec="none",
    ) as store:
        assert store.put(
            chain_key=k,
            first_chunk_key=chain_key(ROOT_KEY, rows[0]),
            start_depth=1,
            end_depth=4,
            chunk_tokens=256,
            tokens=rows,
            chunks=[big_mx, straddle_mx, big_np, ()],
        )
        real_bytearray = bytearray
        calls: list[tuple[object, ...]] = []

        def _spy_bytearray(*args: object, **kwargs: object) -> bytearray:
            calls.append(args)
            return real_bytearray(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(pd, "bytearray", _spy_bytearray, raising=False)
        loaded = store.get(k)
        assert loaded is not None
        assert calls == [], f"Unexpected bytearray allocations during raw spanning read: {calls!r}"
        assert store.spanning_mx_blobs >= 1
        assert store.spanning_direct_windows >= 2
        _assert_mx_bit_exact(loaded.chunks[0], big_mx, "big_mx")
        _assert_mx_bit_exact(loaded.chunks[1], straddle_mx, "straddle_mx")
        assert np.array_equal(loaded.chunks[2], big_np)


def test_default_8mib_stage_spanning_blob_roundtrip_cpu(tmp_path: Path) -> None:
    """Verify default 8 MiB `io_chunk_bytes` direct-reads a >2x (17 MiB) raw `mx.array` blob cleanly."""
    big_17m = mx.array(np.arange(17 * 1024 * 1024 // 4, dtype=np.uint32))
    k, rows = _make_key(40)
    with PrefixDiskStore(tmp_path / "m8", disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True) as store:
        assert store.io_chunk_bytes == 8 * 1024 * 1024
        assert store.put_snapshot(
            chain_key=k, first_chunk_key=k, depth=4, chunk_tokens=256, tokens=rows[0], snapshot=big_17m
        )
        got = store.get_snapshot(k)
        assert got is not None
        assert store.spanning_direct_windows >= 2
        _assert_mx_bit_exact(got, big_17m, "17mib")


def test_persistent_pool_stage_reuse_concurrency_and_lifecycle_close_cpu(tmp_path: Path) -> None:
    """Stage/pool handles are lazily created, reused across reads, thread-safe, and cleanly released on close/exit/GC."""
    stage_sz = 32 * 1024
    rng = np.random.default_rng(55)
    small = mx.array(rng.integers(0, 256, size=(1024,), dtype=np.uint8))
    big = mx.array(rng.integers(0, 256, size=(3 * stage_sz + 64,), dtype=np.uint8))
    k_sm, rows_sm = _make_key(50)
    k_bg, rows_bg = _make_key(51)

    baseline_threads = {t.ident for t in _pfxd_threads()}
    store = PrefixDiskStore(
        tmp_path / "pool",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
    )
    # No threads or staging slots allocated at __init__.
    assert len(store._io_pool_state.idle) == 0
    assert store.put_snapshot(
        chain_key=k_sm, first_chunk_key=k_sm, depth=4, chunk_tokens=256, tokens=rows_sm[0], snapshot=small
    )
    assert store.put_snapshot(
        chain_key=k_bg, first_chunk_key=k_bg, depth=4, chunk_tokens=256, tokens=rows_bg[0], snapshot=big
    )

    # Single-window read reuses stage and spawns ZERO background threads.
    assert store.get_snapshot(k_sm) is not None
    assert len(store._io_pool_state.idle) == 1
    slot0 = store._io_pool_state.idle[0]
    stage_id = id(slot0.stage)
    assert slot0.stage2 is None and slot0.io_pool is None and slot0.crc_pool is None
    assert {t.ident for t in _pfxd_threads()} == baseline_threads

    # First multi-window read lazily allocates stage2 + io_pool + crc_pool on the same slot.
    assert store.get_snapshot(k_bg) is not None
    assert len(store._io_pool_state.idle) == 1
    assert store._io_pool_state.idle[0] is slot0
    assert id(slot0.stage) == stage_id
    assert slot0.stage2 is not None and slot0.io_pool is not None and slot0.crc_pool is not None
    s2_id, io_id, crc_id = id(slot0.stage2), id(slot0.io_pool), id(slot0.crc_pool)

    # Repeated multi-window reads reuse exact same handles (zero new executors/mmaps).
    for _ in range(4):
        got = store.get_snapshot(k_bg)
        assert got is not None
        assert len(store._io_pool_state.idle) == 1
        cur = store._io_pool_state.idle[0]
        assert (id(cur.stage), id(cur.stage2), id(cur.io_pool), id(cur.crc_pool)) == (stage_id, s2_id, io_id, crc_id)

    # Concurrent multi-threaded reads succeed and keep idle pool bounded.
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda _: store.get_snapshot(k_bg), range(8)))
    for r in results:
        assert r is not None
        _assert_mx_bit_exact(r, big, "concurrent")
    assert store._io_pool_state.max_idle == 1
    assert len(store._io_pool_state.idle) <= 1

    # clear() drains idle staging slots without marking the store closed.
    store.clear()
    assert not store.closed and len(store._io_pool_state.idle) == 0
    assert store.put_snapshot(
        chain_key=k_bg, first_chunk_key=k_bg, depth=4, chunk_tokens=256, tokens=rows_bg[0], snapshot=big
    )
    assert store.get_snapshot(k_bg) is not None
    assert len(store._io_pool_state.idle) == 1

    # close() closes mmaps, joins worker threads, and is idempotent.
    cur_slot = store._io_pool_state.idle[0]
    stage_ref = cur_slot.stage
    stage2_ref = cur_slot.stage2
    store.close()
    assert store.closed
    assert stage_ref is not None and stage_ref.closed
    assert stage2_ref is not None and stage2_ref.closed
    assert len(store._io_pool_state.idle) == 0
    assert {t.ident for t in _pfxd_threads()} == baseline_threads
    store.close()

    # Concurrent get() + close(): in-flight read completes cleanly, and its slot is closed on release (0 leaked).
    race_store = PrefixDiskStore(
        tmp_path / "pool",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
    )
    entered = threading.Event()
    proceed = threading.Event()
    orig_read = pd._DEFAULT_IO_BACKEND.read_aligned
    out_holder: list[object] = []

    def _gated_read(fd: int, buf: object, nbytes: int, file_off: int) -> int:
        if file_off >= PAGE_ALIGN and not entered.is_set():
            entered.set()
            assert proceed.wait(timeout=5.0)
        return orig_read(fd, buf, nbytes, file_off)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pd._DEFAULT_IO_BACKEND, "read_aligned", _gated_read)
        t = threading.Thread(target=lambda: out_holder.append(race_store.get_snapshot(k_bg)))
        t.start()
        assert entered.wait(timeout=5.0)
        race_store.close()
        assert race_store.closed
        proceed.set()
        t.join(timeout=5.0)
    assert not t.is_alive() and len(out_holder) == 1 and out_holder[0] is not None
    _assert_mx_bit_exact(out_holder[0], big, "concurrent_close")  # type: ignore[arg-type]
    assert len(race_store._io_pool_state.idle) == 0
    assert {t.ident for t in _pfxd_threads()} == baseline_threads

    # _reset_io_pools_after_fork replaces _FORK_HOOK_LOCK and clears idle slots without joining dead parent pools.
    fork_store = PrefixDiskStore(
        tmp_path / "pool",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
    )
    assert fork_store.get_snapshot(k_bg) is not None
    f_slot = fork_store._io_pool_state.idle[0]
    real_io_pool = f_slot.io_pool
    real_crc_pool = f_slot.crc_pool
    f_stage = f_slot.stage
    f_stage2 = f_slot.stage2
    shutdown_called = False

    class _NoJoinPool:
        def shutdown(self, **_kw: object) -> None:
            nonlocal shutdown_called
            shutdown_called = True

    f_slot.io_pool = _NoJoinPool()  # type: ignore[assignment]
    f_slot.crc_pool = _NoJoinPool()  # type: ignore[assignment]
    old_lock = pd._FORK_HOOK_LOCK
    pd._fork_before_io_pools()
    pd._fork_after_parent_io_pools()
    pd._fork_before_io_pools()
    pd._reset_io_pools_after_fork()
    assert pd._FORK_HOOK_LOCK is not old_lock
    assert pd._FORK_HOOK_LOCK.acquire(blocking=False)
    pd._FORK_HOOK_LOCK.release()
    assert not shutdown_called
    assert len(fork_store._io_pool_state.idle) == 0
    assert f_stage is not None and f_stage.closed and f_stage2 is not None and f_stage2.closed
    if real_io_pool is not None:
        real_io_pool.shutdown(wait=True)
    if real_crc_pool is not None:
        real_crc_pool.shutdown(wait=True)
    fork_store.close()

    # Read after close uses an ephemeral slot and leaves zero idle slots or leaked threads.
    got_after = store.get_snapshot(k_bg)
    assert got_after is not None
    _assert_mx_bit_exact(got_after, big, "after_close")
    assert len(store._io_pool_state.idle) == 0
    assert {t.ident for t in _pfxd_threads()} == baseline_threads

    # GC finalizer releases worker threads when caller drops store without calling close().
    ephemeral = PrefixDiskStore(
        tmp_path / "pool",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
    )
    assert ephemeral.get_snapshot(k_bg) is not None
    eph_state = ephemeral._io_pool_state
    del ephemeral
    gc.collect()
    assert eph_state.closed and len(eph_state.idle) == 0
    assert {t.ident for t in _pfxd_threads()} == baseline_threads


def test_cpu_stream_direct_alloc_alignment_and_fallbacks_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `mx.zeros(..., stream=mx.cpu)` 16 KiB alignment, zero-copy view, stats, and unaligned/readonly/stride-0 fallbacks."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        stage_sz = 32 * 1024
        rng = np.random.default_rng(88)
        big = mx.array(rng.standard_normal((3 * stage_sz // 4 + 17,)).astype(np.float32))
        k, rows = _make_key(60)
        k_seg, rows_seg = _make_key(61)
        k_tiny, rows_tiny = _make_key(62)

        with PrefixDiskStore(
            tmp_path / "zc",
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            pin_session=True,
            io_chunk_bytes=stage_sz,
        ) as store:
            assert store.put_snapshot(
                chain_key=k, first_chunk_key=k, depth=4, chunk_tokens=256, tokens=rows[0], snapshot=big
            )
            assert store.put(
                chain_key=k_seg,
                first_chunk_key=chain_key(ROOT_KEY, rows_seg[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows_seg,
                chunks=[big, (), (), ()],
            )
            # Tiny 128-byte raw mx blob straddling the stage_sz boundary (want_direct=False -> no 16 KiB rounding).
            pad_blob = mx.zeros((stage_sz - 64,), dtype=mx.uint8)
            tiny_straddle = mx.array(rng.integers(0, 256, size=(128,), dtype=np.uint8))
            assert store.put_snapshot(
                chain_key=k_tiny,
                first_chunk_key=k_tiny,
                depth=4,
                chunk_tokens=256,
                tokens=rows_tiny[0],
                snapshot=(pad_blob, tiny_straddle),
            )

            monkeypatch.delenv("FAST_SILICON_PREFIX_DISK_ZEROCOPY", raising=False)
            alloc_spans: list[tuple[int, int]] = []
            zeros_calls: list[tuple[object, object]] = []
            real_zeros = mx.zeros

            def _spy_zeros(shape: object, *args: object, **kwargs: object) -> mx.array:
                zeros_calls.append((shape, kwargs.get("stream")))
                arr = real_zeros(shape, *args, **kwargs)  # type: ignore[arg-type]
                if kwargs.get("stream") == mx.cpu and kwargs.get("dtype") == mx.uint8:
                    mx.eval(arr)  # guard: allow-eval
                    mv = memoryview(arr)
                    try:
                        c_b = ctypes.c_char.from_buffer(mv)
                        base = ctypes.addressof(c_b)
                        del c_b
                        alloc_spans.append((base, base + int(arr.nbytes)))
                    finally:
                        mv.release()
                return arr

            direct_hits = 0
            orig_read = pd._DEFAULT_IO_BACKEND.read_aligned

            def _spy_read(fd: int, buf: object, nbytes: int, file_off: int) -> int:
                nonlocal direct_hits
                if isinstance(buf, memoryview):
                    c_b = ctypes.c_char.from_buffer(buf)
                    ptr = ctypes.addressof(c_b)
                    del c_b
                    assert ptr % PAGE_ALIGN == 0
                    if any(lo <= ptr < hi for lo, hi in alloc_spans):
                        direct_hits += 1
                return orig_read(fd, buf, nbytes, file_off)

            monkeypatch.setattr(mx, "zeros", _spy_zeros)
            monkeypatch.setattr(pd._DEFAULT_IO_BACKEND, "read_aligned", _spy_read)

            # 1a. offset == 0 (`.pfxs`): stream=mx.cpu, 16 KiB-aligned, zero-copy returned view.
            got = store.get_snapshot(k)
            assert got is not None
            assert len(alloc_spans) == 1
            assert zeros_calls[0][1] == mx.cpu
            assert (alloc_spans[0][0] % PAGE_ALIGN) == 0
            assert ((alloc_spans[0][1] - alloc_spans[0][0]) % PAGE_ALIGN) == 0
            assert direct_hits >= 2
            _assert_mx_bit_exact(got, big, "cpu_stream_offset0")
            got_u8 = got.reshape(-1).view(mx.uint8)
            mx.eval(got_u8)  # guard: allow-eval
            gmv = memoryview(got_u8)
            try:
                c_g = ctypes.c_char.from_buffer(gmv)
                gptr = ctypes.addressof(c_g)
                del c_g
                assert alloc_spans[0][0] <= gptr < alloc_spans[0][1]
            finally:
                gmv.release()

            # 1b. Non-zero lead_pad (`.pfxd` chunk follows tok_arr): 16 KiB-aligned slices & zero-copy view inside (lo, hi).
            prev_hits = direct_hits
            seg = store.get(k_seg)
            assert seg is not None and len(alloc_spans) == 2 and direct_hits > prev_hits
            seg_u8 = seg.chunks[0].reshape(-1).view(mx.uint8)
            mx.eval(seg_u8)  # guard: allow-eval
            smv = memoryview(seg_u8)
            try:
                c_s = ctypes.c_char.from_buffer(smv)
                sptr = ctypes.addressof(c_s)
                del c_s
                assert alloc_spans[1][0] < sptr < alloc_spans[1][1]
            finally:
                smv.release()
            _assert_mx_bit_exact(seg.chunks[0], big, "cpu_stream_lead_pad")

            # stats() exposes Arm A counters matching store attributes.
            st = store.stats()
            assert st["zerocopy_allocs"] == store.zerocopy_allocs == 2
            assert st["spanning_mx_blobs"] == store.spanning_mx_blobs == 2
            assert st["spanning_direct_windows"] == store.spanning_direct_windows >= 4

            # 1c. Tiny boundary-straddling blob (want_direct=False) is NOT rounded up to PAGE_ALIGN.
            zeros_calls.clear()
            got_tiny = store.get_snapshot(k_tiny)
            assert got_tiny is not None
            assert zeros_calls == [((128,), mx.cpu)]
            _assert_mx_bit_exact(got_tiny[1], tiny_straddle, "tiny_straddle")

            monkeypatch.setattr(mx, "zeros", real_zeros)
            monkeypatch.setattr(pd._DEFAULT_IO_BACKEND, "read_aligned", orig_read)

            # 2. FAST_SILICON_PREFIX_DISK_ZEROCOPY=0 disables direct preadv for paired ABBA comparison.
            monkeypatch.setenv("FAST_SILICON_PREFIX_DISK_ZEROCOPY", "0")
            prev_dw = store.spanning_direct_windows
            prev_zc = store.zerocopy_allocs
            got_off = store.get_snapshot(k)
            assert got_off is not None
            assert store.spanning_direct_windows == prev_dw and store.zerocopy_allocs == prev_zc
            _assert_mx_bit_exact(got_off, big, "direct_disabled_abba")
            monkeypatch.delenv("FAST_SILICON_PREFIX_DISK_ZEROCOPY", raising=False)

            # 3. Unaligned allocation falls back cleanly to staged copy with 0.0 ULP parity.
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(pd, "_buffer_is_page_aligned", lambda _mv: False)
                got_ua = store.get_snapshot(k)
            assert got_ua is not None
            assert store.spanning_direct_windows == prev_dw and store.zerocopy_allocs == prev_zc
            _assert_mx_bit_exact(got_ua, big, "unaligned_fallback")

            # 4. Readonly memoryview fallback: returns None and direct_fallback_idxs prevents retry on the same blob.
            ro_calls = 0

            def _readonly_alloc(_n: int) -> None:
                nonlocal ro_calls
                ro_calls += 1
                return None

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(pd, "_alloc_destination_mx_u8", _readonly_alloc)
                got_ro = store.get(k_seg)
            assert got_ro is not None and ro_calls == 1
            _assert_mx_bit_exact(got_ro.chunks[0], big, "readonly_fallback_no_retry")

            # 5. `_alloc_destination_mx_u8` rejects readonly, non-contiguous, and stride-0 memoryviews and releases them.
            for ro, contig, strides in (
                (True, True, (1,)),
                (False, False, (1,)),
                (False, True, (0,)),
            ):
                released = False

                class _BadView:
                    readonly = ro
                    c_contiguous = contig
                    nbytes = 64
                    def __init__(self, st_t: tuple[int, ...]) -> None:
                        self.strides = st_t
                    def release(self) -> None:
                        nonlocal released
                        released = True

                with pytest.MonkeyPatch.context() as mp:
                    mp.setattr(pd, "memoryview", lambda _a, s=strides: _BadView(s), raising=False)
                    assert pd._alloc_destination_mx_u8(64) is None
                assert released
    finally:
        mx.set_default_device(prev_dev)


def test_fs_y41f_prepare_views_zerocopy_row_slices_all_dtypes_cpu(tmp_path: Path) -> None:
    """`fs-y41f`: `prepare_views()` stays +0 B zero-copy on row-contiguous slices where `parent - sl > 16 KiB`."""
    dtypes = (
        mx.uint32,
        mx.bfloat16,
        mx.int32,
        mx.uint64,
        mx.float32,
        mx.int8,
        mx.uint8,
        mx.float16,
        mx.bool_,
    )
    rng = np.random.default_rng(20261217)
    parents: list[tuple[mx.Dtype, mx.array, mx.array, int]] = []
    for dt in dtypes:
        if dt in (mx.bfloat16, mx.float16, mx.float32):
            base = mx.array(rng.standard_normal((4, 256, 128)).astype(np.float32)).astype(dt)
        elif dt == mx.bool_:
            base = mx.array(rng.integers(0, 2, size=(4, 256, 128), dtype=np.uint8)).astype(mx.bool_)
        elif dt == mx.uint64:
            base = mx.array(rng.integers(0, 1 << 48, size=(4, 256, 128), dtype=np.uint64))
        elif dt == mx.uint32:
            base = mx.array(rng.integers(0, 1 << 30, size=(4, 256, 128), dtype=np.uint32))
        elif dt == mx.int32:
            base = mx.array(rng.integers(-(1 << 29), 1 << 29, size=(4, 256, 128), dtype=np.int32))
        elif dt == mx.int8:
            base = mx.array(rng.integers(-120, 120, size=(4, 256, 128), dtype=np.int8))
        else:
            base = mx.array(rng.integers(0, 250, size=(4, 256, 128), dtype=np.uint8))
        # Multi-slot (`b_slots > 1`), intermediate (`length < cap`), and non-zero start (`pad > 0`):
        # parent_nbytes - sl.nbytes >= 3 * 256 * 128 * itemsize >= 98,304 B >> 16,384 B MLX threshold.
        sl = base[2, 19:147, :]
        expected_off = (2 * 256 + 19) * 128 * dt.size
        assert base.nbytes - sl.nbytes > 16384
        parents.append((dt, base, sl, expected_off))

    mx.eval(*[p for _, p, _, _ in parents])  # guard: allow-eval
    mx.synchronize()
    gc.collect()

    # 1a. Lazy (unevaluated) slices: prepare_views() evaluates and returns exact +0 B parent-shared views.
    enc_lazy = pd._SectionEncoder(bf16_codec="none")
    enc_lazy.encode([s for _, _, s, _ in parents])
    before_lazy = mx.get_active_memory()
    lazy_views = enc_lazy.prepare_views()
    mx.synchronize()
    after_lazy = mx.get_active_memory()
    try:
        assert after_lazy - before_lazy == 0
        assert len(lazy_views) == len(parents)
        for (dt, base, sl, expected_off), (_off, nbytes, mv) in zip(parents, lazy_views):
            assert nbytes == sl.nbytes
            assert mv.c_contiguous and all(st > 0 for st in mv.strides)
            base_u8 = base.reshape(-1).view(mx.uint8)
            mx.eval(base_u8)  # guard: allow-eval
            base_mv = memoryview(base_u8)
            try:
                p_addr = ctypes.addressof(ctypes.c_char.from_buffer(base_mv))
                v_addr = ctypes.addressof(ctypes.c_char.from_buffer(mv))
                assert v_addr - p_addr == expected_off, f"lazy dtype={dt}: view did not share parent buffer"
                assert mv.tobytes() == base_mv[expected_off : expected_off + sl.nbytes].tobytes()
            finally:
                base_mv.release()
    finally:
        for _off, _n, mv in lazy_views:
            mv.release()

    # 1b. Pre-evaluated slices: also +0 B active delta and exact pointer offsets.
    mx.eval(*[s for _, _, s, _ in parents])  # guard: allow-eval
    mx.synchronize()
    gc.collect()

    enc = pd._SectionEncoder(bf16_codec="none")
    enc.encode([s for _, _, s, _ in parents])

    before_act = mx.get_active_memory()
    views = enc.prepare_views()
    mx.synchronize()
    after_act = mx.get_active_memory()
    try:
        # Must allocate +0 B across all 9 dtypes (no hidden MLX contiguous slice copies).
        assert after_act - before_act == 0
        assert len(views) == len(parents)
        for (dt, base, sl, expected_off), (_off, nbytes, mv) in zip(parents, views):
            assert nbytes == sl.nbytes
            assert mv.c_contiguous and all(st > 0 for st in mv.strides)
            base_u8 = base.reshape(-1).view(mx.uint8)
            mx.eval(base_u8)  # guard: allow-eval
            base_mv = memoryview(base_u8)
            try:
                p_addr = ctypes.addressof(ctypes.c_char.from_buffer(base_mv))
                v_addr = ctypes.addressof(ctypes.c_char.from_buffer(mv))
                assert v_addr - p_addr == expected_off, f"dtype={dt}: view did not share parent buffer at exact offset"
                assert mv.tobytes() == base_mv[expected_off : expected_off + sl.nbytes].tobytes()
            finally:
                base_mv.release()
    finally:
        for _off, _n, mv in views:
            mv.release()

    # 2. Full PrefixDiskStore roundtrip with LoomKV BF16 ("auto" and "loomkv") + StateTier FP32
    #    (incl. NaN fallback zero-copy pointer sharing & bid aliasing) + RHT-128 on offset slices.
    k1, rows1 = _make_key(41)
    bf16_parent = mx.array((rng.standard_normal((3, 2, 128, 128)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    bf16_slice = bf16_parent[2, 1:, :, :]  # non-zero offset, > 16 KiB slack, LoomKV-eligible
    st_parent = mx.array(rng.standard_normal((3, 2, 64, 128)).astype(np.float32))
    st_parent_bytes_before = np.asarray(st_parent).tobytes()
    st_l0 = st_parent[1, :1, :, :]
    st_l1 = st_parent[2, :1, :, :]
    nan_parent = mx.array(rng.standard_normal((3, 2, 64, 128)).astype(np.float32))
    nan_np = np.asarray(nan_parent).copy()
    nan_np[2, 0, 3, 5] = np.nan
    nan_parent = mx.array(nan_np)
    nan_slice = nan_parent[2, :1, :, :]  # non-finite -> exercises v8_fb zero-copy fallback
    nan_expected_off = (2 * 2 * 64 * 128) * 4
    mx.eval(bf16_parent, bf16_slice, st_parent, st_l0, st_l1, nan_parent, nan_slice)  # guard: allow-eval

    # Verify StateTier NaN fallback (`v8_fb`) shares `nan_parent`'s backing buffer at the exact offset.
    enc_nan = pd._SectionEncoder(bf16_codec="none", snapshot_codec="statetier_vint8")
    enc_nan.encode((st_l0, nan_slice))
    nan_views = enc_nan.prepare_views()
    try:
        nan_base_u8 = nan_parent.reshape(-1).view(mx.uint8)
        mx.eval(nan_base_u8)  # guard: allow-eval
        nan_base_mv = memoryview(nan_base_u8)
        try:
            p_addr = ctypes.addressof(ctypes.c_char.from_buffer(nan_base_mv))
            v_addr = ctypes.addressof(ctypes.c_char.from_buffer(nan_views[1][2]))
            assert v_addr - p_addr == nan_expected_off
            assert nan_views[1][2].c_contiguous
        finally:
            nan_base_mv.release()
    finally:
        for _off, _n, mv in nan_views:
            mv.release()

    ck = pd._import_loomkv_codec()
    loomkv_avail = ck is not None and ck.loomkv_available()
    for bf16_mode in (("auto", "loomkv") if loomkv_avail else ("auto",)):
        with PrefixDiskStore(
            tmp_path / f"y41f_slices_{bf16_mode}",
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            pin_session=True,
            bf16_codec=bf16_mode,
            loomkv_min_bytes=16 * 1024,
            snapshot_codec="statetier_vint8",
        ) as store:
            assert store.put(
                chain_key=k1,
                first_chunk_key=chain_key(ROOT_KEY, rows1[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows1,
                chunks=[
                    (bf16_slice,),
                    (parents[0][2], parents[3][2]),
                    (parents[1][2],),
                    (parents[4][2],),
                ],
                # Also exercise bid aliasing (`st_l0` as both Layer-0 raw and Layer-1 StateTier, and `nan_slice` twice).
                snapshot=(st_l0, st_l1, nan_slice, nan_slice, st_l0),
            )
            assert store.statetier_encoded_tensors >= 2
            if loomkv_avail:
                assert store.loomkv_encoded_tensors >= 1
            got = store.get(k1, load_snapshot=True)
            assert got is not None
            _assert_mx_bit_exact(got.chunks[0][0], bf16_slice, f"y41f_loomkv_{bf16_mode}_offset_slice")
            _assert_mx_bit_exact(got.chunks[1][0], parents[0][2], "y41f_u32_offset_slice")
            _assert_mx_bit_exact(got.chunks[1][1], parents[3][2], "y41f_u64_offset_slice")
            _assert_mx_bit_exact(got.chunks[2][0], parents[1][2], "y41f_bf16_offset_slice")
            _assert_mx_bit_exact(got.chunks[3][0], parents[4][2], "y41f_f32_offset_slice")
            _assert_mx_bit_exact(got.snapshot[0], st_l0, "y41f_statetier_l0_slice")
            _assert_mx_bit_exact(got.snapshot[2], nan_slice, "y41f_statetier_nan_fallback_slice_0")
            _assert_mx_bit_exact(got.snapshot[3], nan_slice, "y41f_statetier_nan_fallback_slice_1")
            assert got.snapshot[1].shape == st_l1.shape and got.snapshot[1].dtype == mx.float32
            assert float(mx.max(mx.abs(got.snapshot[1] - st_l1)).item()) < 0.05
            assert got.snapshot[4].shape == st_l0.shape and got.snapshot[4].dtype == mx.float32
            assert float(mx.max(mx.abs(got.snapshot[4] - st_l0)).item()) < 0.05

    # 3. RHT-128 offset-slice roundtrip (Layer-0 FP16 passthrough, Layer-1 RHT-128 int8, NaN FP32 fallback).
    if pd._import_state_codec() is not None:
        k_rht, rows_rht = _make_key(43)
        with PrefixDiskStore(
            tmp_path / "y41f_rht128_slices",
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            pin_session=True,
            bf16_codec="none",
            snapshot_codec=pd.RHT128_STATETIER_BLOB_CODEC,
        ) as store_rht:
            assert store_rht.put(
                chain_key=k_rht,
                first_chunk_key=chain_key(ROOT_KEY, rows_rht[0]),
                start_depth=1,
                end_depth=4,
                chunk_tokens=256,
                tokens=rows_rht,
                chunks=[(parents[0][2],), (parents[1][2],), (parents[2][2],), (parents[3][2],)],
                snapshot=(st_l0, st_l1, nan_slice),
            )
            assert store_rht.statetier_encoded_tensors >= 2
            got_rht = store_rht.get(k_rht, load_snapshot=True)
            assert got_rht is not None
            assert got_rht.snapshot[0].shape == st_l0.shape and got_rht.snapshot[0].dtype == mx.float32
            assert float(mx.max(mx.abs(got_rht.snapshot[0] - st_l0)).item()) < 0.01
            assert got_rht.snapshot[1].shape == st_l1.shape and got_rht.snapshot[1].dtype == mx.float32
            assert float(mx.max(mx.abs(got_rht.snapshot[1] - st_l1)).item()) < 0.1
            _assert_mx_bit_exact(got_rht.snapshot[2], nan_slice, "y41f_rht128_nan_fallback_slice")
        # Confirm read-only zero-copy codec path never mutated parent buffer.
        assert np.asarray(st_parent).tobytes() == st_parent_bytes_before


def test_fs_y41f_prepare_views_noncontiguous_strided_and_fallback_cpu(tmp_path: Path) -> None:
    """`fs-y41f`: non-contiguous/transposed/strided/1-D 1-byte/broadcast/scalar views and exception release stay bit-exact."""
    rng = np.random.default_rng(20261218)
    base_f32 = mx.array(rng.standard_normal((3, 32, 24)).astype(np.float32))
    base_u32 = mx.array(rng.integers(0, 1 << 30, size=(3, 32, 24), dtype=np.uint32))
    base_u8_1d = mx.array(rng.integers(0, 250, size=(128,), dtype=np.uint8))
    base_u8_2d = mx.array(rng.integers(0, 250, size=(2, 128), dtype=np.uint8))
    base_i8_1d = mx.array(rng.integers(-120, 120, size=(128,), dtype=np.int8))
    base_bool_1d = mx.array(rng.integers(0, 2, size=(128,), dtype=np.uint8)).astype(mx.bool_)
    base_bf16_1d = mx.array(rng.standard_normal((128,)).astype(np.float32)).astype(mx.bfloat16)
    cases = [
        ("transposed", base_f32[1].T),
        ("strided_step2", base_f32[1, ::2, :]),
        ("swapaxes", mx.swapaxes(base_u32, 1, 2)),
        ("inner_col_slice", base_f32[2, :, 3:15]),
        ("neg_stride", base_f32[1, ::-1, :]),
        ("broadcast", mx.broadcast_to(base_f32[:1, :1, :8], (2, 16, 8))),
        ("all_stride0_f32", mx.broadcast_to(mx.array([[1.75]], dtype=mx.float32), (4, 8))),
        ("scalar_0d", mx.array(42.5, dtype=mx.float32)),
        # 1-D / (1, N) non-contiguous 1-byte views that MLX keeps non-contiguous across reshape(-1).view(uint8):
        ("1d_u8_step2", base_u8_1d[::2]),
        ("1d_u8_rev", base_u8_1d[::-1]),
        ("1d_u8_bcast", mx.broadcast_to(base_u8_1d[:1], (64,))),
        ("2d_1xN_u8_step2", base_u8_2d[:1, ::2]),
        ("1d_i8_step2", base_i8_1d[::2]),
        ("1d_bool_step2", base_bool_1d[::2]),
        ("1d_bf16_step2", base_bf16_1d[::2]),
    ]
    mx.eval(
        base_f32,
        base_u32,
        base_u8_1d,
        base_u8_2d,
        base_i8_1d,
        base_bool_1d,
        base_bf16_1d,
        *[a for _, a in cases],
    )  # guard: allow-eval

    # Directly verify `_SectionEncoder.prepare_views()` guarantees C-contiguous positive-stride views on every case.
    enc_nc = pd._SectionEncoder(bf16_codec="none")
    enc_nc.encode([a for _, a in cases])
    nc_views = enc_nc.prepare_views()
    try:
        assert len(nc_views) == len(cases)
        for (label, expected), (_off, nbytes, mv) in zip(cases, nc_views):
            assert nbytes == expected.nbytes, label
            assert mv.c_contiguous, f"{label}: memoryview not c_contiguous"
            assert mv.strides and all(s > 0 for s in mv.strides), f"{label}: non-positive strides {mv.strides}"
    finally:
        for _off, _n, mv in nc_views:
            mv.release()

    k2, rows2 = _make_key(42)
    with PrefixDiskStore(
        tmp_path / "y41f_noncontig",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="none",
    ) as store:
        assert store.put(
            chain_key=k2,
            first_chunk_key=chain_key(ROOT_KEY, rows2[0]),
            start_depth=1,
            end_depth=4,
            chunk_tokens=256,
            tokens=rows2,
            chunks=[
                tuple(a for _, a in cases[:5]),
                tuple(a for _, a in cases[5:10]),
                tuple(a for _, a in cases[10:]),
                (base_u32[0],),
            ],
            snapshot=(base_f32[2].T, base_u8_1d[::2]),
        )
        got = store.get(k2, load_snapshot=True)
        assert got is not None
        for idx, (label, expected) in enumerate(cases[:5]):
            _assert_mx_bit_exact(got.chunks[0][idx], expected, f"y41f_{label}")
        for idx, (label, expected) in enumerate(cases[5:10]):
            _assert_mx_bit_exact(got.chunks[1][idx], expected, f"y41f_{label}")
        for idx, (label, expected) in enumerate(cases[10:]):
            _assert_mx_bit_exact(got.chunks[2][idx], expected, f"y41f_{label}")
        _assert_mx_bit_exact(got.snapshot[0], base_f32[2].T, "y41f_snap_transposed")
        _assert_mx_bit_exact(got.snapshot[1], base_u8_1d[::2], "y41f_snap_1d_u8_step2")

    # Exercise `_as_u8_view` explicit fallback branch when `.reshape(-1).view(...)` raises ValueError/RuntimeError.
    class _StubArr:
        def __init__(self, real: mx.array, exc_cls: type[Exception]) -> None:
            self._real = real
            self._exc_cls = exc_cls

        def reshape(self, *_args: int) -> _StubArr:
            raise self._exc_cls("simulated strided reshape rejection")

    class _StubMx:
        uint8 = mx.uint8

        def __init__(self) -> None:
            self.contiguous_calls = 0

        def contiguous(self, stub: _StubArr) -> mx.array:
            self.contiguous_calls += 1
            return mx.contiguous(stub._real)

    for exc_cls in (ValueError, RuntimeError):
        stub_mx = _StubMx()
        out = pd._as_u8_view(stub_mx, _StubArr(base_f32[1, :4, :4], exc_cls))
        assert stub_mx.contiguous_calls == 1
        _assert_mx_bit_exact(out, mx.contiguous(base_f32[1, :4, :4]).reshape(-1).view(mx.uint8), f"fallback_{exc_cls.__name__}")

    # Exercise Finding 1.4: mid-loop failure in `prepare_views()` releases already-acquired memoryviews.
    acquired_mvs: list[memoryview] = []
    real_ensure = pd._ensure_c_contiguous_u8_mv

    def _tracking_ensure(arr: Any, cache: dict[int, Any] | None = None, bid: int | None = None) -> tuple[Any, memoryview]:
        out_arr, mv = real_ensure(arr, cache, bid)
        acquired_mvs.append(mv)
        return out_arr, mv

    enc_fail = pd._SectionEncoder(bf16_codec="none", snapshot_codec=pd.RHT128_STATETIER_BLOB_CODEC)
    big_f32 = mx.array(rng.standard_normal((1, 1, 64, 128)).astype(np.float32))
    mx.eval(big_f32)  # guard: allow-eval
    enc_fail.encode((base_u32[0], big_f32))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pd, "_ensure_c_contiguous_u8_mv", _tracking_ensure)
        mp.setattr(pd, "_import_state_codec", lambda: None)
        with pytest.raises(RuntimeError, match="fast_shared._state_codec_neon"):
            enc_fail.prepare_views()
    assert len(acquired_mvs) == 1
    with pytest.raises(ValueError, match="released"):
        _ = acquired_mvs[0].nbytes
