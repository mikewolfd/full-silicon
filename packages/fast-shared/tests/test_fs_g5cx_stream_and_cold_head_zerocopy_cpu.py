"""Pure-CPU tests for `fs-g5cx` Parts A + B + C1 (`safetensors_stream.py` & `cold_head.py`).

Covers every acceptance criterion:
  Part A (`safetensors_stream.py`):
    1. `python -S` zero-MLX bare import of `fast_shared.safetensors_stream` (and `cold_head` with
       MLX blocked), plus runtime NumPy calls preserving zero `mlx` import.
    2. `0.0 ULP` bitwise parity across ALL 14 MLX safetensors dtypes (`BOOL`, `U8`, `I8`,
       `F8_E4M3`, `F8_E5M2`, `U16`, `I16`, `F16`, `BF16`, `U32`, `I32`, `F32`, `U64`, `I64`)
       + `F64` (NumPy load / clean MLX `ValueError`), 0-D scalars (including `BF16` 0-D), empty
       tensors, `fp_cache`, partial `readinto`, non-`readinto` streams, truncation errors, and
       readonly/non-contiguous/big-endian `read_tensor_mx` fallback.
    3. `tracemalloc` heap receipts on a real `32 MiB` `BF16` tensor:
       `read_tensor_mx` peak `< 0.1 MiB` (vs `64 MiB`), `read_tensor_np` and
       `load_safetensors_file` peak `<= 33 MiB` (vs `64 MiB`).
  Part B (`cold_head.py`):
    4. `0.0 ULP` `BitWovenQ8ColdLMHead` parity across Hybrid (`hi4_resident=True`), Pure-SSD
       (`hi4_resident=False`), `perm_surv`, `active_vocab < full_vocab`, `use_delta_path={True,False}`,
       `use_tile_filter={True,False}`, `_read_stored_rows`, and `_resolve_resident_scales_with_bytes`
       (including non-finite `s_hi4` disk-scale fallback).
    5. `< 0.1 MiB` NumPy staging peak (`tracemalloc`) on delta-path spans (`_read_spans_mx` +
       `_raw_np_view` + direct MLX `s_b`/`b_b` indexing) and dense `_read_tile_filtered_mx`.
    6. `SafeTensorMMap.read_into` buffered path (`use_mmap=False, nocache=False`) via `os.preadv`:
       `< 0.5 MiB` heap on `32 MiB` tensor, partial `preadv` + `EINTR`, `ENOSYS` / missing `preadv`
       bounded `4 MiB` chunked fallback, and short-read `OSError`.
    7. Closed-FD guard parity: `BitWovenQ8ColdLMHead._read_range_mx(closed, 0, 0)` raises
       `RuntimeError`, `SafeTensorRange.read_rows_into` aligns with `_fd is None and _map is None`,
       and `_read_tile_filtered_into`/`_read_tile_filtered_mx` fail closed.
  Part C1 (`cold_head.py`):
    8. `_try_alloc_zero_copy_mx_view` NumPy 1.26 silent-copy guard (`not view.flags.owndata and
       view.base is not None`, NEVER `view.base is dst`): zero-copy accepted on MLX + NumPy 2.x
       (where `view.base` is a `memoryview`), while simulated NumPy 1.26 `copy=False` silent copy
       falls back cleanly with `0.0 ULP` parity across `read_rows_to_mx`, `read_all_to_mx`,
       `ColdLMHead`, `_read_spans_mx`, `_read_tile_filtered_mx`, and `BitWovenQ8ColdLMHead.topk_exact`
       (zero all-zero corruption).
"""

from __future__ import annotations

import builtins
import errno
import gc
import io
import json
import os
from pathlib import Path
import site
import struct
import subprocess
import sys
import tracemalloc
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import cold_head as cold_head_mod
from fast_shared import safetensors_stream as st_stream_mod
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    ColdLMHead,
    SafeTensorMMap,
    _DARWIN_NOCACHE_ALIGN,
    _try_alloc_zero_copy_mx_view,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
)
from fast_shared.safetensors_stream import (
    SAFETENSORS_DTYPE_ITEMSIZE,
    SAFETENSORS_NP_DTYPES,
    TensorLocation,
    load_safetensors_file,
    read_tensor_mx,
    read_tensor_np,
    scan_safetensors_file,
    write_safetensors_raw_atomic,
)


@pytest.fixture(autouse=True)
def _cpu_device(monkeypatch: pytest.MonkeyPatch) -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    mx.random.seed(20261216)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _mx_raw_bytes(arr: mx.array, st_dtype: str) -> bytes:
    raw = arr.view(mx.uint16) if st_dtype == "BF16" else arr
    mx.eval(raw)  # guard: allow-eval
    return np.ascontiguousarray(np.asarray(raw)).tobytes(order="C")


def _write_raw_safetensors(
    path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]
) -> int:
    header: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    cur = 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [cur, cur + len(payload)],
        }
        chunks.append(payload)
        cur += len(payload)
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hdr)))
        fp.write(hdr)
        for ch in chunks:
            fp.write(ch)
    return 8 + len(hdr)


def _ref_q8_topk(
    x_f32: mx.array,
    qw: mx.array,
    qs: mx.array,
    qb: mx.array,
    k: int,
    *,
    active_vocab_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    v = int(qw.shape[0]) if active_vocab_size is None else int(active_vocab_size)
    y = mx.quantized_matmul(
        x_f32,
        qw[:v],
        qs[:v].astype(mx.float32),  # guard: allow-fp32
        qb[:v].astype(mx.float32),  # guard: allow-fp32
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(y)  # guard: allow-eval
    return BitWovenQ8ColdLMHead._select_topk_from_scores(
        np.asarray(y, dtype=np.float32), None, k
    )


# ---------------------------------------------------------------------------
# 1. Zero-MLX `python -S` bare imports
# ---------------------------------------------------------------------------


def test_python_dash_s_zero_mlx_imports_safetensors_stream_and_cold_head_cpu(
    tmp_path: Path,
) -> None:
    """`safetensors_stream` imports & runs with zero `mlx` under `python -S`; `cold_head` works MLX-free."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    path_entries = [str(src_dir), *site.getsitepackages()]

    arr_u32 = np.arange(32, dtype=np.dtype("<u4")).reshape(4, 8)
    st_path = tmp_path / "dash_s_probe.safetensors"
    _write_raw_safetensors(st_path, {"w": ("U32", arr_u32.shape, arr_u32.tobytes(order="C"))})

    # (a) safetensors_stream: even with mlx present on sys.path, bare import & NumPy reads never load mlx.
    code_stream = (
        "import sys\n"
        f"sys.path[:0] = {path_entries!r}\n"
        "import numpy as np\n"
        "import fast_shared.safetensors_stream as ss\n"
        "mlx_mods = [k for k in sys.modules if k == 'mlx' or k.startswith('mlx.')]\n"
        "assert not mlx_mods, f'unexpected mlx import in safetensors_stream: {mlx_mods}'\n"
        "locs, _ = ss.scan_safetensors_file(sys.argv[1])\n"
        "t1 = ss.read_tensor_np(locs['w'])\n"
        "tmap, _ = ss.load_safetensors_file(sys.argv[1])\n"
        "assert np.array_equal(t1.array, np.arange(32, dtype='<u4').reshape(4, 8))\n"
        "assert np.array_equal(tmap['w'].array, t1.array)\n"
        "mlx_mods2 = [k for k in sys.modules if k == 'mlx' or k.startswith('mlx.')]\n"
        "assert not mlx_mods2, f'NumPy reads unexpectedly imported mlx: {mlx_mods2}'\n"
    )
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    proc_s = subprocess.run(
        [sys.executable, "-S", "-c", code_stream, str(st_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc_s.returncode == 0, f"stdout={proc_s.stdout!r}\nstderr={proc_s.stderr!r}"

    # (b) cold_head: under `python -S` with mlx blocked, SafeTensorMMap buffered read_into works cleanly.
    code_cold = (
        "import sys\n"
        f"sys.path[:0] = {path_entries!r}\n"
        "import numpy as np\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "sys.modules['mlx.nn'] = None\n"
        "import fast_shared.cold_head as ch\n"
        "assert ch.mx is None\n"
        "assert ch._try_alloc_zero_copy_mx_view((4, 8), 'U32') == (None, None)\n"
        "with ch.SafeTensorMMap(sys.argv[1], use_mmap=False, nocache=False) as sf:\n"
        "    tr = sf.tensor('w')\n"
        "    dst = np.empty((4, 8), dtype='<u4')\n"
        "    tr.read_rows_into(0, 4, dst)\n"
        "    assert np.array_equal(dst, np.arange(32, dtype='<u4').reshape(4, 8))\n"
        "    for fn in (lambda: tr.read_rows_to_mx(0, 2), lambda: tr.read_all_to_mx()):\n"
        "        try:\n"
        "            fn()\n"
        "            raise SystemExit('expected ImportError')\n"
        "        except ImportError:\n"
        "            pass\n"
    )
    proc_c = subprocess.run(
        [sys.executable, "-S", "-c", code_cold, str(st_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc_c.returncode == 0, f"stdout={proc_c.stdout!r}\nstderr={proc_c.stderr!r}"


# ---------------------------------------------------------------------------
# 2. Part A: safetensors_stream 0.0 ULP (all 14 MLX dtypes + F64 + 0-D + empty)
# ---------------------------------------------------------------------------


def test_part_a_safetensors_stream_all_14_dtypes_scalars_empty_and_fallbacks_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bit-exact 0.0 ULP across all 14 MLX dtypes + F64 + 0-D scalars + empty + edge fallbacks."""
    rng = np.random.default_rng(121601)

    bf16_u16 = rng.integers(0, 1 << 16, size=(6, 13), dtype=np.uint16).astype(np.dtype("<u2"))
    bf16_u16[0, :6] = np.array([0x0000, 0x8000, 0x0001, 0x7F80, 0xFF80, 0x7FC0], dtype=np.dtype("<u2"))
    f16_u16 = rng.integers(0, 1 << 16, size=(5, 11), dtype=np.uint16).astype(np.dtype("<u2"))
    f16_u16[0, :6] = np.array([0x0000, 0x8000, 0x0001, 0x7C00, 0xFC00, 0x7E00], dtype=np.dtype("<u2"))
    f32_u32 = rng.integers(0, 1 << 32, size=(4, 9), dtype=np.uint32).astype(np.dtype("<u4"))
    f32_u32[0, :6] = np.array(
        [0x00000000, 0x80000000, 0x00000001, 0x7F800000, 0xFF800000, 0x7FC00000],
        dtype=np.dtype("<u4"),
    )

    mlx_specs: list[tuple[str, str, np.ndarray, Any]] = [
        ("t_bool", "BOOL", rng.integers(0, 2, size=(5, 7)).astype(np.bool_), mx.bool_),
        ("t_u8", "U8", rng.integers(0, 256, size=(5, 9), dtype=np.uint8), mx.uint8),
        ("t_i8", "I8", rng.integers(-128, 128, size=(5, 9), dtype=np.int8), mx.int8),
        ("t_f8e4m3", "F8_E4M3", rng.integers(0, 256, size=(4, 8), dtype=np.uint8), mx.uint8),
        ("t_f8e5m2", "F8_E5M2", rng.integers(0, 256, size=(4, 8), dtype=np.uint8), mx.uint8),
        ("t_u16", "U16", rng.integers(0, 1 << 16, size=(4, 7), dtype=np.uint16).astype("<u2"), mx.uint16),
        ("t_i16", "I16", rng.integers(-32768, 32768, size=(4, 7), dtype=np.int16).astype("<i2"), mx.int16),
        ("t_f16", "F16", f16_u16.view(np.dtype("<f2")), mx.float16),
        ("t_bf16", "BF16", bf16_u16, mx.bfloat16),
        ("t_u32", "U32", rng.integers(0, 1 << 32, size=(3, 5, 4), dtype=np.uint32).astype("<u4"), mx.uint32),
        ("t_i32", "I32", rng.integers(-(1 << 31), (1 << 31) - 1, size=(3, 7), dtype=np.int32).astype("<i4"), mx.int32),
        ("t_f32", "F32", f32_u32.view(np.dtype("<f4")), mx.float32),  # guard: allow-fp32
        ("t_u64", "U64", rng.integers(0, 1 << 63, size=(3, 5), dtype=np.uint64).astype("<u8"), mx.uint64),
        ("t_i64", "I64", rng.integers(-(1 << 62), (1 << 62) - 1, size=(3, 5), dtype=np.int64).astype("<i8"), mx.int64),
    ]
    assert len(mlx_specs) == 14

    f64_arr = np.array([[0.0, -0.0, 1.5, -1e-300, 1e300, np.inf, -np.inf, np.nan]], dtype=np.dtype("<f8"))

    raw_map: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for name, st_dt, arr, _ in mlx_specs:
        raw_map[name] = (st_dt, arr.shape, np.ascontiguousarray(arr).tobytes(order="C"))
        # 0-D scalar for every single one of the 14 dtypes!
        sc_arr = np.asarray(arr.reshape(-1)[0], dtype=SAFETENSORS_NP_DTYPES[st_dt]).reshape(())
        raw_map[f"{name}_scalar"] = (st_dt, (), sc_arr.tobytes(order="C"))
        # Empty 2-D tensor for every single one of the 14 dtypes!
        raw_map[f"{name}_empty"] = (st_dt, (0, 4), b"")

    raw_map["t_f64"] = ("F64", f64_arr.shape, f64_arr.tobytes(order="C"))
    raw_map["t_f64_scalar"] = ("F64", (), np.asarray(f64_arr[0, 2], dtype=np.dtype("<f8")).tobytes(order="C"))
    raw_map["t_f64_empty"] = ("F64", (0,), b"")

    shard_path = tmp_path / "all_14_plus_f64.safetensors"
    write_safetensors_raw_atomic(shard_path, raw_map, metadata={"suite": "fs-g5cx"})

    locs, meta = scan_safetensors_file(shard_path)
    assert meta == {"suite": "fs-g5cx"}
    loaded_all, loaded_meta = load_safetensors_file(shard_path)
    assert loaded_meta == {"suite": "fs-g5cx"}

    with shard_path.open("rb") as cached_fp:
        fp_cache: dict[Path, Any] = {shard_path: cached_fp}
        for name, st_dt, ref_arr, exp_mx_dt in mlx_specs:
            ref_bytes = np.ascontiguousarray(ref_arr).tobytes(order="C")

            # Normal tensor: read_tensor_mx (uncached + fp_cache), read_tensor_np, load_safetensors_file
            mx_uncached = read_tensor_mx(locs[name])
            mx_cached = read_tensor_mx(locs[name], fp_cache=fp_cache)
            assert mx_uncached.shape == ref_arr.shape and mx_uncached.dtype == exp_mx_dt
            assert mx_cached.shape == ref_arr.shape and mx_cached.dtype == exp_mx_dt
            assert _mx_raw_bytes(mx_uncached, st_dt) == ref_bytes
            assert _mx_raw_bytes(mx_cached, st_dt) == ref_bytes

            np_single = read_tensor_np(locs[name], fp_cache=fp_cache)
            assert np_single.dtype == st_dt and np_single.shape == ref_arr.shape
            assert np.ascontiguousarray(np_single.array).tobytes(order="C") == ref_bytes
            assert np.ascontiguousarray(loaded_all[name].array).tobytes(order="C") == ref_bytes

            # 0-D scalar
            sc_key = f"{name}_scalar"
            sc_bytes = raw_map[sc_key][2]
            sc_mx = read_tensor_mx(locs[sc_key], fp_cache=fp_cache)
            assert sc_mx.shape == () and sc_mx.dtype == exp_mx_dt
            assert _mx_raw_bytes(sc_mx, st_dt) == sc_bytes
            sc_np = read_tensor_np(locs[sc_key], fp_cache=fp_cache)
            assert sc_np.shape == () and sc_np.array.shape == ()
            assert sc_np.array.tobytes(order="C") == sc_bytes
            assert loaded_all[sc_key].array.shape == ()
            assert loaded_all[sc_key].array.tobytes(order="C") == sc_bytes

            # Empty tensor
            em_key = f"{name}_empty"
            em_mx = read_tensor_mx(locs[em_key], fp_cache=fp_cache)
            assert em_mx.shape == (0, 4) and em_mx.dtype == exp_mx_dt
            em_np = read_tensor_np(locs[em_key], fp_cache=fp_cache)
            assert em_np.shape == (0, 4) and em_np.array.shape == (0, 4)
            assert loaded_all[em_key].array.shape == (0, 4)

    # F64 works in NumPy paths (including 0-D scalar & empty) and cleanly rejects MLX decode.
    assert read_tensor_np(locs["t_f64"]).array.tobytes(order="C") == f64_arr.tobytes(order="C")
    assert loaded_all["t_f64"].array.tobytes(order="C") == f64_arr.tobytes(order="C")
    assert read_tensor_np(locs["t_f64_scalar"]).array.shape == ()
    assert read_tensor_np(locs["t_f64_empty"]).array.shape == (0,)
    with pytest.raises(ValueError, match="Unsupported MLX decode dtype"):
        read_tensor_mx(locs["t_f64"])
    with pytest.raises(ValueError, match="Unsupported MLX decode dtype"):
        read_tensor_mx(locs["t_f64_empty"])

    # Partial `readinto` loop (returning <= 17 bytes per call) + non-`readinto` stream fallback.
    raw_file = shard_path.read_bytes()

    class _PartialReadintoStream:
        def __init__(self, data: bytes, max_step: int = 17) -> None:
            self._bio = io.BytesIO(data)
            self._max_step = max_step
            self.calls = 0

        def seek(self, pos: int) -> int:
            return self._bio.seek(pos)

        def readinto(self, buf: Any) -> int:
            self.calls += 1
            mv = memoryview(buf).cast("B")
            try:
                take = min(self._max_step, len(mv))
                chunk = self._bio.read(take)
                mv[: len(chunk)] = chunk
                return len(chunk)
            finally:
                mv.release()

    class _ReadOnlyStream:
        def __init__(self, data: bytes) -> None:
            self._bio = io.BytesIO(data)

        def seek(self, pos: int) -> int:
            return self._bio.seek(pos)

        def read(self, n: int) -> bytes:
            return self._bio.read(n)

    p_stream = _PartialReadintoStream(raw_file, max_step=17)
    got_partial_mx = read_tensor_mx(locs["t_bf16"], fp_cache={shard_path: p_stream})
    assert p_stream.calls >= 8
    assert _mx_raw_bytes(got_partial_mx, "BF16") == bf16_u16.tobytes(order="C")

    ro_stream = _ReadOnlyStream(raw_file)
    got_ro_np = read_tensor_np(locs["t_f32"], fp_cache={shard_path: ro_stream})
    assert got_ro_np.array.tobytes(order="C") == raw_map["t_f32"][2]

    # Truncated file stream raises ValueError("Truncated ...") in both read_tensor_mx and read_tensor_np.
    trunc_stream = _PartialReadintoStream(raw_file[: locs["t_bf16"].data_start + 5], max_step=17)
    with pytest.raises(ValueError, match="Truncated"):
        read_tensor_mx(locs["t_bf16"], fp_cache={shard_path: trunc_stream})
    with pytest.raises(ValueError, match="Truncated"):
        read_tensor_np(locs["t_bf16"], fp_cache={shard_path: trunc_stream})

    # Clean fallback in read_tensor_mx when memoryview is readonly or raises BufferError.
    orig_mv = builtins.memoryview

    class _ReadOnlyMV:
        readonly = True
        c_contiguous = True
        ndim = 2
        strides = (26, 2)

        def release(self) -> None:
            pass

    monkeypatch.setattr(st_stream_mod, "memoryview", lambda _obj: _ReadOnlyMV(), raising=False)
    fb_ro = read_tensor_mx(locs["t_bf16"])
    assert fb_ro.dtype == mx.bfloat16
    assert _mx_raw_bytes(fb_ro, "BF16") == bf16_u16.tobytes(order="C")

    def _boom_mv(_obj: Any) -> Any:
        raise BufferError("synthetic non-exportable buffer")

    monkeypatch.setattr(st_stream_mod, "memoryview", _boom_mv, raising=False)
    fb_be = read_tensor_mx(locs["t_u32"])
    assert fb_be.dtype == mx.uint32
    assert _mx_raw_bytes(fb_be, "U32") == raw_map["t_u32"][2]
    monkeypatch.setattr(st_stream_mod, "memoryview", orig_mv, raising=False)

    # Byte size mismatch raises ValueError cleanly.
    bad_loc = TensorLocation(
        shard=shard_path,
        key="bad",
        dtype="U32",
        shape=(4, 4),
        data_start=locs["t_u32"].data_start,
        data_end=locs["t_u32"].data_start + 8,
    )
    with pytest.raises(ValueError, match="Byte size mismatch"):
        read_tensor_mx(bad_loc)
    with pytest.raises(ValueError, match="Byte size mismatch"):
        read_tensor_np(bad_loc)


def test_part_a_safetensors_stream_32mib_tracemalloc_receipts_cpu(tmp_path: Path) -> None:
    """`32 MiB` BF16 tensor: `read_tensor_mx` peak `< 0.1 MiB`, `read_tensor_np`/`load_safetensors_file` `<= 33 MiB`."""
    n_rows, n_cols = 4096, 4096  # 4096 * 4096 * 2 B = 32 MiB exact
    ref_u16 = (np.arange(n_rows * n_cols, dtype=np.uint32) * np.uint32(2654435761) >> np.uint32(16)).astype(
        np.dtype("<u2")
    ).reshape(n_rows, n_cols)
    assert ref_u16.nbytes == 32 << 20

    st_path = tmp_path / "bf16_32mib.safetensors"
    _write_raw_safetensors(st_path, {"w": ("BF16", ref_u16.shape, ref_u16.tobytes(order="C"))})
    locs, _ = scan_safetensors_file(st_path)
    loc = locs["w"]

    # Warm MLX CPU allocator once before measuring tracemalloc.
    _warm = mx.zeros((8,), dtype=mx.uint16, stream=mx.cpu)
    mx.eval(_warm)  # guard: allow-eval
    del _warm

    # 1. read_tensor_mx: < 0.1 MiB Python/NumPy heap peak (vs 64 MiB prior triple-copy!)
    gc.collect()
    tracemalloc.start()
    got_mx = read_tensor_mx(loc)
    _, peak_mx = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_mx < int(0.1 * (1 << 20)), f"read_tensor_mx 32 MiB peak {peak_mx} B >= 0.1 MiB"
    assert got_mx.shape == ref_u16.shape and got_mx.dtype == mx.bfloat16
    mx.eval(got_mx)  # guard: allow-eval
    np.testing.assert_array_equal(np.asarray(got_mx.view(mx.uint16), dtype=np.uint16), ref_u16)
    del got_mx

    # 2. read_tensor_np: <= 33 MiB heap peak (single 32 MiB output array vs 64 MiB prior double-copy!)
    gc.collect()
    tracemalloc.start()
    got_np = read_tensor_np(loc)
    _, peak_np = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_np <= 33 << 20, f"read_tensor_np 32 MiB peak {peak_np} B > 33 MiB"
    np.testing.assert_array_equal(got_np.array, ref_u16)
    del got_np

    # 3. load_safetensors_file: <= 33 MiB heap peak
    gc.collect()
    tracemalloc.start()
    got_map, _ = load_safetensors_file(st_path)
    _, peak_load = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_load <= 33 << 20, f"load_safetensors_file 32 MiB peak {peak_load} B > 33 MiB"
    np.testing.assert_array_equal(got_map["w"].array, ref_u16)
    del got_map


# ---------------------------------------------------------------------------
# 3. Part B: BitWovenQ8ColdLMHead delta-path, tile-filter, preadv, closed-FD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hi4_resident", [True, False])
@pytest.mark.parametrize("use_perm_surv", [False, True])
@pytest.mark.parametrize("use_active_vocab_sub", [False, True])
@pytest.mark.parametrize("use_tile_filter", [False, True])
def test_part_b_bitwoven_zero_ulp_matrix_delta_and_tile_filter_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hi4_resident: bool,
    use_perm_surv: bool,
    use_active_vocab_sub: bool,
    use_tile_filter: bool,
) -> None:
    """0.0 ULP parity across Hybrid/Pure-SSD x perm_surv x active_vocab<full_vocab x delta/tile_filter."""
    rng = np.random.default_rng(121620)
    # Choose vocab large enough to trigger `use_delta_path=True` (`> 512` Pure-SSD, `> 4096` Hybrid)
    # when `union_gate_max_frac=1.0`, while staying fast on pure CPU (`D=128`).
    full_v = 5632 if hi4_resident else 1536
    active_v = (full_v - 197) if use_active_vocab_sub else full_v
    dim = 128

    # Construct tightly clustered weights + B=12 batch so Pass-1 union exceeds `4096` (Hybrid) /
    # `512` (Pure-SSD) -> exercises `use_delta_path=True` on every matrix cell!
    w_np = (rng.standard_normal((full_v, dim)) * 0.04).astype(np.float32)
    if active_v < full_v:
        w_np[full_v - 5] *= 5.0  # inactive outlier must NEVER leak into top-k!

    qw8, qs8, qb8 = mx.quantize(mx.array(w_np, dtype=mx.bfloat16), group_size=64, bits=8, mode="affine")
    mx.eval(qw8, qs8, qb8)  # guard: allow-eval

    cal_counts = rng.integers(0, 50, size=(full_v,), dtype=np.int32) if use_perm_surv else None
    packed = pack_q8_g64_to_hi4_lo4(
        qw8,
        qs8,
        qb8,
        cal_surv_counts=cal_counts,
        permute_by_survival=use_perm_surv,
    )
    hi_p = tmp_path / "bw_hi4.safetensors"
    lo_p = tmp_path / "bw_lo4.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    # Batch B=12 queries -> union of surviving hi4 candidates exceeds delta threshold (>4096 / >512).
    x_np = (rng.standard_normal((12, dim)) * 0.15).astype(np.float32)
    x_f32 = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
    mx.eval(x_f32)  # guard: allow-eval
    ref_ids, ref_vals = _ref_q8_topk(x_f32, qw8, qs8, qb8, 8, active_vocab_size=active_v)

    # page_amp_max_frac=0.0 forces `use_tile_filter=True`; 100.0 forces `use_tile_filter=False`.
    pamp = 0.0 if use_tile_filter else 100.0
    with BitWovenQ8ColdLMHead(
        hi_p,
        lo_p,
        active_v,
        hi4_resident=hi4_resident,
        lo4_resident=False,
        nocache=True,
        tile_rows=512,
        union_gate_max_frac=1.0,
        page_amp_max_frac=pamp,
    ) as bw:
        # Spy on _read_tile_filtered_mx / _read_spans_mx / _read_spans_np to confirm new zero-copy paths fire!
        tf_mx_calls = 0
        sp_mx_calls = 0
        sp_np_calls = 0
        orig_tf_mx = bw._read_tile_filtered_mx
        orig_sp_mx = bw._read_spans_mx
        orig_sp_np = bw._read_spans_np

        def _spy_tf_mx(t: Any, ids: np.ndarray) -> tuple[mx.array, int]:
            nonlocal tf_mx_calls
            tf_mx_calls += 1
            return orig_tf_mx(t, ids)

        def _spy_sp_mx(t: Any, spans: Any, tot: int) -> mx.array:
            nonlocal sp_mx_calls
            sp_mx_calls += 1
            return orig_sp_mx(t, spans, tot)

        def _spy_sp_np(t: Any, spans: Any, tot: int) -> np.ndarray:
            nonlocal sp_np_calls
            sp_np_calls += 1
            return orig_sp_np(t, spans, tot)

        monkeypatch.setattr(bw, "_read_tile_filtered_mx", _spy_tf_mx)
        monkeypatch.setattr(bw, "_read_spans_mx", _spy_sp_mx)
        monkeypatch.setattr(bw, "_read_spans_np", _spy_sp_np)

        # 1) Delta-path regime (`union_ids.size > 4096` for Hybrid, `> 512` for Pure-SSD)
        got_ids, got_vals = bw.topk_exact(x_f32, top_k=8, precision="fp32")
        mx.eval(got_ids, got_vals)  # guard: allow-eval
        np.testing.assert_array_equal(np.asarray(got_ids), ref_ids)
        np.testing.assert_array_equal(np.asarray(got_vals), ref_vals)
        assert int(np.max(np.asarray(got_ids))) < active_v

        delta_thresh = 4096 if hi4_resident else 512
        assert bw.last_stats["n_union"] > delta_thresh, (
            f"Expected use_delta_path=True (n_union={bw.last_stats['n_union']} > {delta_thresh})"
        )
        if use_tile_filter:
            assert bw.last_stats["lo4_io_mode"] == "seq_filtered_union"
            assert tf_mx_calls >= (2 if hi4_resident else 4)
        else:
            assert bw.last_stats["lo4_io_mode"] == "sparse_spans"
            assert sp_mx_calls >= (2 if hi4_resident else 4)
            # In Hybrid delta-path sparse_spans, _read_spans_np must NEVER be called at all!
            if hi4_resident:
                assert sp_np_calls == 0

        # 2) Non-delta sparse path: plant a sharp query matching row 17 so only a tiny union survives!
        x_sharp = mx.array(w_np[17:18] * 40.0, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(x_sharp)  # guard: allow-eval
        ref_s_ids, ref_s_vals = _ref_q8_topk(x_sharp, qw8, qs8, qb8, 4, active_vocab_size=active_v)
        got_s_ids, got_s_vals = bw.topk_exact(x_sharp, top_k=4, precision="fp32")
        mx.eval(got_s_ids, got_s_vals)  # guard: allow-eval
        np.testing.assert_array_equal(np.asarray(got_s_ids), ref_s_ids)
        np.testing.assert_array_equal(np.asarray(got_s_vals), ref_s_vals)
        assert bw.last_stats["n_union"] <= delta_thresh

        # 3) `_read_stored_rows` (`bw.rows(...)`) with both sparse & dense indices (exercises tile-filter mx)
        sample_idx = np.array([0, 1, 2, 17, 100, active_v - 1], dtype=np.int64)
        hr = bw.rows(sample_idx)
        idx_mx = mx.array(sample_idx.astype(np.int32), dtype=mx.int32)
        mx.eval(hr.weight, hr.scales, hr.biases)  # guard: allow-eval
        np.testing.assert_array_equal(np.asarray(hr.weight), np.asarray(qw8[idx_mx]))
        np.testing.assert_array_equal(
            np.asarray(hr.scales.view(mx.uint16)), np.asarray(qs8[idx_mx].view(mx.uint16))
        )
        np.testing.assert_array_equal(
            np.asarray(hr.biases.view(mx.uint16)), np.asarray(qb8[idx_mx].view(mx.uint16))
        )

        # 4) `_resolve_resident_scales_with_bytes` non-finite `s_hi4` disk fallback via `_read_tile_filtered_mx`
        if hi4_resident:
            orig_fin = bw._s_hi4_all_finite
            bw._s_hi4_all_finite = False
            try:
                stored_sample = np.array([0, 1, 2, 3, 200, 201, 513, 514], dtype=np.int64)
                s_tf, b_tf = bw._resolve_resident_scales_with_bytes(stored_sample, use_tile_filter=True)
                s_sp, b_sp = bw._resolve_resident_scales_with_bytes(stored_sample, use_tile_filter=False)
                assert b_tf > 0 and b_sp > 0
                assert _mx_raw_bytes(s_tf, bw._t_scales.kind) == _mx_raw_bytes(s_sp, bw._t_scales.kind)
            finally:
                bw._s_hi4_all_finite = orig_fin


def test_part_b_delta_path_spans_and_tile_filtered_mx_tracemalloc_cpu(tmp_path: Path) -> None:
    """Delta-path `_read_spans_mx` & dense `_read_tile_filtered_mx` stay `< 0.1 MiB` NumPy staging peak."""
    rng = np.random.default_rng(121630)
    # 5,120 rows x D=1024 -> w_lo4 is 5120 * 128 * 4 B = 2.5 MiB; scales/biases/b_hi4 = 160 KiB each.
    # Plus a standalone 4 MiB BF16 tensor for tile-filtered tracemalloc check.
    v_rows, dim = 5120, 1024
    w_np = (rng.standard_normal((v_rows, dim)) * 0.05).astype(np.float32)
    qw8, qs8, qb8 = mx.quantize(mx.array(w_np, dtype=mx.bfloat16), group_size=64, bits=8, mode="affine")
    mx.eval(qw8, qs8, qb8)  # guard: allow-eval
    packed = pack_q8_g64_to_hi4_lo4(qw8, qs8, qb8)
    hi_p = tmp_path / "bw_tm_hi4.safetensors"
    lo_p = tmp_path / "bw_tm_lo4.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    with BitWovenQ8ColdLMHead(
        hi_p,
        lo_p,
        v_rows,
        hi4_resident=False,
        lo4_resident=False,
        nocache=True,
        tile_rows=1024,
        io_workers=1,
        union_gate_max_frac=1.0,
        page_amp_max_frac=100.0,
    ) as bw:
        # Warm thread-local Darwin page-aligned scratch + MLX allocator before tracemalloc.
        _ = bw._t_w_lo4.read_rows_to_mx(0, 1)

        # (a) Delta-path 5,120-row multi-span read (2 dense spans totaling 4,608 rows = ~2.6 MiB total)
        spans_lo = [
            (0, 2304, np.arange(2304, dtype=np.int64)),
            (2560, 4864, np.arange(2304, dtype=np.int64)),
        ]
        n_tot = 4608
        band_loc = np.array([3, 19, 1024, 4095], dtype=np.int64)
        band_loc_mx = mx.array(band_loc.astype(np.int32), dtype=mx.int32)
        mx.eval(band_loc_mx)  # guard: allow-eval

        gc.collect()
        tracemalloc.start()
        w_lo_sub = bw._read_spans_mx(bw._t_w_lo4, spans_lo, n_tot)
        s_sub = bw._read_spans_mx(bw._t_scales, spans_lo, n_tot)
        b_sub = bw._read_spans_mx(bw._t_biases, spans_lo, n_tot)
        b_hi_sub = bw._read_spans_mx(bw._t_b_hi4, spans_lo, n_tot)
        w_lo_view, w_lo_alias = bw._raw_np_view(w_lo_sub, bw._t_w_lo4.kind)
        w_lo_b_np = w_lo_view[band_loc]
        del w_lo_view, w_lo_alias
        s_b = s_sub[band_loc_mx]
        b_b = b_sub[band_loc_mx]
        _, peak_delta = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert peak_delta < int(0.1 * (1 << 20)), (
            f"Delta-path _read_spans_mx + _raw_np_view peak {peak_delta} B >= 0.1 MiB"
        )
        # Bit-exact parity vs _read_spans_np reference
        ref_w_lo_np = bw._read_spans_np(bw._t_w_lo4, spans_lo, n_tot)
        ref_s_np = bw._read_spans_np(bw._t_scales, spans_lo, n_tot)
        ref_b_np = bw._read_spans_np(bw._t_biases, spans_lo, n_tot)
        ref_bhi_np = bw._read_spans_np(bw._t_b_hi4, spans_lo, n_tot)
        np.testing.assert_array_equal(w_lo_b_np, ref_w_lo_np[band_loc])
        assert _mx_raw_bytes(s_b, bw._t_scales.kind) == ref_s_np[band_loc].tobytes(order="C")
        assert _mx_raw_bytes(b_b, bw._t_biases.kind) == ref_b_np[band_loc].tobytes(order="C")
        assert _mx_raw_bytes(b_hi_sub, bw._t_b_hi4.kind) == ref_bhi_np.tobytes(order="C")
        del w_lo_sub, s_sub, b_sub, b_hi_sub, s_b, b_b

        # (b) Dense multi-tile `_read_tile_filtered_mx` (5,120 rows -> 2.5 MiB w_lo4): `< 0.1 MiB` peak!
        all_ids = np.arange(v_rows, dtype=np.int64)
        gc.collect()
        tracemalloc.start()
        tf_mx, bytes_tf = bw._read_tile_filtered_mx(bw._t_w_lo4, all_ids)
        _, peak_tf = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak_tf < int(0.1 * (1 << 20)), (
            f"Dense _read_tile_filtered_mx peak {peak_tf} B >= 0.1 MiB"
        )
        ref_tf_np, bytes_ref = bw._read_tile_filtered_np(bw._t_w_lo4, all_ids)
        assert bytes_tf == bytes_ref
        assert _mx_raw_bytes(tf_mx, bw._t_w_lo4.kind) == ref_tf_np.tobytes(order="C")

        # (c) Sparse multi-tile `_read_tile_filtered_mx` + empty ids parity
        sparse_ids = np.array([0, 3, 17, 1024, 1029, 4099, 5119], dtype=np.int64)
        sp_mx, b_sp_mx = bw._read_tile_filtered_mx(bw._t_biases, sparse_ids)
        sp_np, b_sp_np = bw._read_tile_filtered_np(bw._t_biases, sparse_ids)
        assert b_sp_mx == b_sp_np
        assert sp_mx.dtype == mx.bfloat16
        assert _mx_raw_bytes(sp_mx, bw._t_biases.kind) == sp_np.tobytes(order="C")

        em_mx, b_em = bw._read_tile_filtered_mx(bw._t_biases, np.empty((0,), dtype=np.int64))
        assert b_em == 0 and em_mx.shape == (0, bw._t_biases.shape[1]) and em_mx.dtype == mx.bfloat16


def test_part_b_safetensor_mmap_buffered_read_into_preadv_and_fallback_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Buffered `SafeTensorMMap.read_into` (`use_mmap=False, nocache=False`) uses `os.preadv` (`< 0.5 MiB` on `32 MiB`) + bounded 4 MiB fallback."""
    # 32 MiB U16 tensor (4096 x 4096 x 2 B)
    ref_u16 = (np.arange(4096 * 4096, dtype=np.uint32) * np.uint32(2246822519) >> np.uint32(16)).astype(
        np.dtype("<u2")
    ).reshape(4096, 4096)
    assert ref_u16.nbytes == 32 << 20
    st_path = tmp_path / "buffered_32mib.safetensors"
    _write_raw_safetensors(st_path, {"w": ("BF16", ref_u16.shape, ref_u16.tobytes(order="C"))})

    # Warm MLX CPU allocator once before tracemalloc.
    _warm = mx.zeros((8,), dtype=mx.uint16, stream=mx.cpu)
    mx.eval(_warm)  # guard: allow-eval
    del _warm

    with SafeTensorMMap(st_path, use_mmap=False, nocache=False) as sf:
        assert sf.use_mmap is False and sf.nocache is False and sf._nocache_requested is False
        tr = sf.tensor("w")

        # 1) Full 32 MiB buffered `read_all_to_mx` -> `read_into` -> `os.preadv`: `< 0.5 MiB` heap!
        gc.collect()
        tracemalloc.start()
        got_mx = tr.read_all_to_mx()
        _, peak_buf = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak_buf < int(0.5 * (1 << 20)), (
            f"Buffered SafeTensorMMap.read_into 32 MiB peak {peak_buf} B >= 0.5 MiB"
        )
        assert got_mx.dtype == mx.bfloat16 and got_mx.shape == ref_u16.shape
        mx.eval(got_mx)  # guard: allow-eval
        np.testing.assert_array_equal(np.asarray(got_mx.view(mx.uint16), dtype=np.uint16), ref_u16)
        del got_mx

        # 2) Partial `os.preadv` (<= 4096 B per call) + `EINTR` retry loop with clean sub-mv release
        if hasattr(os, "preadv"):
            real_preadv = os.preadv
            state = {"calls": 0, "eintr_left": 2}

            def _partial_eintr_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
                state["calls"] += 1
                if state["eintr_left"] > 0:
                    state["eintr_left"] -= 1
                    raise OSError(errno.EINTR, "Interrupted system call")
                mv0 = buffers[0]
                take = min(len(mv0), 4096)
                sub = mv0[:take]
                try:
                    return int(real_preadv(fd, [sub], offset))
                finally:
                    sub.release()

            monkeypatch.setattr(os, "preadv", _partial_eintr_preadv)
            got_part = tr.read_rows_to_mx(10, 8)  # 8 * 4096 * 2 = 64 KiB -> >= 16 partial calls + 2 EINTR
            assert state["eintr_left"] == 0 and state["calls"] >= 18
            mx.eval(got_part)  # guard: allow-eval
            np.testing.assert_array_equal(
                np.asarray(got_part.view(mx.uint16), dtype=np.uint16), ref_u16[10:18]
            )

            # 3) Short EOF from `os.preadv` raises `OSError("short safetensors read")`
            monkeypatch.setattr(os, "preadv", lambda fd, bufs, off: 0)
            with pytest.raises(OSError, match="short safetensors read"):
                tr.read_rows_to_mx(0, 1)

            # 4) `ENOSYS` from `os.preadv` falls back cleanly to bounded 4 MiB chunked `_pread_exact`
            def _enosys_preadv(fd: int, bufs: list[memoryview], off: int) -> int:
                raise OSError(errno.ENOSYS, "Function not implemented")

            monkeypatch.setattr(os, "preadv", _enosys_preadv)
            got_enosys = tr.read_rows_to_mx(20, 4)
            mx.eval(got_enosys)  # guard: allow-eval
            np.testing.assert_array_equal(
                np.asarray(got_enosys.view(mx.uint16), dtype=np.uint16), ref_u16[20:24]
            )
            monkeypatch.setattr(os, "preadv", real_preadv)

        # 5) Missing `os.preadv` (`None`) -> bounded 4 MiB chunked `_pread_exact` fallback
        #    Read 12 MiB (1536 rows x 4096 x 2 B) -> peak must stay bounded <= 5.5 MiB (never 12 MiB!)
        monkeypatch.setattr(os, "preadv", None, raising=False)
        gc.collect()
        tracemalloc.start()
        got_fb = tr.read_rows_to_mx(0, 1536)
        _, peak_fb = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert peak_fb < int(5.5 * (1 << 20)), (
            f"Chunked _pread_exact fallback peak {peak_fb} B >= 5.5 MiB on 12 MiB read"
        )
        mx.eval(got_fb)  # guard: allow-eval
        np.testing.assert_array_equal(
            np.asarray(got_fb.view(mx.uint16), dtype=np.uint16), ref_u16[:1536]
        )


def test_part_b_closed_fd_guards_read_range_mx_and_read_rows_into_cpu(tmp_path: Path) -> None:
    """Closed-FD guards: `_read_range_mx(closed, 0, 0)` raises `RuntimeError`, `read_rows_into` aligns with `_fd/_map`."""
    arr = np.arange(64, dtype=np.dtype("<u4")).reshape(8, 8)
    st_path = tmp_path / "closed_guards.safetensors"
    _write_raw_safetensors(st_path, {"w": ("U32", arr.shape, arr.tobytes(order="C"))})

    for use_mmap, nocache in ((False, True), (False, False), (True, False)):
        sf = SafeTensorMMap(st_path, use_mmap=use_mmap, nocache=nocache)
        tr = sf.tensor("w")
        sf.close()
        assert sf._fd is None and sf._map is None

        with pytest.raises(RuntimeError, match="SafeTensorMMap is closed"):
            BitWovenQ8ColdLMHead._read_range_mx(tr, 0, 0)
        with pytest.raises(RuntimeError, match="SafeTensorMMap is closed"):
            BitWovenQ8ColdLMHead._read_range_mx(tr, 0, 2)
        with pytest.raises(RuntimeError, match="SafeTensorMMap is closed"):
            tr.read_rows_into(0, 0, np.empty((0, 8), dtype=np.dtype("<u4")))
        with pytest.raises(RuntimeError, match="SafeTensorMMap is closed"):
            tr.read_rows_into(0, 2, np.empty((2, 8), dtype=np.dtype("<u4")))

    # Verify `read_rows_into` closed guard aligns with `self.file._fd is None and self.file._map is None`:
    # if `_map` is still live while `_fd` is None, `read_rows_into` still reads cleanly via `_map`!
    sf_mm = SafeTensorMMap(st_path, use_mmap=True, nocache=False)
    saved_fd = sf_mm._fd
    assert saved_fd is not None and sf_mm._map is not None
    try:
        sf_mm._fd = None
        dst = np.empty((3, 8), dtype=np.dtype("<u4"))
        sf_mm.tensor("w").read_rows_into(2, 3, dst)
        np.testing.assert_array_equal(dst, arr[2:5])
    finally:
        sf_mm._fd = saved_fd
        sf_mm.close()

    # Verify `_read_tile_filtered_into` and `_read_tile_filtered_mx` also fail closed.
    rng = np.random.default_rng(121640)
    w_bw = mx.array((rng.standard_normal((64, 128)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
    qw8, qs8, qb8 = mx.quantize(w_bw, group_size=64, bits=8, mode="affine")
    mx.eval(qw8, qs8, qb8)  # guard: allow-eval
    hi_p = tmp_path / "closed_bw_hi4.safetensors"
    lo_p = tmp_path / "closed_bw_lo4.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, pack_q8_g64_to_hi4_lo4(qw8, qs8, qb8))
    bw = BitWovenQ8ColdLMHead(hi_p, lo_p, 64, hi4_resident=False, lo4_resident=False, nocache=True)
    tr_lo = bw._t_w_lo4
    bw.close()
    with pytest.raises(RuntimeError, match="SafeTensorMMap is closed"):
        bw._read_tile_filtered_into(tr_lo, np.empty((0,), dtype=np.int64), np.empty((0, tr_lo.shape[1]), dtype="<u4"))
    with pytest.raises(RuntimeError, match="SafeTensorMMap is closed"):
        bw._read_tile_filtered_mx(tr_lo, np.array([0, 1], dtype=np.int64))


# ---------------------------------------------------------------------------
# 4. Part C1: NumPy 1.26 silent-copy guard in `_try_alloc_zero_copy_mx_view`
# ---------------------------------------------------------------------------


def test_part_c1_numpy_126_silent_copy_guard_zero_all_zero_corruption_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_try_alloc_zero_copy_mx_view` accepts real MLX+NumPy 2.x memoryview base & rejects NumPy 1.26 silent copy."""
    # 1) Real MLX + NumPy 2.x: zero-copy succeeds across all 8 kinds (even though `view.base is dst == False`!).
    for kind in cold_head_mod.SAFETENSORS_DTYPES:
        for shape in ((4, 8), (), (0, 8)):
            dst, view = _try_alloc_zero_copy_mx_view(shape, kind)
            assert dst is not None and view is not None, f"Unexpected fallback for {kind} {shape}"
            if view.nbytes > 0:
                assert not view.flags.owndata
                assert view.base is not None
                # Explicitly prove why `view.base is dst` MUST NEVER be checked on MLX 0.32 + NumPy 2.x:
                assert isinstance(view.base, memoryview)
                assert view.base is not dst
            del view, dst

    # 2) Simulated NumPy 1.26 silent copy (`np.array(dst, copy=False)` returns an owning copy!):
    #    Without the guard, writes go to the discarded copy and `dst` stays 100% ALL ZEROS!
    rng = np.random.default_rng(121650)
    truth_u32 = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], dtype=np.dtype("<u4"))
    truth_bf16 = rng.integers(1, 1 << 16, size=(8, 16), dtype=np.uint16).astype(np.dtype("<u2"))
    st_path = tmp_path / "np126_guard.safetensors"
    _write_raw_safetensors(
        st_path,
        {
            "u32": ("U32", truth_u32.shape, truth_u32.tobytes(order="C")),
            "bf16": ("BF16", truth_bf16.shape, truth_bf16.tobytes(order="C")),
        },
    )

    # Also build a BitWoven head before monkeypatching np.array.
    bw_v, bw_d = 128, 128
    w_bw = mx.array((rng.standard_normal((bw_v, bw_d)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    qw8, qs8, qb8 = mx.quantize(w_bw, group_size=64, bits=8, mode="affine")
    mx.eval(qw8, qs8, qb8)  # guard: allow-eval
    hi_p = tmp_path / "np126_bw_hi4.safetensors"
    lo_p = tmp_path / "np126_bw_lo4.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, pack_q8_g64_to_hi4_lo4(qw8, qs8, qb8))
    x_bw = mx.array((rng.standard_normal((2, bw_d)) * 0.35).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    mx.eval(x_bw)  # guard: allow-eval
    ref_ids, ref_vals = _ref_q8_topk(x_bw, qw8, qs8, qb8, 5)

    orig_np_array = np.array

    def _np126_silent_copy_array(obj: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if kwargs.get("copy") is False and isinstance(obj, mx.array):
            kwargs = dict(kwargs)
            kwargs["copy"] = True
            return orig_np_array(obj, *args, **kwargs)
        return orig_np_array(obj, *args, **kwargs)

    monkeypatch.setattr(np, "array", _np126_silent_copy_array)

    # Direct check: `_try_alloc_zero_copy_mx_view` MUST reject the silent copy and return `(None, None)`.
    assert _try_alloc_zero_copy_mx_view((4, 4), "U32") == (None, None)
    assert _try_alloc_zero_copy_mx_view((8, 16), "BF16") == (None, None)
    assert _try_alloc_zero_copy_mx_view((), "U32") == (None, None)

    # Every caller falls back cleanly with 0.0 ULP (NEVER returns all zeros!).
    with SafeTensorMMap(st_path, use_mmap=False, nocache=True) as sf:
        got_u32 = sf.tensor("u32").read_all_to_mx()
        got_u32_sub = sf.tensor("u32").read_rows_to_mx(1, 2)
        got_bf16 = sf.tensor("bf16").read_all_to_mx()
        mx.eval(got_u32, got_u32_sub, got_bf16)  # guard: allow-eval
        np.testing.assert_array_equal(np.asarray(got_u32), truth_u32)
        np.testing.assert_array_equal(np.asarray(got_u32_sub), truth_u32[1:3])
        np.testing.assert_array_equal(np.asarray(got_bf16.view(mx.uint16)), truth_bf16)

    with ColdLMHead({"weight": (st_path, "bf16")}, 8, nocache=True) as ch:
        hr_c = ch.rows([0, 3, 7])
        mx.eval(hr_c.weight)  # guard: allow-eval
        np.testing.assert_array_equal(
            np.asarray(hr_c.weight.view(mx.uint16)), truth_bf16[[0, 3, 7]]
        )

    with BitWovenQ8ColdLMHead(
        hi_p,
        lo_p,
        bw_v,
        hi4_resident=False,
        lo4_resident=False,
        nocache=True,
        tile_rows=64,
        union_gate_max_frac=1.0,
        page_amp_max_frac=0.0,
    ) as bw_tf:
        got_ids_tf, got_vals_tf = bw_tf.topk_exact(x_bw, top_k=5, precision="fp32")
        mx.eval(got_ids_tf, got_vals_tf)  # guard: allow-eval
        np.testing.assert_array_equal(np.asarray(got_ids_tf), ref_ids)
        np.testing.assert_array_equal(np.asarray(got_vals_tf), ref_vals)

        # Also test `_read_spans_mx` and `_read_tile_filtered_mx` fallback directly!
        spans = [(0, 4, np.arange(4, dtype=np.int64)), (10, 14, np.arange(4, dtype=np.int64))]
        sp_got = bw_tf._read_spans_mx(bw_tf._t_biases, spans, 8)
        sp_ref = bw_tf._read_spans_np(bw_tf._t_biases, spans, 8)
        assert _mx_raw_bytes(sp_got, bw_tf._t_biases.kind) == sp_ref.tobytes(order="C")

        ids_tf = np.array([0, 2, 65, 66], dtype=np.int64)
        tf_got, _ = bw_tf._read_tile_filtered_mx(bw_tf._t_biases, ids_tf)
        tf_ref, _ = bw_tf._read_tile_filtered_np(bw_tf._t_biases, ids_tf)
        assert _mx_raw_bytes(tf_got, bw_tf._t_biases.kind) == tf_ref.tobytes(order="C")


def test_blind_review_hardening_preadv_negative_readinto_and_closed_alloc_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blind-review hardening: strided/readonly `read_into`, `EOPNOTSUPP` & overlong `dst_mv`, `-1` `readinto`, closed-FD zero-alloc."""
    payload = bytes(range(64))
    st_path = tmp_path / "hardening.safetensors"
    data_off = _write_raw_safetensors(st_path, {"b": ("U8", (len(payload),), payload)})

    # 1) Buffered `SafeTensorMMap.read_into`: strided `memoryview` falls back cleanly to chunked slice assignment.
    with SafeTensorMMap(st_path, use_mmap=False, nocache=False) as sf:
        raw_backing = bytearray([0xAA] * (2 * len(payload)))
        base_mv = memoryview(raw_backing)
        strided_mv = base_mv[::2]
        assert not strided_mv.c_contiguous and len(strided_mv) == len(payload)
        try:
            sf.read_into(data_off, len(payload), strided_mv)
            assert bytes(strided_mv) == payload
            assert bytes(base_mv[1::2]) == bytes([0xAA] * len(payload))
        finally:
            strided_mv.release()
            base_mv.release()

    # 2) Read-only `memoryview` consistently raises `TypeError` across buffered, mmap, and nocache modes.
    for use_mmap, nocache in ((False, False), (True, False), (False, True)):
        with SafeTensorMMap(st_path, use_mmap=use_mmap, nocache=nocache) as sf_mode:
            ro_mv = memoryview(bytes(16))
            try:
                with pytest.raises(TypeError):
                    sf_mode.read_into(data_off, 16, ro_mv)
            finally:
                ro_mv.release()

    # 3) `_pread_exact_into`: `EOPNOTSUPP` fallback, overlong `dst_mv` bound (+ partial preadv), undersized/negative `ValueError`.
    fd = os.open(st_path, os.O_RDONLY)
    try:
        # 3a. Negative size & undersized dst_mv rejected with ValueError.
        small_buf = bytearray(8)
        small_mv = memoryview(small_buf)
        try:
            with pytest.raises(ValueError, match="negative"):
                cold_head_mod._pread_exact_into(fd, -1, data_off, small_mv)
            with pytest.raises(ValueError, match="destination byte length"):
                cold_head_mod._pread_exact_into(fd, 16, data_off, small_mv)
        finally:
            small_mv.release()

        # 3b. Overlong `dst_mv` (len=32, size=16) writes strictly `[0:16]`, leaves `[16:32]` untouched,
        #     and releases child `memoryview` cleanly so `over_buf.clear()` succeeds with zero BufferError.
        over_buf = bytearray([0xEE] * 32)
        over_mv = memoryview(over_buf)
        try:
            cold_head_mod._pread_exact_into(fd, 16, data_off + 4, over_mv)
            assert bytes(over_buf[:16]) == payload[4:20]
            assert bytes(over_buf[16:]) == bytes([0xEE] * 16)
        finally:
            over_mv.release()
        over_buf.clear()

        # 3c. Partial `os.preadv` (<= 5 B/call) on an overlong `dst_mv` also stays strictly bounded to `size`.
        if hasattr(os, "preadv"):
            real_preadv = os.preadv
            seen_lens: list[int] = []

            def _partial_bounded_preadv(f: int, bufs: list[memoryview], off: int) -> int:
                mv0 = bufs[0]
                seen_lens.append(len(mv0))
                sub = mv0[: min(5, len(mv0))]
                try:
                    return int(real_preadv(f, [sub], off))
                finally:
                    sub.release()

            monkeypatch.setattr(os, "preadv", _partial_bounded_preadv)
            over_buf2 = bytearray([0xDD] * 32)
            over_mv2 = memoryview(over_buf2)
            try:
                cold_head_mod._pread_exact_into(fd, 16, data_off + 8, over_mv2)
                assert bytes(over_buf2[:16]) == payload[8:24]
                assert bytes(over_buf2[16:]) == bytes([0xDD] * 16)
                assert max(seen_lens) <= 16 and len(seen_lens) >= 4
            finally:
                over_mv2.release()
            over_buf2.clear()

            # 3d. `EOPNOTSUPP` (distinct from `ENOTSUP` on macOS: 102 vs 45) falls back cleanly to `_pread_exact`.
            eopnotsupp = getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)

            def _eopnotsupp_preadv(f: int, bufs: list[memoryview], off: int) -> int:
                raise OSError(eopnotsupp, "Operation not supported on socket")

            monkeypatch.setattr(os, "preadv", _eopnotsupp_preadv)
            fb_buf = bytearray(16)
            fb_mv = memoryview(fb_buf)
            try:
                cold_head_mod._pread_exact_into(fd, 16, data_off + 12, fb_mv)
                assert bytes(fb_buf) == payload[12:28]
            finally:
                fb_mv.release()
            monkeypatch.setattr(os, "preadv", real_preadv)
    finally:
        os.close(fd)

    # 4) Negative (`-1`) and `None` returns from `fp.readinto` raise `ValueError("Truncated ...")` (never loop forever).
    locs, _ = scan_safetensors_file(st_path)
    loc_b = locs["b"]

    class _BadReturnReadintoStream:
        def __init__(self, ret: Any) -> None:
            self._ret = ret
            self.calls = 0

        def seek(self, pos: int) -> int:
            return pos

        def readinto(self, buf: Any) -> Any:
            self.calls += 1
            return self._ret

    for bad_ret in (-1, None):
        s_mx = _BadReturnReadintoStream(bad_ret)
        with pytest.raises(ValueError, match="Truncated"):
            read_tensor_mx(loc_b, fp_cache={st_path: s_mx})
        assert s_mx.calls == 1

        s_np = _BadReturnReadintoStream(bad_ret)
        with pytest.raises(ValueError, match="Truncated"):
            read_tensor_np(loc_b, fp_cache={st_path: s_np})
        assert s_np.calls == 1

    # 5) Closed-FD `_read_tile_filtered_mx` fails closed BEFORE calling `_try_alloc_zero_copy_mx_view`.
    rng = np.random.default_rng(121701)
    w_bw = mx.array((rng.standard_normal((64, 128)) * 0.1).astype(np.float32), dtype=mx.bfloat16)
    qw8, qs8, qb8 = mx.quantize(w_bw, group_size=64, bits=8, mode="affine")
    mx.eval(qw8, qs8, qb8)  # guard: allow-eval
    hi_p = tmp_path / "closed_noalloc_hi4.safetensors"
    lo_p = tmp_path / "closed_noalloc_lo4.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, pack_q8_g64_to_hi4_lo4(qw8, qs8, qb8))
    bw = BitWovenQ8ColdLMHead(hi_p, lo_p, 64, hi4_resident=False, lo4_resident=False, nocache=True)
    tr_lo = bw._t_w_lo4
    bw.close()

    alloc_calls = 0
    orig_alloc = cold_head_mod._try_alloc_zero_copy_mx_view

    def _spy_alloc(shape: tuple[int, ...], kind: str) -> tuple[Any | None, np.ndarray | None]:
        nonlocal alloc_calls
        alloc_calls += 1
        return orig_alloc(shape, kind)

    monkeypatch.setattr(cold_head_mod, "_try_alloc_zero_copy_mx_view", _spy_alloc)
    with pytest.raises(RuntimeError, match="SafeTensorMMap is closed"):
        bw._read_tile_filtered_mx(tr_lo, np.array([0, 1, 2], dtype=np.int64))
    with pytest.raises(RuntimeError, match="SafeTensorMMap is closed"):
        bw._read_tile_filtered_mx(tr_lo, np.empty((0,), dtype=np.int64))
    assert alloc_calls == 0


def test_fs_w336_part_a_pread_aligned_eof_bounds_and_2d_memoryview_guards_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`fs-w336` Part A: past-EOF/negative guards in `_pread_aligned(_into)` & C-contiguous 2D/non-'B' `memoryview` handling."""
    file_size = 1024
    data = bytes(((i * 37 + 13) & 0xFF) for i in range(file_size))
    p = tmp_path / "aligned_1024.bin"
    p.write_bytes(data)

    # 1) Past-EOF & negative offset/size/file_size fail closed BEFORE clamping `aligned_end` (0 pread calls!)
    #    Verify BOTH default Darwin `libc.pread` path AND non-Darwin / fallback path (`_DARWIN_LIBC_PREAD=None`).
    fd = os.open(p, os.O_RDONLY)
    try:
        for use_fallback in (False, True):
            with monkeypatch.context() as mp:
                if use_fallback:
                    mp.setattr(cold_head_mod, "_DARWIN_LIBC_PREAD", None)
                io_calls = {"n": 0}
                if hasattr(os, "preadv"):
                    mp.setattr(
                        os,
                        "preadv",
                        lambda *a, **kw: (io_calls.__setitem__("n", io_calls["n"] + 1) or 0),
                    )
                mp.setattr(
                    cold_head_mod,
                    "_darwin_pread_into_addr",
                    lambda *a, **kw: io_calls.__setitem__("n", io_calls["n"] + 1),
                )
                mp.setattr(
                    cold_head_mod,
                    "_pread_exact",
                    lambda *a, **kw: (io_calls.__setitem__("n", io_calls["n"] + 1) or b""),
                )

                # (a) offset + size > file_size: must raise OSError("short safetensors read") & leave sentinel untouched.
                dst_tail = bytearray([0xAA] * 500)
                mv_tail = memoryview(dst_tail)
                try:
                    with pytest.raises(OSError, match="short safetensors read"):
                        cold_head_mod._pread_aligned_into(fd, 800, 500, file_size, mv_tail)
                    assert bytes(dst_tail) == bytes([0xAA] * 500)
                finally:
                    mv_tail.release()
                with pytest.raises(OSError, match="short safetensors read"):
                    cold_head_mod._pread_aligned(fd, 800, 500, file_size)

                # (b) offset >= file_size (20000 and exact boundary 1024 with size=1; plus offset=1025 with size=0).
                dst_far = bytearray([0xBB] * 64)
                mv_far = memoryview(dst_far)
                try:
                    with pytest.raises(OSError, match="short safetensors read"):
                        cold_head_mod._pread_aligned_into(fd, 20000, 64, file_size, mv_far)
                    assert bytes(dst_far) == bytes([0xBB] * 64)
                    with pytest.raises(OSError, match="short safetensors read"):
                        cold_head_mod._pread_aligned_into(fd, file_size, 1, file_size, mv_far)
                    with pytest.raises(OSError, match="short safetensors read"):
                        cold_head_mod._pread_aligned_into(fd, file_size + 1, 0, file_size, mv_far)
                    # Exact EOF with size == 0 is valid and issues 0 I/O calls.
                    cold_head_mod._pread_aligned_into(fd, file_size, 0, file_size, mv_far)
                finally:
                    mv_far.release()
                with pytest.raises(OSError, match="short safetensors read"):
                    cold_head_mod._pread_aligned(fd, 20000, 64, file_size)
                with pytest.raises(OSError, match="short safetensors read"):
                    cold_head_mod._pread_aligned(fd, file_size, 1, file_size)
                with pytest.raises(OSError, match="short safetensors read"):
                    cold_head_mod._pread_aligned(fd, file_size + 1, 0, file_size)
                assert cold_head_mod._pread_aligned(fd, file_size, 0, file_size) == b""

                # (c) Negative offset, negative size, negative file_size, invalid align/max_chunk -> ValueError.
                dst_ok = bytearray(64)
                mv_ok = memoryview(dst_ok)
                try:
                    for bad_off, bad_sz, bad_fs in (
                        (-1, 16, file_size),
                        (-1, 0, file_size),
                        (0, -1, file_size),
                        (0, 16, -1),
                    ):
                        with pytest.raises(ValueError):
                            cold_head_mod._pread_aligned_into(fd, bad_off, bad_sz, bad_fs, mv_ok)
                        with pytest.raises(ValueError):
                            cold_head_mod._pread_aligned(fd, bad_off, bad_sz, bad_fs)
                    with pytest.raises(ValueError, match="power of two"):
                        cold_head_mod._pread_aligned_into(fd, 0, 16, file_size, mv_ok, align=3)
                    with pytest.raises(ValueError, match="max_chunk"):
                        cold_head_mod._pread_aligned(fd, 0, 16, file_size, max_chunk=0)
                    with pytest.raises(ValueError, match="negative read offset"):
                        cold_head_mod._pread_exact_into(fd, 16, -1, mv_ok)
                    with pytest.raises(ValueError, match="negative read offset"):
                        cold_head_mod._pread_exact_into(fd, 0, -1, mv_ok)
                finally:
                    mv_ok.release()

                # (d) Read-only & non-C-contiguous multi-D/non-'B' views rejected with 0 pread calls!
                ro_2d = np.zeros((4, 8), dtype=np.uint16)
                ro_2d.setflags(write=False)
                ro_2d_mv = memoryview(ro_2d)
                noncontig_2d_u16 = np.empty((4, 16), dtype=np.uint16)[:, ::2]
                noncontig_2d_u16_mv = memoryview(noncontig_2d_u16)
                noncontig_f_u8 = np.asfortranarray(np.empty((4, 8), dtype=np.uint8))
                noncontig_f_u8_mv = memoryview(noncontig_f_u8)
                noncontig_1d_u16 = np.empty(32, dtype=np.uint16)[::2]
                noncontig_1d_u16_mv = memoryview(noncontig_1d_u16)
                undersized_2d = np.empty((4, 4), dtype=np.uint16)  # 32 B < 64 B
                undersized_2d_mv = memoryview(undersized_2d)
                try:
                    for ro_sz in (64, 0):
                        with pytest.raises(TypeError):
                            cold_head_mod._pread_exact_into(fd, ro_sz, 0, ro_2d_mv)
                        with pytest.raises(TypeError):
                            cold_head_mod._pread_aligned_into(fd, 0, ro_sz, file_size, ro_2d_mv)
                    for bad_mv in (noncontig_2d_u16_mv, noncontig_f_u8_mv, noncontig_1d_u16_mv):
                        assert not bad_mv.c_contiguous
                        for sz in (32, 0):
                            with pytest.raises(ValueError, match="C-contiguous"):
                                cold_head_mod._pread_exact_into(fd, sz, 0, bad_mv)
                            with pytest.raises(ValueError, match="C-contiguous"):
                                cold_head_mod._pread_aligned_into(fd, 0, sz, file_size, bad_mv)
                    with pytest.raises(ValueError, match="destination byte length 32 < 64"):
                        cold_head_mod._pread_exact_into(fd, 64, 0, undersized_2d_mv)
                    with pytest.raises(ValueError, match="destination byte length 32 < 64"):
                        cold_head_mod._pread_aligned_into(fd, 0, 64, file_size, undersized_2d_mv)
                finally:
                    ro_2d_mv.release()
                    noncontig_2d_u16_mv.release()
                    noncontig_f_u8_mv.release()
                    noncontig_1d_u16_mv.release()
                    undersized_2d_mv.release()

                assert io_calls["n"] == 0, f"use_fallback={use_fallback}: expected 0 pread calls, got {io_calls['n']}"

        # 2) Valid C-contiguous 2D uint16 (64 B), overlong 2D uint16 (128 B -> 64 B), and 0-D uint32 (4 B)
        #    work identically in `_pread_exact_into` (preadv + fallback) & `_pread_aligned_into` (Darwin + fallback),
        #    and release internal cast views cleanly (`arr.resize(..., refcheck=True)` succeeds).
        for mode in ("default", "fallback"):
            with monkeypatch.context() as mp:
                if mode == "fallback":
                    mp.setattr(cold_head_mod, "_DARWIN_LIBC_PREAD", None)
                    orig_pread = os.pread
                    mp.setattr(os, "pread", lambda f, n, off: orig_pread(f, n, off))

                # 2a. Exact 2D (4, 8) uint16 = 64 B at non-zero offset 137
                for fn_name in ("exact", "aligned"):
                    arr2d = np.empty((4, 8), dtype=np.uint16)
                    mv2d = memoryview(arr2d)
                    try:
                        if fn_name == "exact":
                            cold_head_mod._pread_exact_into(fd, 64, 137, mv2d)
                        else:
                            cold_head_mod._pread_aligned_into(fd, 137, 64, file_size, mv2d)
                    finally:
                        mv2d.release()
                    assert arr2d.tobytes() == data[137 : 137 + 64]
                    arr2d.resize((4, 8), refcheck=True)

                # 2b. Overlong 2D (8, 8) uint16 = 128 B reading 64 B preserves trailing 64 B sentinel
                for fn_name in ("exact", "aligned"):
                    over2d = np.full((8, 8), 0xBEEF, dtype=np.uint16)
                    mv_over = memoryview(over2d)
                    try:
                        if fn_name == "exact":
                            cold_head_mod._pread_exact_into(fd, 64, 211, mv_over)
                        else:
                            cold_head_mod._pread_aligned_into(fd, 211, 64, file_size, mv_over)
                    finally:
                        mv_over.release()
                    assert over2d[:4].tobytes() == data[211 : 211 + 64]
                    assert np.all(over2d[4:] == 0xBEEF)
                    over2d.resize((8, 8), refcheck=True)

                # 2c. 0-D scalar uint32 = 4 B
                for fn_name in ("exact", "aligned"):
                    sc0d = np.empty((), dtype=np.uint32)
                    mv0d = memoryview(sc0d)
                    try:
                        if fn_name == "exact":
                            cold_head_mod._pread_exact_into(fd, 4, 512, mv0d)
                        else:
                            cold_head_mod._pread_aligned_into(fd, 512, 4, file_size, mv0d)
                    finally:
                        mv0d.release()
                    assert sc0d.tobytes() == data[512:516]

                # 2d. Valid `_pread_aligned` slice near EOF returns exact bytes
                assert cold_head_mod._pread_aligned(fd, 800, 224, file_size) == data[800:1024]

        # 3) Live on-disk truncation (actual file 900 B < stale file_size=1024) still raises OSError.
        p_trunc = tmp_path / "trunc_900.bin"
        p_trunc.write_bytes(data[:900])
        fd_t = os.open(p_trunc, os.O_RDONLY)
        try:
            for use_fallback in (False, True):
                with monkeypatch.context() as mp:
                    if use_fallback:
                        mp.setattr(cold_head_mod, "_DARWIN_LIBC_PREAD", None)
                    buf_t = bytearray(200)
                    mv_t = memoryview(buf_t)
                    try:
                        with pytest.raises(OSError, match="short safetensors read"):
                            cold_head_mod._pread_aligned_into(fd_t, 800, 200, 1024, mv_t)
                    finally:
                        mv_t.release()
                    with pytest.raises(OSError, match="short safetensors read"):
                        cold_head_mod._pread_aligned(fd_t, 800, 200, 1024)
        finally:
            os.close(fd_t)
    finally:
        os.close(fd)

