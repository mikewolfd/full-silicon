"""Pure-CPU regression tests for `fs-unjm` Part A (`BitWovenQ8ColdLMHead` chunked direct MLX load
and bounded `_sequential_lo4_delta_exact` survivor cache).
"""

from __future__ import annotations

import builtins
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4.model import ColdLMHeadWrapper
from fast_shared import cold_head as _cold_head_mod
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    SafeTensorMMap,
    SafeTensorRange,
    _DARWIN_NOCACHE_ALIGNED_BUF_CHUNK,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
)


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(2026)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _mx_raw_bytes(arr: mx.array, kind: str) -> bytes:
    raw = arr.view(mx.uint16) if kind == "BF16" else arr
    mx.eval(raw)
    mv = memoryview(raw)
    try:
        return mv.tobytes()
    finally:
        mv.release()


def _make_bitwoven_fixture(
    tmp_path: Path,
    *,
    vocab: int = 384,
    dim: int = 128,
    scale_dtype: mx.Dtype = mx.bfloat16,
    seed: int = 17,
    perm_surv: np.ndarray | None = None,
    skew_rows: list[int] | None = None,
) -> tuple[Path, Path, dict[str, Any], mx.array, mx.array, mx.array, np.ndarray]:
    rng = np.random.default_rng(seed)
    w_np = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.08
    anchor = rng.standard_normal(dim).astype(np.float32)
    anchor /= np.linalg.norm(anchor)
    for r in skew_rows or [vocab - 17, vocab - 3]:
        w_np[r] = anchor * 1.1 + rng.standard_normal(dim).astype(np.float32) * 0.02
    qw, qs, qb = mx.quantize(
        mx.array(w_np, dtype=scale_dtype), group_size=64, bits=8, mode="affine"
    )
    mx.eval(qw, qs, qb)
    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb, perm_surv=perm_surv)
    hi_p = tmp_path / f"hi4_{seed}_{vocab}_{scale_dtype}.safetensors"
    lo_p = tmp_path / f"lo4_{seed}_{vocab}_{scale_dtype}.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)
    return hi_p, lo_p, packed, qw, qs, qb, anchor


@pytest.mark.parametrize(
    ("scale_dtype", "use_mmap", "nocache", "lo4_resident"),
    [
        (mx.bfloat16, False, True, False),
        (mx.bfloat16, False, True, True),
        (mx.bfloat16, True, False, False),
        (mx.bfloat16, False, False, False),
        (mx.float16, False, True, True),
        (mx.float32, False, True, False),
    ],
)
def test_bitwoven_chunked_direct_load_bit_exact_and_no_full_np_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scale_dtype: mx.Dtype,
    use_mmap: bool,
    nocache: bool,
    lo4_resident: bool,
) -> None:
    vocab, dim = 317, 128  # non-multiple of chunk_rows to exercise tail chunk
    active_vocab = 301
    hi_p, lo_p, packed, qw, qs, qb, anchor = _make_bitwoven_fixture(
        tmp_path, vocab=vocab, dim=dim, scale_dtype=scale_dtype, seed=101, skew_rows=[12, 295]
    )
    s_kind = str(packed["scale_kind"])
    chunk_rows = 64
    monkeypatch.setattr(_cold_head_mod, "_BITWOVEN_DIRECT_LOAD_CHUNK_ROWS", chunk_rows)
    monkeypatch.setattr(_cold_head_mod, "_BITWOVEN_DIRECT_LOAD_CHUNK_BYTES", 16 << 20)

    # Spy on np.empty and SafeTensorMMap.read_into during __init__.
    np_empty_allocs: list[tuple[tuple[int, ...], int]] = []
    real_np_empty = np.empty

    def _spy_empty(shape: Any, dtype: Any = float, *args: Any, **kwargs: Any) -> np.ndarray:
        arr = real_np_empty(shape, dtype=dtype, *args, **kwargs)
        np_empty_allocs.append((tuple(int(d) for d in arr.shape), int(arr.nbytes)))
        return arr

    read_into_calls: list[tuple[int, bool]] = []
    real_read_into = SafeTensorMMap.read_into

    def _spy_read_into(self: SafeTensorMMap, offset: int, size: int, dst_mv: memoryview) -> None:
        read_into_calls.append((int(size), bool(dst_mv.readonly)))
        real_read_into(self, offset, size, dst_mv)

    w_hi4_full_shape = (active_vocab, dim // 8)
    w_hi4_full_bytes = math.prod(w_hi4_full_shape) * 4
    w_hi4_chunk_bytes = chunk_rows * (dim // 8) * 4

    monkeypatch.setattr(np, "empty", _spy_empty)
    monkeypatch.setattr(SafeTensorMMap, "read_into", _spy_read_into)

    with BitWovenQ8ColdLMHead(
        hi_p,
        lo_p,
        active_vocab,
        hi4_resident=True,
        lo4_resident=lo4_resident,
        nocache=nocache,
        use_mmap=use_mmap,
        tile_rows=128,
    ) as bw:
        monkeypatch.setattr(np, "empty", real_np_empty)
        monkeypatch.setattr(SafeTensorMMap, "read_into", real_read_into)

        # Zero full-tensor NumPy allocations during direct load into mx.array memoryview.
        assert all(nbytes < w_hi4_full_bytes for _, nbytes in np_empty_allocs), np_empty_allocs
        assert all(sh != w_hi4_full_shape for sh, _ in np_empty_allocs), np_empty_allocs
        assert all(nbytes == 0 for _, nbytes in np_empty_allocs), np_empty_allocs

        # Every read_into call used a writable byte memoryview bounded to chunk_rows.
        n_tensors = 6 if lo4_resident else 3
        expected_chunks_per_tensor = math.ceil(active_vocab / chunk_rows)
        assert len(read_into_calls) == n_tensors * expected_chunks_per_tensor
        assert all(not ro for _, ro in read_into_calls)
        assert max(sz for sz, _ in read_into_calls) == w_hi4_chunk_bytes
        # Verify tail chunk (301 % 64 == 45 rows) was issued.
        assert any(sz == (active_vocab % chunk_rows) * (dim // 8) * 4 for sz, _ in read_into_calls)

        # 0.0 ULP bit-identical resident tensors vs packed safetensors reference.
        assert bw._w_hi4_mx is not None
        assert bw._s_hi4_mx is not None
        assert bw._b_hi4_mx is not None
        assert _mx_raw_bytes(bw._w_hi4_mx, "U32") == np.ascontiguousarray(packed["w_hi4"][:active_vocab]).tobytes()
        assert _mx_raw_bytes(bw._s_hi4_mx, s_kind) == np.ascontiguousarray(packed["s_hi4"][:active_vocab]).tobytes()
        assert _mx_raw_bytes(bw._b_hi4_mx, s_kind) == np.ascontiguousarray(packed["b_hi4"][:active_vocab]).tobytes()
        if lo4_resident:
            assert bw._w_lo4_mx is not None
            assert bw._scales_mx is not None
            assert bw._biases_mx is not None
            assert _mx_raw_bytes(bw._w_lo4_mx, "U32") == np.ascontiguousarray(packed["w_lo4"][:active_vocab]).tobytes()
            assert _mx_raw_bytes(bw._scales_mx, s_kind) == np.ascontiguousarray(packed["scales"][:active_vocab]).tobytes()
            assert _mx_raw_bytes(bw._biases_mx, s_kind) == np.ascontiguousarray(packed["biases"][:active_vocab]).tobytes()

        # Verify topk_exact and ColdLMHeadWrapper.argmax_batch exact parity against full Q8_g64.
        rng = np.random.default_rng(77)
        x_np = np.stack(
            [anchor * 2.5, rng.standard_normal(dim).astype(np.float32) * 0.3], axis=0
        )
        x_mx = mx.array(x_np, dtype=mx.float32)
        y_ref = mx.quantized_matmul(
            x_mx,
            qw[:active_vocab],
            qs[:active_vocab].astype(mx.float32),
            qb[:active_vocab].astype(mx.float32),
            transpose=True,
            group_size=64,
            bits=8,
            mode="affine",
        )
        mx.eval(y_ref)
        ref_ids, ref_vals = BitWovenQ8ColdLMHead._select_topk_from_scores(
            np.asarray(y_ref, dtype=np.float32), None, 4
        )
        got_ids, got_vals = bw.topk_exact(x_mx, top_k=4, precision="fp32")
        mx.eval(got_ids, got_vals)
        np.testing.assert_array_equal(np.asarray(got_ids), ref_ids)
        np.testing.assert_array_equal(np.asarray(got_vals), ref_vals)

        wrap = ColdLMHeadWrapper(bw)
        got_am = wrap.argmax_batch(x_mx)
        mx.eval(got_am)
        np.testing.assert_array_equal(np.asarray(got_am), ref_ids[:, 0])


def test_bitwoven_chunked_load_byte_cap_and_readonly_memoryview_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab, dim = 192, 128  # w_hi4 row_bytes = 64 B -> 192 * 64 = 12,288 B
    hi_p, lo_p, packed, _, _, _, _ = _make_bitwoven_fixture(
        tmp_path, vocab=vocab, dim=dim, scale_dtype=mx.bfloat16, seed=202
    )
    row_bytes = (dim // 8) * 4
    # Cap by bytes (2048 B = 32 rows) even when row cap is large.
    byte_cap = 32 * row_bytes
    monkeypatch.setattr(_cold_head_mod, "_BITWOVEN_DIRECT_LOAD_CHUNK_ROWS", 16384)
    monkeypatch.setattr(_cold_head_mod, "_BITWOVEN_DIRECT_LOAD_CHUNK_BYTES", byte_cap)

    sizes: list[int] = []
    real_read_into = SafeTensorMMap.read_into

    def _spy_read_into(self: SafeTensorMMap, offset: int, size: int, dst_mv: memoryview) -> None:
        sizes.append(int(size))
        real_read_into(self, offset, size, dst_mv)

    monkeypatch.setattr(SafeTensorMMap, "read_into", _spy_read_into)
    with BitWovenQ8ColdLMHead(hi_p, lo_p, vocab, hi4_resident=True) as bw:
        assert sizes and max(sizes) <= byte_cap
        assert bw._w_hi4_mx is not None
        assert _mx_raw_bytes(bw._w_hi4_mx, "U32") == np.ascontiguousarray(packed["w_hi4"]).tobytes()

    # Read-only memoryview fallback must still load bit-identically with bounded <= byte_cap np.empty!
    monkeypatch.setattr(SafeTensorMMap, "read_into", real_read_into)
    real_mv = builtins.memoryview

    class _ReadOnlyView:
        def __init__(self, inner: memoryview) -> None:
            self._inner = inner
            self.readonly = True
            self.c_contiguous = inner.c_contiguous

        def release(self) -> None:
            self._inner.release()

    def _ro_mv(obj: Any) -> Any:
        if isinstance(obj, mx.array):
            return _ReadOnlyView(real_mv(obj))
        return real_mv(obj)

    alloc_bytes: list[int] = []
    real_empty = np.empty

    def _spy_empty(shape: Any, dtype: Any = float, *args: Any, **kwargs: Any) -> np.ndarray:
        arr = real_empty(shape, dtype=dtype, *args, **kwargs)
        alloc_bytes.append(int(arr.nbytes))
        return arr

    with SafeTensorMMap(hi_p, nocache=True) as sf:
        t_w = sf.tensor("lm_head.w_hi4")
        t_s = sf.tensor("lm_head.s_hi4")
        monkeypatch.setattr(_cold_head_mod, "memoryview", _ro_mv, raising=False)
        monkeypatch.setattr(np, "empty", _spy_empty)
        w_mx = BitWovenQ8ColdLMHead._read_range_mx(t_w, 0, vocab)
        s_mx = BitWovenQ8ColdLMHead._read_range_mx(t_s, 0, vocab)
        monkeypatch.setattr(np, "empty", real_empty)
        monkeypatch.setattr(_cold_head_mod, "memoryview", real_mv, raising=False)
        assert alloc_bytes and max(alloc_bytes) <= byte_cap
        assert _mx_raw_bytes(w_mx, "U32") == np.ascontiguousarray(packed["w_hi4"]).tobytes()
        assert _mx_raw_bytes(s_mx, "BF16") == np.ascontiguousarray(packed["s_hi4"]).tobytes()

        # Empty count=0 and out-of-range bounds validation before mx.zeros allocation.
        empty_bf = BitWovenQ8ColdLMHead._read_range_mx(t_s, 0, 0)
        assert empty_bf.shape == (0, t_s.shape[1]) and empty_bf.dtype == mx.bfloat16
        with pytest.raises(ValueError, match="outside safetensors"):
            BitWovenQ8ColdLMHead._read_range_mx(t_w, -1, 4)
        with pytest.raises(ValueError, match="outside safetensors"):
            BitWovenQ8ColdLMHead._read_range_mx(t_w, vocab - 2, 4)
        with pytest.raises(ValueError, match="outside safetensors"):
            BitWovenQ8ColdLMHead._read_range_mx(t_w, 0, -1)


@pytest.mark.parametrize("hi4_resident", [True, False])
@pytest.mark.parametrize("use_perm", [False, True])
def test_bitwoven_sequential_lo4_bounded_cache_prune_and_overflow_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hi4_resident: bool,
    use_perm: bool,
) -> None:
    vocab, dim = 512, 128
    active_vocab = 491 if use_perm else vocab
    rng = np.random.default_rng(303)
    perm_surv = rng.permutation(vocab).astype(np.int32) if use_perm else None
    hi_p, lo_p, _, qw, qs, qb, anchor = _make_bitwoven_fixture(
        tmp_path,
        vocab=vocab,
        dim=dim,
        scale_dtype=mx.bfloat16,
        seed=303,
        perm_surv=perm_surv,
        skew_rows=[470, 480],  # placed late so rising tau_running triggers mid-scan pruning
    )

    x_mix = mx.array(
        np.stack(
            [
                anchor * 3.0,
                rng.standard_normal(dim).astype(np.float32) * 0.25,
                np.zeros(dim, dtype=np.float32),  # exact tie across all rows!
            ],
            axis=0,
        ),
        dtype=mx.float32,
    )
    y_ref = mx.quantized_matmul(
        x_mix,
        qw[:active_vocab],
        qs[:active_vocab].astype(mx.float32),
        qb[:active_vocab].astype(mx.float32),
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(y_ref)

    # First run with normal cap (exercises mid-scan prune & filter-before-concat),
    # then tiny cap (512 B) to force the overflow (`dropped_cached_weights`) chunked polish!
    for cap_bytes, x_batch, k_req in (
        (16 * 1024, x_mix[:2], 1),
        (16 * 1024, x_mix[:2], 5),
        (256, x_mix, 1),
        (256, x_mix, 5),
    ):
        monkeypatch.setattr(_cold_head_mod, "_BITWOVEN_SEQ_KEPT_MAX_BYTES", cap_bytes)
        b_cnt = int(x_batch.shape[0])
        ref_i, ref_v = BitWovenQ8ColdLMHead._select_topk_from_scores(
            np.asarray(y_ref[:b_cnt], dtype=np.float32), None, k_req
        )
        with BitWovenQ8ColdLMHead(
            hi_p,
            lo_p,
            active_vocab,
            hi4_resident=hi4_resident,
            lo4_resident=False,
            tile_rows=64,
            union_gate_max_frac=0.0,  # force _sequential_lo4_delta_exact
        ) as bw:
            stored_reads = {"n": 0}
            real_rsr = bw._read_stored_rows

            def _spy_rsr(ordered: np.ndarray):
                stored_reads["n"] += 1
                return real_rsr(ordered)

            monkeypatch.setattr(bw, "_read_stored_rows", _spy_rsr)
            got_i, got_v = bw.topk_exact(x_batch, top_k=k_req, precision="fp32")
            mx.eval(got_i, got_v)
            assert bw.last_stats["used_sparse_lo4"] is False
            if cap_bytes == 256:
                assert stored_reads["n"] >= 2
            else:
                assert stored_reads["n"] == 0
            np.testing.assert_array_equal(np.asarray(got_i), ref_i)
            np.testing.assert_array_equal(np.asarray(got_v), ref_v)


def test_bitwoven_chunk_bytes_aligned_stride0_fallback_and_scalar_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _cold_head_mod._BITWOVEN_DIRECT_LOAD_CHUNK_BYTES == _DARWIN_NOCACHE_ALIGNED_BUF_CHUNK == (12 << 20)

    vocab, dim = 64, 128
    hi_p, lo_p, packed, _, _, _, _ = _make_bitwoven_fixture(
        tmp_path, vocab=vocab, dim=dim, scale_dtype=mx.bfloat16, seed=404
    )
    del lo_p
    row_bytes = (dim // 8) * 4
    monkeypatch.setattr(_cold_head_mod, "_BITWOVEN_DIRECT_LOAD_CHUNK_ROWS", 16)
    monkeypatch.setattr(_cold_head_mod, "_BITWOVEN_DIRECT_LOAD_CHUNK_BYTES", 12 << 20)

    real_mv = builtins.memoryview

    class _StrideZeroView:
        def __init__(self, inner: memoryview) -> None:
            self._inner = inner
            self.readonly = False
            self.c_contiguous = True
            self.nbytes = inner.nbytes
            self.strides = (0,) * max(1, inner.ndim)

        def release(self) -> None:
            self._inner.release()

    def _s0_mv(obj: Any) -> Any:
        if isinstance(obj, mx.array):
            return _StrideZeroView(real_mv(obj))
        return real_mv(obj)

    alloc_bytes: list[int] = []
    real_empty = np.empty

    def _spy_empty(shape: Any, dtype: Any = float, *args: Any, **kwargs: Any) -> np.ndarray:
        arr = real_empty(shape, dtype=dtype, *args, **kwargs)
        alloc_bytes.append(int(arr.nbytes))
        return arr

    with SafeTensorMMap(hi_p, nocache=True) as sf:
        t_w = sf.tensor("lm_head.w_hi4")
        monkeypatch.setattr(_cold_head_mod, "memoryview", _s0_mv, raising=False)
        monkeypatch.setattr(np, "empty", _spy_empty)
        w_mx = BitWovenQ8ColdLMHead._read_range_mx(t_w, 0, vocab)
        monkeypatch.setattr(np, "empty", real_empty)
        monkeypatch.setattr(_cold_head_mod, "memoryview", real_mv, raising=False)
        assert alloc_bytes and max(alloc_bytes) <= 16 * row_bytes
        assert _mx_raw_bytes(w_mx, "U32") == np.ascontiguousarray(packed["w_hi4"]).tobytes()

        # 0-D scalar tensor range rejects start + count > 1 cleanly.
        t_scalar = SafeTensorRange(sf, t_w.offset, (), "U32")
        with pytest.raises(ValueError, match="outside safetensors"):
            BitWovenQ8ColdLMHead._read_range_mx(t_scalar, 0, 2)
        with pytest.raises(ValueError, match="outside safetensors"):
            BitWovenQ8ColdLMHead._read_range_mx(t_scalar, 1, 1)


@pytest.mark.parametrize("hi4_resident", [True, False])
@pytest.mark.parametrize("union_gate", [0.35, 0.0])
def test_bitwoven_unpermuted_adversarial_padding_and_k_gt_tile_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hi4_resident: bool,
    union_gate: float,
) -> None:
    vocab_full, vocab_act, dim = 256, 200, 128
    rng = np.random.default_rng(505)
    w_np = rng.standard_normal((vocab_full, dim)).astype(np.float32) * 0.08
    qw, qs, qb = mx.quantize(
        mx.array(w_np, dtype=mx.bfloat16), group_size=64, bits=8, mode="affine"
    )
    mx.eval(qw, qs, qb)
    packed = pack_q8_g64_to_hi4_lo4(qw, qs, qb)
    # Poison inactive padding rows [vocab_act:vocab_full] with NaN (BF16 0x7FC0) and huge +1e4 (0x461C).
    mid = (vocab_act + vocab_full) // 2
    for key in ("s_hi4", "b_hi4", "scales", "biases"):
        arr = np.array(packed[key], copy=True)
        arr[vocab_act:mid] = np.uint16(0x7FC0)
        arr[mid:vocab_full] = np.uint16(0x461C)
        packed[key] = arr
    rn = np.array(packed["r_norm_ceil_f16"], copy=True)
    rn[vocab_act:mid] = np.float16("nan")
    rn[mid:vocab_full] = np.float16(65504.0)
    packed["r_norm_ceil_f16"] = rn

    hi_p = tmp_path / "hi4_pad_poison.safetensors"
    lo_p = tmp_path / "lo4_pad_poison.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, packed)

    x_mx = mx.array(rng.standard_normal((2, dim)).astype(np.float32) * 0.3, dtype=mx.float32)
    y_ref = mx.quantized_matmul(
        x_mx,
        qw[:vocab_act],
        qs[:vocab_act].astype(mx.float32),
        qb[:vocab_act].astype(mx.float32),
        transpose=True,
        group_size=64,
        bits=8,
        mode="affine",
    )
    mx.eval(y_ref)
    # k_req=40 > tile_rows=32 exercises multi-tile tau_running=None warmup + mid-scan pruning.
    k_req = 40
    ref_i, ref_v = BitWovenQ8ColdLMHead._select_topk_from_scores(
        np.asarray(y_ref, dtype=np.float32), None, k_req
    )

    for cap_bytes in (16 * 1024, 512):
        monkeypatch.setattr(_cold_head_mod, "_BITWOVEN_SEQ_KEPT_MAX_BYTES", cap_bytes)
        with BitWovenQ8ColdLMHead(
            hi_p,
            lo_p,
            vocab_act,
            hi4_resident=hi4_resident,
            lo4_resident=False,
            tile_rows=32,
            union_gate_max_frac=union_gate,
        ) as bw:
            assert bw.permuted is False
            if hi4_resident:
                assert bw._s_hi4_all_finite is True
            got_i, got_v = bw.topk_exact(x_mx, top_k=k_req, precision="fp32")
            mx.eval(got_i, got_v)
            assert int(np.max(np.asarray(got_i))) < vocab_act
            np.testing.assert_array_equal(np.asarray(got_i), ref_i)
            np.testing.assert_array_equal(np.asarray(got_v), ref_v)
