"""Bitwise checks for the placement-sparse KV formats and layouts (fs-9ugg)."""

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.sparse_kv import (
    SPARSE_KV_DTYPE_BYTES,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    _load_or_build_native_ext,
    probe_sparse_kv_capabilities,
)

pytestmark = pytest.mark.gpu_ane


@pytest.fixture(scope="module")
def native():
    caps = probe_sparse_kv_capabilities()
    if not caps.available:
        pytest.skip(caps.reason)
    ext, err = _load_or_build_native_ext()
    assert ext is not None, err
    return ext


@pytest.mark.parametrize("op", ["prefill", "decode"])
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("bad", ["single", "key", "value"])
def test_noncontiguous_destination_rejected_before_either_write(native, op, eager, bad):
    base = mx.arange(24, dtype=mx.uint8).reshape(1, 2, 3, 4)
    view = base.transpose(0, 2, 1, 3)
    other = mx.zeros(view.shape, dtype=mx.uint8)
    src = mx.arange(48, 56, dtype=mx.uint8).reshape(1, 2, 1, 4)
    single = bad == "single"
    k, v = (other, view) if bad == "value" else (view, None if single else other)
    mx.eval(other, base)  # guard: allow-eval
    if eager:
        mx.eval(view)  # guard: allow-eval
    fn = native.scatter_decode if op == "decode" else native.scatter_prefill
    pos = mx.array([0]) if op == "decode" else 0
    with pytest.raises((ValueError, RuntimeError), match="contiguous"):
        out, val = fn(k, v, src, None if single else src, mx.array([0]), pos, single_buffer=single)
        mx.eval(out)  # guard: allow-eval
    np.testing.assert_array_equal(np.array(base).reshape(-1), np.arange(24))
    assert not np.array(other).any()


@pytest.mark.parametrize("op", ["prefill", "decode"])
@pytest.mark.parametrize("offset", [1, 2, 4, 8, 16])
def test_contiguous_offset_views_keep_guard_bytes(native, op, offset):
    # A row-contiguous view can start at a byte offset smaller than a vector.
    base = mx.full((128 + 2 * offset,), 70, dtype=mx.uint8)
    dst = base[offset:-offset].reshape(2, 2, 2, 16)
    src = mx.arange(offset + 32, dtype=mx.uint8)[offset:].reshape(1, 2, 1, 16)
    fn = native.scatter_decode if op == "decode" else native.scatter_prefill
    pos = mx.array([1]) if op == "decode" else 1
    out, _ = fn(dst, None, src, None, mx.array([1]), pos, single_buffer=True)
    mx.eval(out)  # guard: allow-eval
    expected = np.full(128 + 2 * offset, 70, dtype=np.uint8)
    expected[offset + 96:offset + 128] = np.arange(offset, offset + 32)
    np.testing.assert_array_equal(np.array(base), expected)
    np.testing.assert_array_equal(np.array(out).reshape(-1), expected[offset:-offset])


@pytest.mark.parametrize("b", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("name", sorted(SPARSE_KV_DTYPE_BYTES))
@pytest.mark.parametrize("src_time_first", [True, False])
@pytest.mark.parametrize("dst_heads_first", [True, False])
@pytest.mark.parametrize("single", [True, False])
def test_sparse_formats(native, b, name, src_time_first, dst_heads_first, single):
    dtype = getattr(mx, name)
    h, d = 2, 128
    layout = "b_h_t_d" if dst_heads_first else "b_t_h_d"
    slots = list(reversed(range(b)))
    ids = mx.array(slots, dtype=mx.int32)
    rows = np.arange(b * 4 * h * d).reshape(b, 4, h, d) % 59
    lens = [1 + i % 3 for i in range(b)]
    starts = [n + 1 for n in lens]

    def source(x):
        return mx.array(x if src_time_first else x.swapaxes(1, 2), dtype=dtype)

    with SparseKvPagePool(max_phys_pages=b * 16, slab_pages=16) as pool:
        buf = SparseKvSlotBuffer(
            pool, b_slots=b, n_kv=h, cap=512, head_dim=d, dtype_name=name,
            layout=layout, single_buffer=single,
        )
        try:
            # Initialize the small readback region, then write a masked prefix and per-row decode.
            init = mx.zeros((b, h, 7, d), dtype=dtype)
            buf.scatter_prefill(slots, init, None if single else init, start_pos=0, slot_ids_arr=ids)
            buf.scatter_prefill(
                slots, source(rows), None if single else source(rows + 60), start_pos=1,
                slot_ids_arr=ids, valid_lens_host=lens, valid_lens_arr=None if single else mx.array(lens),
                src_is_bthd=src_time_first,
            )
            buf.scatter_decode(
                slots, starts, source(rows[:, 3:]), None if single else source(rows[:, 3:] + 60),
                slot_ids_arr=ids, pos_ids_arr=mx.array(starts), src_is_bthd=src_time_first,
            )
            assert (buf.v_buf is None) == single
            for dst, delta in [(buf.k_buf, 0)] + ([] if single else [(buf.v_buf, 60)]):
                expected = np.zeros((b, 7, h, d), dtype=np.int32)
                for i, slot in enumerate(slots):
                    expected[slot, 1:starts[i]] = rows[i, :lens[i]] + delta
                    expected[slot, starts[i]] = rows[i, 3] + delta
                actual = dst[:, :, :7].transpose(0, 2, 1, 3) if dst_heads_first else dst[:, :7]
                assert mx.array_equal(actual, mx.array(expected, dtype=dtype)).item()
        finally:
            buf.close()
        assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("layout", ["b_t_h_d", "b_h_t_d"])
def test_sparse_packed_alias_writes_only_the_target_slot(native, single, layout):
    with SparseKvPagePool(max_phys_pages=32, slab_pages=8) as pool:
        buf = SparseKvSlotBuffer(
            pool, b_slots=2, n_kv=2, cap=128, head_dim=128, dtype_name="uint32",
            layout=layout, single_buffer=single,
        )
        try:
            length = buf.toks_per_page
            k = mx.arange(2 * length * 128, dtype=mx.uint32).reshape(1, 2, length, 128)
            buf.scatter_prefill([0], k, None if single else k + 1, start_pos=0, slot_ids_arr=mx.array([0]))
            mx.eval(buf.k_buf)  # guard: allow-eval
            pages = pool.allocated_phys_pages
            assert buf.alias_prefix_from_slot(0, 1, length) == length
            assert pool.allocated_phys_pages == pages
            tail = k[:, :, -1:]
            buf.scatter_decode(
                [1], [0], tail, None if single else tail + 1, slot_ids_arr=mx.array([1]), pos_ids_arr=mx.array([0]),
            )
            expected = mx.concatenate([k, mx.concatenate([tail, k[:, :, 1:]], axis=2)], axis=0)
            for delta, arr in enumerate([buf.k_buf] if single else [buf.k_buf, buf.v_buf]):
                rows = arr if layout == "b_h_t_d" else arr.transpose(0, 2, 1, 3)
                assert mx.array_equal(rows[:, :, :length], expected + delta).item()
            assert pool.allocated_phys_pages == pages * 2
        finally:
            buf.close()
        assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("window", [False, True])
def test_sparse_quantized_attention_and_rewind(native, bits, batch, window):
    from fast_shared.kv_quant import QuantizedKVCache

    mx.random.seed(100 * batch + bits)
    cfg = dict(bits=bits, group_size=64, use_quarot=bits == 4, bf16_window=window)
    dense = QuantizedKVCache(**cfg)
    with SparseKvPagePool(max_phys_pages=2048, slab_pages=32) as pool:
        sparse = QuantizedKVCache(**cfg, sparse_pool=pool, sparse_capacity=65536)
        assert sparse.is_placement_sparse and not dense.is_placement_sparse
        assert sparse.allocated_nbytes() == 0
        try:
            for width in (135, 1, 3):
                q = mx.random.normal((batch, 4, width, 128)).astype(mx.bfloat16)
                k = mx.random.normal((batch, 2, width, 128)).astype(mx.bfloat16)
                v = mx.random.normal(k.shape).astype(mx.bfloat16)
                ref = dense.attend(q, k, v, scale=128 ** -0.5)
                got = sparse.attend(q, k, v, scale=128 ** -0.5)
                assert mx.array_equal(ref, got).item()
            assert sparse.active_nbytes() == dense.active_nbytes()
            assert sparse.allocated_nbytes() >= pool.physical_mapped_bytes > 0
            assert sparse.allocated_nbytes() < sparse.k_w.nbytes
            for cache in (dense, sparse):
                cache.rewind_to(136)
                mx.eval(*cache.compact_rows(mx.array([batch - 1, 0])))  # guard: allow-eval
            new = mx.random.normal((2, 2, 1, 128)).astype(mx.bfloat16)
            for cache in (dense, sparse):
                cache.write(new, -new)
            for a, b in zip(dense.fetch_dequantized(), sparse.fetch_dequantized(), strict=True):
                assert mx.array_equal(a, b).item()
        finally:
            sparse.close()
        assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("bits", [4, 8])
def test_sparse_quantized_ragged_and_cached(native, bits):
    from fast_shared.kv_quant import QuantizedKVCache

    cfg = dict(bits=bits, group_size=64, use_quarot=bits == 4)
    k = mx.random.normal((2, 2, 40, 128)).astype(mx.float16)
    v = mx.random.normal(k.shape).astype(mx.float16)
    dense = QuantizedKVCache(**cfg)
    with SparseKvPagePool(max_phys_pages=128) as pool:
        sparse = QuantizedKVCache(**cfg, sparse_pool=pool, sparse_capacity=44)
        for cache in (dense, sparse):
            cache.write_ragged(k, v, seq_lens=[37, 40])
            cache.append_ragged(k[:, :, :2], v[:, :, :2], valid_lengths=[2, 1])
        for row in range(2):
            for a, b in zip(dense.fetch_dequantized_row(row), sparse.fetch_dequantized_row(row)):
                assert mx.array_equal(a, b).item()
        sparse.close()
        sparse.append_cached_quantized(*dense.slice_quantized(0, 38))
        assert sparse.offset == 38
        for a, b in zip(sparse.slice_quantized(0, 38), dense.slice_quantized(0, 38)):
            assert mx.array_equal(a, b).item()
        with pytest.raises(ValueError, match="capacity"):
            sparse.write(k, v)
        assert sparse.offset == 38
        sparse.close()
        assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("window", [False, True])
def test_sparse_quantized_ragged_seal_and_padding(native, window):
    from fast_shared.kv_quant import QuantizedKVCache

    cfg = dict(bits=4, use_quarot=True, group_size=64, bf16_window=window)
    k = mx.random.normal((3, 2, 512, 128)).astype(mx.bfloat16)
    dense = QuantizedKVCache(**cfg)
    with SparseKvPagePool(max_phys_pages=128) as pool:
        sparse = QuantizedKVCache(**cfg, sparse_pool=pool, sparse_capacity=180)
        try:
            for cache in (dense, sparse):
                cache.write_ragged(k, -k, seq_lens=[136, 140, 0])
                cache.append_ragged(k[:, :, :37], -k[:, :, :37], valid_lengths=[37, 37, 0])
            for plane in sparse._sparse.planes:
                assert plane.slot_mapped_pages(2) == (0, 0)
            for row, length in enumerate((173, 177)):
                ref = dense.fetch_dequantized_row(row)
                got = sparse.fetch_dequantized_row(row)
                for a, b in zip(ref, got, strict=True):
                    assert a.shape[2] == b.shape[2] == length
                    assert mx.array_equal(a, b).item()
        finally:
            sparse.close()
        assert sparse.allocated_nbytes() == sparse.offset == pool.allocated_phys_pages == 0


def test_sparse_quantized_first_write_allocation_failure(native):
    from fast_shared.kv_quant import QuantizedKVCache

    with SparseKvPagePool(max_phys_pages=4, slab_pages=2) as pool:
        cache = QuantizedKVCache(bits=8, sparse_pool=pool, sparse_capacity=128)
        k = mx.ones((1, 1, 4, 128), dtype=mx.bfloat16)
        with pytest.raises(MemoryError):
            cache.write(k, k)
        assert not pool.has_uncommitted_fence
        assert cache.offset == pool.allocated_phys_pages == 0
        cache.close()


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("bits", [4, 8])
def test_sparse_quantized_slot_restore_and_accept(native, bits, window):
    from fast_shared.kv_quant import QuantizedKVCache

    cfg = dict(bits=bits, use_quarot=bits == 4, bf16_window=window)
    src = QuantizedKVCache(**cfg)
    k = mx.random.normal((1, 2, 260, 128)).astype(mx.bfloat16)
    assert src.begin_deferred_prefill(expected_total_tokens=260)
    src.write(k, -k)
    src.seal_deferred_prefill()
    dense = QuantizedKVCache(**cfg)
    with SparseKvPagePool(max_phys_pages=256, slab_pages=16) as pool:
        sparse = QuantizedKVCache(**cfg, sparse_pool=pool, sparse_capacity=512)
        step = mx.random.normal((2, 2, 4, 128)).astype(mx.bfloat16)
        try:
            for cache in (dense, sparse):
                for i, length in enumerate((140, 260)):
                    restored = cache.scatter_slot_from(src, slot_r=i, b_slots=2, new_len=length, new_max_kv=260)
                    mx.eval(*restored)  # guard: allow-eval
                cache.write(step, -step)
                updates = cache.scatter_decode_and_rewind([140, 260], [3, 1], 260, 4, 2)
                mx.eval(*updates)  # guard: allow-eval
                assert cache.offset == 261
            for ref, got in zip(dense.fetch_dequantized(), sparse.fetch_dequantized(), strict=True):
                for i, length in enumerate((143, 261)):
                    assert mx.array_equal(ref[i, :, :length], got[i, :, :length]).item()
        finally:
            sparse.close()
        assert pool.allocated_phys_pages == 0
