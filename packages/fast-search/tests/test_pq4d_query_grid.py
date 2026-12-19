"""PQ4D short-query grid routing and exact Metal score parity."""

from types import SimpleNamespace

import numpy as np
import pytest

from fast_search import vpack


def test_q8_grid_limits():
    mx = SimpleNamespace(device_info=lambda: {"device_name": "Apple M5"})
    use = vpack._pq4d_q8_flat_grid
    assert use(mx, 1024, 32, 4096)
    assert use(SimpleNamespace(device_info=lambda: {"device_name": "Apple M4 Pro"}), 1024, 16, 4096)
    assert not use(mx, 1024, 4, 4096)
    assert not use(mx, 1024, 7, 4096)
    assert use(mx, 1024, 15, (2**24 - 1) // 15)
    assert not use(mx, 1024, 15, (2**24 - 1) // 15 + 1)
    assert not use(mx, 1024, 8, 1023)
    assert use(mx, 1024, 8, 1024)
    assert use(mx, 1024, 17, 4096)
    assert use(mx, 1024, 61, 25000)
    assert not use(mx, 1024, 3, 25000)
    assert use(mx, 1024, 8, 250000)
    assert not use(mx, 512, 32, 4096)
    assert not use(mx, 1024, 64, 1 << 18)
    assert not use(None, 1024, 32, 4096)
    for name in ("Apple M5 Pro", "Apple M5 Max", "Apple M6", "Apple M4", "Apple M4 Max", ""):
        info = {"device_name": name, "architecture": "applegpu_g17g"}
        assert not use(SimpleNamespace(device_info=lambda: info), 1024, 32, 4096)
    assert not use(SimpleNamespace(device_info=lambda: {"architecture": "applegpu_g18g"}), 1024, 32, 4096)


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("agg,scaled", [("sum", True), ("max", False), ("mean", True), ("max", True), ("sum", False)])
def test_q8_query_grid_exact(monkeypatch, agg, scaled):
    """Exercise a partial document slab, empty doc, zero vector and 64+1 query chunks."""
    import mlx.core as mx

    rng = np.random.default_rng(143)
    queries = mx.array(rng.standard_normal((65, 5, 1024), dtype=np.float32))
    const = mx.array(rng.standard_normal((65, 5), dtype=np.float32))
    cb = mx.array(rng.standard_normal((16, 4), dtype=np.float32))
    codes = mx.array(rng.integers(0, 2**32, (19, 32), dtype=np.uint32))
    offsets = mx.array([0, 1, 1, 3, 7, 10, 11, 19], dtype=mx.int32)
    sb = mx.array([[0, 1]] + [[1, -1]] * 18, dtype=mx.float16) if scaled else None
    if agg == "mean":
        const[0, 0] = float("nan")
    args = (queries, const, cb, mx.sum(cb * cb, axis=1) * 0.5, codes, offsets, sb)
    monkeypatch.setattr(vpack, "_pq4d_q8_flat_grid", lambda mx, dim, batch, slabs: batch == 64)
    actual = vpack.pq4d_c16_maxsim_score_metal(*args, agg=agg)
    monkeypatch.setattr(vpack, "_pq4d_q8_flat_grid", lambda *args: False)
    expected = vpack.pq4d_c16_maxsim_score_metal(*args, agg=agg)
    assert actual.shape == (65, 7)
    assert mx.array_equal(actual.view(mx.uint32), expected.view(mx.uint32)).item()
    assert mx.all(actual[:, 1] < -1e29).item()
    if agg == "mean":
        assert mx.isnan(actual[0, 2]).item()
    if scaled:
        assert mx.all(actual[1:, 0] == 0).item()


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("tokens", [8, 9])
def test_real_chunk_dispatch(monkeypatch, tokens):
    """A 64+9 batch uses both flat launches only for short queries on qualified chips."""
    import mlx.core as mx

    calls = []
    original = vpack._build_pq4d_c16_maxsim_q8_kernel

    def capture(*args, flat_grid):
        kernel = original(*args, flat_grid=flat_grid)

        def launch(**kwargs):
            calls.append((flat_grid, kwargs["grid"]))
            return kernel(**kwargs)

        return launch

    monkeypatch.setattr(vpack, "_build_pq4d_c16_maxsim_q8_kernel", capture)
    n = 4097
    q = mx.zeros((73, tokens, 1024))
    cb = mx.ones((16, 4))
    args = (q, mx.zeros((73, tokens)), cb, mx.ones((16,)), mx.zeros((n, 32), dtype=mx.uint32), mx.arange(n + 1))
    scores = vpack.pq4d_c16_maxsim_score_metal(*args)
    mx.eval(scores)
    assert scores.shape == (73, n)
    if tokens > 8:
        assert not calls
        return
    flat = mx.device_info().get("device_name") in ("Apple M4 Pro", "Apple M5")
    x = 1025 * 128
    assert calls == [(flat, (x * b, 1, 1) if flat else (x, b, 1)) for b in (64, 9)]
    monkeypatch.setattr(vpack, "_pq4d_q8_flat_grid", lambda *args: False)
    ref = vpack.pq4d_c16_maxsim_score_metal(*args)
    assert mx.array_equal(scores.view(mx.uint32), ref.view(mx.uint32)).item()


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("agg,scaled,tokens", [("sum", True, 16), ("max", False, 9), ("mean", True, 23), ("max", True, 16)])
def test_q16_query_grid_exact(monkeypatch, agg, scaled, tokens):
    """The query-serial q16 grid returns the same bits: partial slab, empty doc, zero vector, 64+1 queries."""
    import mlx.core as mx

    rng = np.random.default_rng(616)
    queries = mx.array(rng.standard_normal((65, tokens, 1024), dtype=np.float32))
    const = mx.array(rng.standard_normal((65, tokens), dtype=np.float32))
    cb = mx.array(rng.standard_normal((16, 4), dtype=np.float32))
    codes = mx.array(rng.integers(0, 2**32, (19, 32), dtype=np.uint32))
    offsets = mx.array([0, 1, 1, 3, 7, 10, 11, 19], dtype=mx.int32)
    sb = mx.array([[0, 1]] + [[1, -1]] * 18, dtype=mx.float16) if scaled else None
    if agg == "mean":
        const[0, 0] = float("nan")
    args = (queries, const, cb, mx.sum(cb * cb, axis=1) * 0.5, codes, offsets, sb)
    monkeypatch.setattr(vpack, "_pq4d_q16_flat_grid", lambda mx, dim, batch, slabs: batch == 64)
    actual = vpack.pq4d_c16_maxsim_score_metal(*args, agg=agg)
    monkeypatch.setattr(vpack, "_pq4d_q16_flat_grid", lambda *args: False)
    expected = vpack.pq4d_c16_maxsim_score_metal(*args, agg=agg)
    assert actual.shape == (65, 7)
    assert mx.array_equal(actual.view(mx.uint32), expected.view(mx.uint32)).item()
    assert mx.all(actual[:, 1] < -1e29).item()
    if agg == "mean":
        assert mx.isnan(actual[0, 2]).item()
    if scaled:
        assert mx.all(actual[1:, 0] == 0).item()


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("scaled", [True, False])
def test_dense_qtiled_grid_exact(monkeypatch, scaled):
    """D > 1024 dense scoring keeps its bits under the query-serial grid (partial vector block and query tile)."""
    import mlx.core as mx

    from fast_search.codecs import pq4d

    rng = np.random.default_rng(1536)
    n, q_n, dim = 1001, 9, 1536
    q = mx.array(rng.standard_normal((q_n, dim), dtype=np.float32))
    const = mx.array(rng.standard_normal((q_n,), dtype=np.float32))
    const[4] = float("nan")
    cb = mx.array(rng.standard_normal((16, 4), dtype=np.float32))
    codes = mx.array(rng.integers(0, 2**32, (n, dim // 32), dtype=np.uint32))
    sb = None
    if scaled:
        sb_np = np.stack([rng.uniform(0.5, 1.5, n), rng.uniform(-0.2, 0.0, n)], 1).astype(np.float16)
        sb_np[7] = [0.0, 1.0]
        sb = mx.array(sb_np)
    args = (q, const, cb, mx.sum(cb * cb, axis=1) * 0.5, codes, sb)
    monkeypatch.setattr(pq4d, "_pq4d_dense_flat_grid", lambda *a: True)
    actual = pq4d.pq4d_c16_dense_batch_score_metal(*args)
    monkeypatch.setattr(pq4d, "_pq4d_dense_flat_grid", lambda *a: False)
    expected = pq4d.pq4d_c16_dense_batch_score_metal(*args)
    assert actual.shape == (q_n, n)
    assert mx.array_equal(actual.view(mx.uint32), expected.view(mx.uint32)).item()
    assert mx.all(mx.isnan(actual[4])).item()
    if scaled:
        assert mx.all(actual[mx.array([0, 1, 2, 3, 5, 6, 7, 8]), 7] == 0).item()


def test_q16_grid_limits(monkeypatch):
    monkeypatch.delenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", raising=False)
    mx = SimpleNamespace(device_info=lambda: {"device_name": "Apple M5"})
    mx_m4p = SimpleNamespace(device_info=lambda: {"device_name": "Apple M4 Pro"})
    use = vpack._pq4d_q16_flat_grid
    assert use(mx, 1024, 2, 256)
    assert not use(mx_m4p, 512, 64, 4096)
    assert use(mx, 768, 8, 4096)
    assert not use(mx, 1024, 1, 4096)
    assert not use(mx, 1024, 2, 255)
    assert not use(mx, 384, 8, 4096)
    assert not use(mx, 1152, 8, 4096)
    largest = (2**31 - 1) // (64 * 128)
    assert use(mx, 1024, 64, largest)
    assert not use(mx, 1024, 64, largest + 1)
    assert not use(None, 1024, 8, 4096)
    for name in ("Apple M5 Pro", "Apple M4 Max", "Apple M4", ""):
        assert not use(SimpleNamespace(device_info=lambda name=name: {"device_name": name}), 1024, 8, 4096)
    monkeypatch.setenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", "1")
    assert use(mx_m4p, 512, 64, 4096)
    for name in ("Apple M5 Pro", "Apple M4 Max", "Apple M4", ""):
        assert not use(SimpleNamespace(device_info=lambda name=name: {"device_name": name}), 1024, 8, 4096)


def test_dense_grid_limits(monkeypatch):
    from fast_search.codecs import pq4d

    monkeypatch.delenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", raising=False)
    mx = SimpleNamespace(device_info=lambda: {"device_name": "Apple M5"})
    mx_m4p = SimpleNamespace(device_info=lambda: {"device_name": "Apple M4 Pro"})
    use = pq4d._pq4d_dense_flat_grid
    assert use(mx, 1536, 8, 256)
    assert use(mx, 2048, 64, 1024)
    assert not use(mx_m4p, 1536, 8, 256)
    assert not use(mx, 1024, 64, 1024)  # the D <= 1024 TG-SRAM LUT path keeps the 2D grid
    assert not use(mx, 1536, 7, 1024)
    assert not use(mx, 1536, 8, 255)
    assert use(mx, 2048, 8, 2**23 - 1)
    assert not use(mx, 2048, 8, 2**23)  # 2**23 blocks x 2 query tiles x 128 threads = 2**31
    assert not use(None, 1536, 8, 256)
    assert not use(SimpleNamespace(device_info=lambda: {"device_name": "Apple M5 Max"}), 1536, 8, 256)
    monkeypatch.setenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", "1")
    assert use(mx_m4p, 1536, 8, 256)
    assert not use(SimpleNamespace(device_info=lambda: {"device_name": "Apple M4 Max"}), 1536, 8, 256)


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
def test_q16_real_chunk_dispatch(monkeypatch):
    """A 64+3 batch of 17-token queries uses the flat q16 launch on certified M5 (opt-in M4 Pro); one query never does."""
    import mlx.core as mx

    monkeypatch.delenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", raising=False)
    calls = []
    original = vpack._build_pq4d_c16_maxsim_kernel

    def capture(*args, flat_grid):
        kernel = original(*args, flat_grid=flat_grid)

        def launch(**kwargs):
            calls.append((flat_grid, kwargs["grid"]))
            return kernel(**kwargs)

        return launch

    monkeypatch.setattr(vpack, "_build_pq4d_c16_maxsim_kernel", capture)
    n = 1025
    rng = np.random.default_rng(17)
    cb = mx.ones((16, 4))
    codes = mx.array(rng.integers(0, 2**32, (n, 32), dtype=np.uint32))
    tail = (cb, mx.ones((16,)), codes, mx.arange(n + 1))
    q = mx.array(rng.standard_normal((67, 17, 1024), dtype=np.float32))
    args = (q, mx.zeros((67, 17))) + tail
    scores = vpack.pq4d_c16_maxsim_score_metal(*args)
    mx.eval(scores)
    dev_name = mx.device_info().get("device_name")
    flat = dev_name == "Apple M5"
    x = 257 * 128
    assert calls == [(flat, (x * b, 1, 1) if flat else (x, b, 1)) for b in (64, 64, 3, 3)]
    if dev_name == "Apple M4 Pro":
        calls.clear()
        monkeypatch.setenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", "1")
        optin_scores = vpack.pq4d_c16_maxsim_score_metal(*args)
        mx.eval(optin_scores)
        assert calls == [(True, (x * b, 1, 1)) for b in (64, 64, 3, 3)]
        assert mx.array_equal(optin_scores.view(mx.uint32), scores.view(mx.uint32)).item()
        monkeypatch.delenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", raising=False)
    calls.clear()
    single = vpack.pq4d_c16_maxsim_score_metal(q[:1], mx.zeros((1, 17)), *tail)
    mx.eval(single)
    assert calls == [(False, (x, 1, 1))] * 2
    monkeypatch.setattr(vpack, "_pq4d_q16_flat_grid", lambda *a: False)
    ref = vpack.pq4d_c16_maxsim_score_metal(*args)
    assert mx.array_equal(scores.view(mx.uint32), ref.view(mx.uint32)).item()


@pytest.mark.skipif(not vpack.metal_available(), reason="Apple Metal required")
def test_dense_real_dispatch(monkeypatch):
    """D=1536 dense batches use the flat launch from 8 queries on certified M5 (opt-in M4 Pro), never at 4."""
    import mlx.core as mx

    from fast_search.codecs import pq4d

    monkeypatch.delenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", raising=False)
    calls = []
    original = pq4d._build_pq4d_c16_dense_qtiled_kernel

    def capture(*args, **kwargs):
        kernel, vecs = original(*args, **kwargs)

        def launch(**kw):
            calls.append((kwargs["flat_grid"], kw["grid"]))
            return kernel(**kw)

        return launch, vecs

    monkeypatch.setattr(pq4d, "_build_pq4d_c16_dense_qtiled_kernel", capture)
    n, dim = 65537, 1536
    rng = np.random.default_rng(65537)
    cb = mx.ones((16, 4))
    codes = mx.array(rng.integers(0, 2**32, (n, dim // 32), dtype=np.uint32))
    dev_name = mx.device_info().get("device_name")
    flat = dev_name == "Apple M5"
    x = 257 * 128
    for q_n, tiles, want in ((9, 3, flat), (4, 1, False)):
        calls.clear()
        q = mx.array(rng.standard_normal((q_n, dim), dtype=np.float32))
        args = (q, mx.zeros((q_n,)), cb, mx.ones((16,)), codes)
        scores = pq4d.pq4d_c16_dense_batch_score_metal(*args)
        mx.eval(scores)
        assert calls == [(want, (x * tiles, 1, 1) if want else (x, tiles, 1))]
        if dev_name == "Apple M4 Pro" and q_n == 9:
            calls.clear()
            monkeypatch.setenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", "1")
            optin_scores = pq4d.pq4d_c16_dense_batch_score_metal(*args)
            mx.eval(optin_scores)
            assert calls == [(True, (x * tiles, 1, 1))]
            assert mx.array_equal(optin_scores.view(mx.uint32), scores.view(mx.uint32)).item()
            monkeypatch.delenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", raising=False)
        monkeypatch.setattr(pq4d, "_pq4d_dense_flat_grid", lambda *a: False)
        ref = pq4d.pq4d_c16_dense_batch_score_metal(*args)
        monkeypatch.undo()
        monkeypatch.delenv("FAST_SILICON_PQ4D_FLAT_GRID_M4PRO", raising=False)
        monkeypatch.setattr(pq4d, "_build_pq4d_c16_dense_qtiled_kernel", capture)
        assert mx.array_equal(scores.view(mx.uint32), ref.view(mx.uint32)).item()
