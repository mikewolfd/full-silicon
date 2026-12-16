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
