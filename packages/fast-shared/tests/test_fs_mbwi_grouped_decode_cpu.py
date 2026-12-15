"""Pure-CPU tests for wide grouped decode (`m_tasks <= 256`, `fs-mbwi`)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_shared import moe_xort_mixed_metal as omx


def _ref_decode_routes_narrow(rhs_indices: np.ndarray) -> np.ndarray:
    """Bit-exact mirror of `omx_xort_decode_routes` (`m_tasks <= 64`)."""
    rhs = np.asarray(rhs_indices, dtype=np.uint32).reshape(-1)
    count = int(rhs.size)
    assert count <= 64
    routes = np.zeros((count,), dtype=np.uint32)
    for i in range(count):
        target = int(rhs[i])
        matches = 0
        for j in range(count):
            if int(rhs[j]) == target:
                matches |= 1 << j
        earlier = (1 << i) - 1
        rank = (matches & earlier).bit_count()
        remaining = matches.bit_count() - rank
        if rank % 4 != 0 and not (rank % 4 == 2 and remaining == 1):
            routes[i] = 0
            continue
        size = 4 if remaining >= 4 else (2 if remaining >= 2 else 1)
        members = matches & ~earlier
        route = size << 24
        for j in range(size):
            lsb = members & -members
            idx = lsb.bit_length() - 1
            route |= idx << (6 * j)
            members &= members - 1
        routes[i] = np.uint32(route)
    return routes


def _ref_decode_routes_wide(rhs_indices: np.ndarray) -> np.ndarray:
    """Bit-exact mirror of `omx_xort_decode_routes_256` (`m_tasks <= 256`)."""
    rhs = np.asarray(rhs_indices, dtype=np.uint32).reshape(-1)
    count = int(rhs.size)
    assert count <= 256
    routes = np.zeros((count, 2), dtype=np.uint32)
    rhs_list = [int(v) for v in rhs]
    for i in range(count):
        target = rhs_list[i]
        rank = 0
        remaining = 0
        packed = 0
        for j in range(count):
            eq = 1 if rhs_list[j] == target else 0
            ge = 1 if j >= i else 0
            rank += eq & (1 - ge)
            take = eq & ge
            shift = (remaining & 3) << 3
            if take != 0 and remaining < 4:
                packed |= (j & 255) << shift
            remaining += take
        rem4 = rank & 3
        if rem4 != 0 and not (rem4 == 2 and remaining == 1):
            routes[i, 0] = 0
            routes[i, 1] = 0
            continue
        size = 4 if remaining >= 4 else (2 if remaining >= 2 else 1)
        keep_mask = 0xFFFFFFFF if size == 4 else ((1 << (8 * size)) - 1)
        routes[i, 0] = np.uint32(size)
        routes[i, 1] = np.uint32(packed & keep_mask)
    return routes


def _decode_partition_narrow(routes: np.ndarray) -> list[tuple[int, ...]]:
    groups: list[tuple[int, ...]] = []
    for leader, raw in enumerate(np.asarray(routes, dtype=np.uint32).tolist()):
        size = (raw >> 24) & 0xFF
        if size == 0:
            assert raw == 0
            continue
        assert size in (1, 2, 4)
        members = tuple((raw >> (6 * j)) & 63 for j in range(size))
        assert members[0] == leader
        groups.append(members)
    return groups


def _decode_partition_wide(routes: np.ndarray) -> list[tuple[int, ...]]:
    arr = np.asarray(routes, dtype=np.uint32)
    assert arr.ndim == 2 and arr.shape[1] == 2
    groups: list[tuple[int, ...]] = []
    for leader in range(arr.shape[0]):
        size = int(arr[leader, 0])
        packed = int(arr[leader, 1])
        if size == 0:
            assert packed == 0
            continue
        assert size in (1, 2, 4)
        if size < 4:
            assert (packed >> (8 * size)) == 0, f"dirty high bytes at leader={leader} size={size}: {packed:#x}"
        members = tuple((packed >> (8 * j)) & 255 for j in range(size))
        assert members[0] == leader
        groups.append(members)
    return groups


def _assert_valid_partition(rhs: np.ndarray, groups: list[tuple[int, ...]]) -> None:
    count = int(rhs.size)
    flat: list[int] = []
    by_expert_sizes: dict[int, list[int]] = {}
    for g in groups:
        assert len(g) in (1, 2, 4)
        assert list(g) == sorted(g)
        assert len(set(g)) == len(g)
        eid = int(rhs[g[0]])
        for idx in g:
            assert 0 <= idx < count
            assert int(rhs[idx]) == eid
        by_expert_sizes.setdefault(eid, []).append(len(g))
        flat.extend(g)
    assert sorted(flat) == list(range(count))
    for eid, sizes in by_expert_sizes.items():
        total = int(np.sum(rhs == eid))
        expected = [4] * (total // 4)
        rem = total % 4
        if rem >= 2:
            expected.append(2)
            rem -= 2
        if rem == 1:
            expected.append(1)
        assert sizes == expected, f"expert={eid} total={total}: got {sizes}, expected {expected}"


def _make_fake_mx() -> tuple[Any, dict[str, dict[str, Any]]]:
    captured: dict[str, dict[str, Any]] = {}

    class _FakeFast:
        @staticmethod
        def metal_kernel(**kwargs: Any) -> dict[str, Any]:
            captured[str(kwargs["name"])] = kwargs
            return kwargs

    class _FakeMx:
        fast = _FakeFast()

    return _FakeMx(), captured


def test_defaults_and_constants_cpu() -> None:
    """Keep `group_decode_tasks=False` and `DEFAULT_FUSED_GU_MAX_M=64` defaults unchanged."""
    assert omx.DEFAULT_FUSED_GU_MAX_M == 64
    assert omx._GROUPED_DECODE_NARROW_MAX_TASKS == 64
    assert omx._GROUPED_DECODE_MAX_TASKS == 256
    sig_fn = inspect.signature(omx.moe_xort_mixed_switch_glu)
    assert sig_fn.parameters["group_decode_tasks"].default is False
    assert sig_fn.parameters["fused_gu_max_m"].default == 64
    sig_cls = inspect.signature(omx.OmxXortMoEWeights.__call__)
    assert sig_cls.parameters["group_decode_tasks"].default is False
    assert sig_cls.parameters["fused_gu_max_m"].default == 64


def test_wide_routes_exact_match_with_narrow_1_to_64_cpu() -> None:
    """Wide 8-bit route builder yields the exact same partition as narrow 6-bit for all `m_tasks in 1..64`."""
    rng = np.random.default_rng(404)
    for m_tasks in range(1, 65):
        n_exp = max(1, m_tasks // 3)
        rhs = rng.integers(0, n_exp, size=(m_tasks,), dtype=np.uint32)
        g_narrow = _decode_partition_narrow(_ref_decode_routes_narrow(rhs))
        g_wide = _decode_partition_wide(_ref_decode_routes_wide(rhs))
        assert g_wide == g_narrow, f"mismatch at m_tasks={m_tasks}"
        _assert_valid_partition(rhs, g_wide)


def test_wide_routes_all_lengths_1_to_256_cpu() -> None:
    """Verify valid `{4, 2, 1}` partitioning across every single `m_tasks in 1..256`."""
    rng = np.random.default_rng(25600)
    for m_tasks in range(1, 257):
        n_exp = int(rng.integers(1, min(64, m_tasks) + 1))
        rhs = rng.integers(0, n_exp, size=(m_tasks,), dtype=np.uint32)
        groups = _decode_partition_wide(_ref_decode_routes_wide(rhs))
        _assert_valid_partition(rhs, groups)


@pytest.mark.parametrize("m_tasks", [1, 2, 3, 4, 5, 8, 63, 64, 65, 128, 129, 255, 256])
def test_wide_routes_boundaries_distinct_and_uniform_cpu(m_tasks: int) -> None:
    """Verify all-distinct and all-same-expert routing at every key boundary (including idx 255)."""
    distinct = np.arange(m_tasks, dtype=np.uint32)
    routes_d = _ref_decode_routes_wide(distinct)
    groups_d = _decode_partition_wide(routes_d)
    assert groups_d == [(i,) for i in range(m_tasks)]
    assert int(routes_d[-1, 0]) == 1 and int(routes_d[-1, 1]) == m_tasks - 1

    same = np.full((m_tasks,), 7, dtype=np.uint32)
    routes_s = _ref_decode_routes_wide(same)
    groups_s = _decode_partition_wide(routes_s)
    _assert_valid_partition(same, groups_s)
    if m_tasks == 256:
        assert len(groups_s) == 64
        assert groups_s[-1] == (252, 253, 254, 255)
        assert int(routes_s[252, 0]) == 4
        assert int(routes_s[252, 1]) == 0xFFFEFDFC
    if m_tasks == 255:
        assert groups_s[-2:] == [(252, 253), (254,)]
        # Verify byte 2 (254) was cleared when remaining==3 -> size==2.
        assert int(routes_s[252, 0]) == 2
        assert int(routes_s[252, 1]) == (252 | (253 << 8))


@pytest.mark.parametrize("group_size", [1, 2, 3, 4, 5, 6, 7, 8, 9])
def test_wide_routes_duplicate_expert_group_sizes_cpu(group_size: int) -> None:
    """Verify contiguous and shuffled duplicate-expert runs of sizes 1..9 embedded past index 128."""
    rng = np.random.default_rng(700 + group_size)
    # Place 10 copies of the target group size plus distinct padding up to <= 256, testing high indices.
    runs = np.repeat(np.arange(10, dtype=np.uint32), group_size)
    pad_len = min(256 - runs.size, 140)
    pad = np.arange(100, 100 + pad_len, dtype=np.uint32)
    for arr in (
        np.concatenate([pad, runs]),
        rng.permutation(np.concatenate([pad, runs])),
    ):
        routes = _ref_decode_routes_wide(arr)
        groups = _decode_partition_wide(routes)
        _assert_valid_partition(arr, groups)
        for eid in range(10):
            eid_groups = [g for g in groups if int(arr[g[0]]) == eid]
            sizes = [len(g) for g in eid_groups]
            if group_size == 1:
                assert sizes == [1]
            elif group_size == 2:
                assert sizes == [2]
            elif group_size == 3:
                assert sizes == [2, 1]
            elif group_size == 4:
                assert sizes == [4]
            elif group_size == 5:
                assert sizes == [4, 1]
            elif group_size == 8:
                assert sizes == [4, 4]


def test_wide_routes_simulated_scatter_execution_cpu() -> None:
    """Simulate grouped-decode 8-bit route unpack and scatter on `m_tasks in {65, 128, 192, 256}`."""
    rng = np.random.default_rng(909)
    for b_sz, top_k in ((13, 5), (16, 8), (24, 8), (32, 8)):
        m_tasks = b_sz * top_k
        eids = rng.integers(0, 12, size=(m_tasks,), dtype=np.uint32)
        lhs = np.repeat(np.arange(b_sz, dtype=np.uint32), top_k)
        routes = _ref_decode_routes_wide(eids)
        out = np.full((m_tasks,), -1.0, dtype=np.float64)
        writes = np.zeros((m_tasks,), dtype=np.int32)
        for task in range(m_tasks):
            size = int(routes[task, 0])
            if size == 0:
                continue
            route = int(routes[task, 1])
            eid = int(eids[task])
            for j in range(size):
                t_idx = (route >> (8 * j)) & 255
                tok = int(lhs[t_idx])
                out[t_idx] = float(tok * 1000 + eid)
                writes[t_idx] += 1
        assert np.all(writes == 1)
        expected = (lhs.astype(np.int64) * 1000 + eids.astype(np.int64)).astype(np.float64)
        np.testing.assert_array_equal(out, expected)


def test_narrow_path_msl_unchanged_and_wide_kernel_shapes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify narrow kernels keep legacy names/keys/6-bit packing and wide kernels use 8-bit `uint[2]`."""
    fake_mx, captured = _make_fake_mx()
    monkeypatch.setattr(omx, "_OMX_QMV_KERNELS", {})

    k_r_narrow = omx._get_decode_routes_kernel(fake_mx)
    k_r_wide = omx._get_decode_routes_kernel(fake_mx, wide=True)
    assert k_r_narrow["name"] == "omx_xort_decode_routes"
    assert k_r_narrow["ensure_row_contiguous"] is True
    assert "ulong matches = 0ul;" in k_r_narrow["source"]
    assert "uint route = size << 24;" in k_r_narrow["source"]
    assert "routes[i] = route;" in k_r_narrow["source"]
    assert ("decode_routes",) in omx._OMX_QMV_KERNELS

    assert k_r_wide["name"] == "omx_xort_decode_routes_256"
    assert k_r_wide["ensure_row_contiguous"] is True
    assert "threadgroup" not in k_r_wide["source"]
    assert "routes[i * 2u] = size;" in k_r_wide["source"]
    assert "routes[i * 2u + 1u] = packed & keep_mask;" in k_r_wide["source"]
    assert "(j & 255u)" in k_r_wide["source"]
    assert "0xFFFFFFFFu" in k_r_wide["source"]
    assert ("decode_routes", 256) in omx._OMX_QMV_KERNELS

    k_g_narrow = omx._get_grouped_decode_qmv_kernel(fake_mx, False, True)
    k_g_wide = omx._get_grouped_decode_qmv_kernel(fake_mx, False, True, wide_routes=True)
    assert k_g_narrow["name"] == "omx_xort_grouped_decode_bias0_act1"
    assert ("grouped_decode", False, True) in omx._OMX_QMV_KERNELS
    assert "uint route = routes[task], size = route >> 24;" in k_g_narrow["source"]
    assert "& 63u" in k_g_narrow["source"]
    assert "& 255u" not in k_g_narrow["source"]

    assert k_g_wide["name"] == "omx_xort_grouped_decode_none_clamped_swiglu_bias0_act1_w256"
    assert ("grouped_decode", False, True, "none", True, "clamped_swiglu", "", True) in omx._OMX_QMV_KERNELS
    assert k_g_wide["ensure_row_contiguous"] is True
    assert "uint size = routes[task * 2u];" in k_g_wide["source"]
    assert "uint route = routes[task * 2u + 1u];" in k_g_wide["source"]
    assert "& 255u" in k_g_wide["source"]
    assert ">> 24" in k_g_wide["source"]  # 4th byte of 8-bit packed route (size==4)
    assert "route >> 6" not in k_g_wide["source"]
    assert "route >> 12" not in k_g_wide["source"]
    assert "route >> 18" not in k_g_wide["source"]
    assert "& 63u" not in k_g_wide["source"]

    # Non-legacy xort3_g128 uniform (has_cold=False) wide variant and error guard.
    k_x3_hc0 = omx._get_grouped_decode_qmv_kernel(
        fake_mx, False, False, hot_format="xort3_g128", has_cold=False, wide_routes=True
    )
    assert k_x3_hc0["name"] == "omx_xort_grouped_decode_xort3_g128_hc0_bias0_act0_w256"
    assert "packed" not in k_x3_hc0["input_names"]
    assert "uint size = routes[task * 2u];" in k_x3_hc0["source"]
    assert "routes" in captured["omx_xort_decode_routes_256"]["output_names"]

    with pytest.raises(ValueError, match="has_cold=False"):
        omx._get_grouped_decode_qmv_kernel(fake_mx, False, False, hot_format="none", has_cold=False, wide_routes=True)


def _run_dispatch_probe(
    monkeypatch: pytest.MonkeyPatch,
    m_tokens: int,
    top_k: int,
    *,
    group_decode_tasks: bool = True,
    fused_gu_max_m: int | None = None,
) -> dict[str, Any]:
    import mlx.core as mx

    dim = 128
    e_cold = 8
    events: dict[str, Any] = {
        "route_calls": [],
        "grouped_gu": [],
        "fused_gu": [],
        "qmv": [],
    }

    def _fake_validate(packed: Any, meta: Any, *, K: int, L: int = 12) -> tuple[int, int, int, bool]:
        return (int(packed.shape[0]), int(packed.shape[1]), (K + 127) // 128, False)

    def _fake_routes_kern(_mx: Any, *args: Any, **kwargs: Any) -> Any:
        # Ensure narrow path passes no extra kwargs so legacy 1-arg monkeypatches stay intact.
        assert not args
        wide = kwargs.get("wide", False)
        def _run(**rkw: Any) -> list[Any]:
            events["route_calls"].append(
                {
                    "kwargs_passed": dict(kwargs),
                    "wide": wide,
                    "grid": rkw["grid"],
                    "threadgroup": rkw["threadgroup"],
                    "output_shapes": rkw["output_shapes"],
                }
            )
            return [mx.zeros(rkw["output_shapes"][0], dtype=mx.uint32)]

        return _run

    def _fake_grouped_decode(*args: Any, **kwargs: Any) -> Any:
        events["grouped_gu"].append(
            {
                "routes_shape": tuple(args[4].shape),
                "wide_routes": kwargs.get("wide_routes"),
                "fused": len(args) > 10 and args[10] is not None,
            }
        )
        return mx.zeros((m_tokens * top_k, dim), dtype=mx.bfloat16)

    def _fake_fused_gu(*args: Any, **kwargs: Any) -> Any:
        events["fused_gu"].append(True)
        return mx.zeros((m_tokens * top_k, dim), dtype=mx.bfloat16)

    def _fake_qmv(*args: Any, **kwargs: Any) -> Any:
        dr = kwargs.get("decode_routes")
        events["qmv"].append(
            {
                "n_dim": int(kwargs["n_dim"]),
                "has_routes": dr is not None,
                "routes_shape": None if dr is None else tuple(dr.shape),
                "wide_routes": kwargs.get("wide_routes"),
            }
        )
        return mx.zeros((m_tokens * top_k, int(kwargs["n_dim"])), dtype=mx.bfloat16)

    monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: True)
    monkeypatch.setattr(omx, "validate_xort_g128_tensors", _fake_validate)
    monkeypatch.setattr(omx, "_get_decode_routes_kernel", _fake_routes_kern)
    monkeypatch.setattr(omx, "_launch_grouped_decode", _fake_grouped_decode)
    monkeypatch.setattr(omx, "_launch_omx_fused_gu_act_metal", _fake_fused_gu)
    monkeypatch.setattr(omx, "_launch_omx_qmv_metal", _fake_qmv)

    z = mx.zeros((1, 1, 1), dtype=mx.uint32)
    extra: dict[str, Any] = {}
    if fused_gu_max_m is not None:
        extra["fused_gu_max_m"] = fused_gu_max_m
    omx.moe_xort_mixed_switch_glu(
        mx.zeros((m_tokens, dim), dtype=mx.bfloat16),
        mx.zeros((m_tokens, top_k), dtype=mx.uint32),
        k_dim=dim,
        interm_dim=dim,
        L=12,
        gu_xort_packed=mx.broadcast_to(z, (e_cold, 2 * dim, 1)),
        gu_xort_meta=mx.broadcast_to(z, (e_cold, 2 * dim, 1)),
        dn_xort_packed=mx.broadcast_to(z, (e_cold, dim, 1)),
        dn_xort_meta=mx.broadcast_to(z, (e_cold, dim, 1)),
        prefill_dequant_min_m=m_tokens + 1,
        group_decode_tasks=group_decode_tasks,
        **extra,
    )
    return events


@pytest.mark.parametrize(
    ("m_tokens", "top_k", "expect_mode", "expect_tg"),
    [
        (2, 1, "narrow", 32),      # 2
        (4, 8, "narrow", 32),      # 32
        (9, 7, "narrow", 64),      # 63
        (8, 8, "narrow", 64),      # 64
        (16, 4, "narrow", 64),     # 64
        (13, 5, "wide", 96),       # 65
        (12, 8, "wide", 96),       # 96
        (16, 8, "wide", 128),      # 128 (Qwen4 B=16, top_k=8)
        (43, 3, "wide", 160),      # 129
        (24, 8, "wide", 192),      # 192
        (51, 5, "wide", 256),      # 255
        (32, 8, "wide", 256),      # 256 (Qwen4 B=32, top_k=8)
        (257, 1, "none", 0),       # 257 (fallback to ungrouped)
        (43, 6, "none", 0),        # 258
        (33, 8, "none", 0),        # 264
        (1, 128, "none", 0),       # single token stays ungrouped
    ],
)
def test_grouped_decode_dispatch_boundaries_cpu(
    monkeypatch: pytest.MonkeyPatch,
    m_tokens: int,
    top_k: int,
    expect_mode: str,
    expect_tg: int,
) -> None:
    """Verify narrow (<=64), wide (65..256), and ungrouped (>256) dispatch boundaries and TG sizing."""
    m_tasks = m_tokens * top_k
    ev = _run_dispatch_probe(monkeypatch, m_tokens, top_k, group_decode_tasks=True, fused_gu_max_m=256)
    if expect_mode == "none":
        assert ev["route_calls"] == []
        assert ev["grouped_gu"] == []
        assert all(not q["has_routes"] and q["wide_routes"] is False for q in ev["qmv"])
        return

    assert len(ev["route_calls"]) == 1
    rc = ev["route_calls"][0]
    assert rc["grid"] == (expect_tg, 1, 1)
    assert rc["threadgroup"] == (expect_tg, 1, 1)
    if expect_mode == "narrow":
        assert rc["wide"] is False
        assert rc["kwargs_passed"] == {}
        assert rc["output_shapes"] == [(m_tasks,)]
        assert ev["grouped_gu"] == [{"routes_shape": (m_tasks,), "wide_routes": False, "fused": True}]
        assert ev["qmv"] == [{"n_dim": 128, "has_routes": True, "routes_shape": (m_tasks,), "wide_routes": False}]
    else:
        assert rc["wide"] is True
        assert rc["kwargs_passed"] == {"wide": True}
        assert rc["output_shapes"] == [(m_tasks, 2)]
        assert ev["grouped_gu"] == [{"routes_shape": (m_tasks, 2), "wide_routes": True, "fused": True}]
        assert ev["qmv"] == [{"n_dim": 128, "has_routes": True, "routes_shape": (m_tasks, 2), "wide_routes": True}]


@pytest.mark.parametrize(("m_tokens", "top_k"), [(8, 8), (16, 8), (32, 8)])
def test_grouped_decode_disabled_and_exact_unaffected_cpu(
    monkeypatch: pytest.MonkeyPatch, m_tokens: int, top_k: int
) -> None:
    """`group_decode_tasks=False` and `OmxXortSwitchGLUAdapter(..., exact=True)` never build decode routes."""
    ev = _run_dispatch_probe(monkeypatch, m_tokens, top_k, group_decode_tasks=False, fused_gu_max_m=256)
    assert ev["route_calls"] == []
    assert ev["grouped_gu"] == []
    assert ev["fused_gu"] == [True]
    assert ev["qmv"] == [{"n_dim": 128, "has_routes": False, "routes_shape": None, "wide_routes": False}]

    import mlx.core as mx
    from fast_shared.xort_io import OmxXortSwitchGLUAdapter

    dim, e_cold = 128, 4
    z = mx.zeros((1, 1, 1), dtype=mx.uint32)
    adapter = OmxXortSwitchGLUAdapter(
        k_dim=dim,
        interm_dim=dim,
        num_experts=e_cold,
        L=12,
        gu_xort_packed=mx.broadcast_to(z, (e_cold, 2 * dim, 1)),
        gu_xort_meta=mx.broadcast_to(z, (e_cold, 2 * dim, 1)),
        dn_xort_packed=mx.broadcast_to(z, (e_cold, dim, 1)),
        dn_xort_meta=mx.broadcast_to(z, (e_cold, dim, 1)),
        group_decode_tasks=True,
    )
    route_invoked = False

    def _boom(*_a: Any, **_kw: Any) -> Any:
        nonlocal route_invoked
        route_invoked = True
        raise AssertionError("exact=True must never invoke decode_routes")

    monkeypatch.setattr(omx, "_metal_active", lambda _mx=None: True)
    monkeypatch.setattr(omx, "validate_xort_g128_tensors", lambda p, m, *, K, L=12: (e_cold, int(p.shape[1]), 1, False))
    monkeypatch.setattr(omx, "_get_decode_routes_kernel", _boom)
    monkeypatch.setattr(omx, "_launch_omx_fused_gu_act_metal", lambda *_a, **_kw: mx.zeros((m_tokens * top_k, dim), dtype=mx.bfloat16))
    monkeypatch.setattr(omx, "_launch_omx_qmv_metal", lambda *_a, **_kw: mx.zeros((m_tokens * top_k, dim), dtype=mx.bfloat16))

    adapter(
        mx.zeros((m_tokens, dim), dtype=mx.bfloat16),
        mx.zeros((m_tokens, top_k), dtype=mx.uint32),
        exact=True,
    )
    assert not route_invoked


@pytest.mark.parametrize(
    ("m_tokens", "top_k", "fgm", "expect_fused_grouped_gu", "expect_unfused_grouped_gu"),
    [
        (8, 8, None, True, False),    # 64 <= default 64 -> fused narrow grouped GU
        (13, 5, None, False, True),   # 65 > default 64 -> unfused wide grouped GU
        (16, 8, None, False, True),   # 128 > default 64 -> unfused wide grouped GU
        (32, 8, None, False, True),   # 256 > default 64 -> unfused wide grouped GU
        (16, 8, 128, True, False),    # 128 <= 128 -> fused wide grouped GU
        (43, 3, 128, False, True),    # 129 > 128 -> unfused wide grouped GU
        (32, 8, 256, True, False),    # 256 <= 256 -> fused wide grouped GU
        (4, 8, 16, False, True),      # 32 > 16 -> unfused narrow grouped GU
    ],
)
def test_fused_gu_max_m_contract_with_wide_routes_cpu(
    monkeypatch: pytest.MonkeyPatch,
    m_tokens: int,
    top_k: int,
    fgm: int | None,
    expect_fused_grouped_gu: bool,
    expect_unfused_grouped_gu: bool,
) -> None:
    """`gate_up` honors `fused_gu_max_m` cleanly for both narrow (`<=64`) and wide (`65..256`) routes."""
    m_tasks = m_tokens * top_k
    is_wide = m_tasks > 64
    ev = _run_dispatch_probe(monkeypatch, m_tokens, top_k, group_decode_tasks=True, fused_gu_max_m=fgm)
    assert len(ev["route_calls"]) == 1
    assert ev["fused_gu"] == []
    if expect_fused_grouped_gu:
        assert len(ev["grouped_gu"]) == 1 and ev["grouped_gu"][0]["wide_routes"] is is_wide
        assert len(ev["qmv"]) == 1 and ev["qmv"][0]["n_dim"] == 128 and ev["qmv"][0]["wide_routes"] is is_wide
    elif expect_unfused_grouped_gu:
        assert ev["grouped_gu"] == []
        assert len(ev["qmv"]) == 2
        assert ev["qmv"][0]["n_dim"] == 256 and ev["qmv"][0]["has_routes"] and ev["qmv"][0]["wide_routes"] is is_wide
        assert ev["qmv"][1]["n_dim"] == 128 and ev["qmv"][1]["has_routes"] and ev["qmv"][1]["wide_routes"] is is_wide


def test_launch_grouped_decode_validates_route_shape_and_cap_cpu() -> None:
    """Reject mismatched route shapes and task counts exceeding narrow/wide limits."""
    import mlx.core as mx

    x = mx.zeros((4, 64), dtype=mx.bfloat16)
    lhs = mx.zeros((65,), dtype=mx.uint32)
    rhs65 = mx.zeros((65,), dtype=mx.uint32)
    rhs257 = mx.zeros((257,), dtype=mx.uint32)
    rhs64 = mx.zeros((64,), dtype=mx.uint32)
    with pytest.raises(ValueError, match="max_tasks=64"):
        omx._launch_grouped_decode(mx, x, lhs, rhs65, mx.zeros((65,), dtype=mx.uint32), None, None, None, 64, 64)
    with pytest.raises(ValueError, match="max_tasks=256"):
        omx._launch_grouped_decode(
            mx, x, mx.zeros((257,), dtype=mx.uint32), rhs257, mx.zeros((257, 2), dtype=mx.uint32),
            None, None, None, 64, 64, wide_routes=True,
        )
    with pytest.raises(ValueError, match="decode_routes shape"):
        omx._launch_grouped_decode(
            mx, x, lhs, rhs65, mx.zeros((65,), dtype=mx.uint32), None, None, None, 64, 64, wide_routes=True,
        )
    with pytest.raises(ValueError, match="decode_routes shape"):
        omx._launch_grouped_decode(
            mx, x, mx.zeros((64,), dtype=mx.uint32), rhs64, mx.zeros((64, 2), dtype=mx.uint32),
            None, None, None, 64, 64, wide_routes=False,
        )


def test_wide_grouped_decode_spill_guard_zero_spill_cpu() -> None:
    """Offline Metal compiler audit of all 49 wide-route (`m_tasks <= 256`) kernels: 0 B spill, 0 const_device."""
    from fast_shared.spill_guard import (
        _CollectorCtx,
        audit_kernel_specs,
        detect_host_metal_info,
        is_metal_compiler_available,
    )

    if not is_metal_compiler_available():
        pytest.skip("Metal.framework CPU compiler unavailable on this host")

    import mlx.core as mx

    info = detect_host_metal_info()
    ctx = _CollectorCtx(Path.cwd(), "fast-shared", "fast_shared.moe_xort_mixed_metal")
    base_ov = {
        "x": "const device bfloat16_t*",
        "packed": "const device uint*",
        "meta": "const device uint*",
        "pal_dev": "const device half*",
        "w_hot": "const device uint*",
        "bias": "const device half*",
        "lhs_indices": "const device uint*",
        "rhs_indices": "const device uint*",
        "routes": "const device uint*",
        "params": "const device uint*",
        "out": "device bfloat16_t*",
    }
    ctx.capture_one(
        "omx_xort_decode_routes_256",
        omx,
        lambda: omx._get_decode_routes_kernel(mx, wide=True),
        hot_path="oMX-XORT wide grouped decode (64 < M_tasks <= 256)",
        min_gpu_generation="apple9",
        buf_overrides={
            "rhs_indices": "const device uint*",
            "params": "const device uint*",
            "routes": "device uint*",
        },
    )
    for has_bias, fused in ((False, False), (False, True), (True, False), (True, True)):
        ctx.capture_one(
            f"omx_xort_gdec_none_b{int(has_bias)}_f{int(fused)}_f16_w256",
            omx,
            lambda hb=has_bias, f=fused: omx._get_grouped_decode_qmv_kernel(mx, hb, f, wide_routes=True),
            hot_path="oMX-XORT wide grouped decode (half)",
            min_gpu_generation="apple9",
            t_metal="half",
            template_defs={"T": "half"},
            buf_overrides={
                **base_ov,
                "x": "const device half*",
                "out": "device half*",
                "bias": "const device bfloat16_t*",
            },
        )
    for act_f16 in ("swiglu", "geglu"):
        for has_bias in (False, True):
            ctx.capture_one(
                f"omx_xort_gdec_{act_f16}_b{int(has_bias)}_f1_f16_w256",
                omx,
                lambda hb=has_bias, a=act_f16: omx._get_grouped_decode_qmv_kernel(
                    mx, hb, True, hot_format="none", has_cold=True, act=a, wide_routes=True
                ),
                hot_path="oMX-XORT wide grouped decode (half swiglu/geglu)",
                min_gpu_generation="apple9",
                t_metal="half",
                template_defs={"T": "half"},
                buf_overrides={
                    **base_ov,
                    "x": "const device half*",
                    "out": "device half*",
                    "bias": "const device bfloat16_t*",
                },
            )
    for hf_g, has_cold_g in (
        ("none", True),
        ("mxfp4", True),
        ("affine_q4_g64", True),
        ("xort3_g128", True),
        ("xort3_g128", False),
    ):
        ov_g = dict(base_ov)
        if hf_g == "mxfp4":
            ov_g["s_hot"] = "const device uchar*"
        elif hf_g == "affine_q4_g64":
            ov_g["s_hot"] = "const device bfloat16_t*"
            ov_g["b_hot"] = "const device bfloat16_t*"
        elif hf_g == "xort3_g128":
            ov_g["s_hot"] = "const device uint*"
            ov_g["pal3_dev"] = "const device half*"
        hc_lbl = "" if has_cold_g else "_hc0"
        for fused_g, act_g in (
            (False, "clamped_swiglu"),
            (True, "clamped_swiglu"),
            (True, "swiglu"),
            (True, "geglu"),
        ):
            for hb_g in (False, True):
                act_lbl = f"_{act_g}" if fused_g else ""
                ctx.capture_one(
                    f"omx_xort_gdec_{hf_g}{hc_lbl}{act_lbl}_b{int(hb_g)}_f{int(fused_g)}_bf16_w256",
                    omx,
                    lambda hf=hf_g, hc=has_cold_g, f=fused_g, a=act_g, hb=hb_g: omx._get_grouped_decode_qmv_kernel(
                        mx,
                        hb,
                        f,
                        hot_format=hf,
                        has_cold=hc,
                        act=a,
                        dtype_tag="bf16" if hf == "affine_q4_g64" else "",
                        wide_routes=True,
                    ),
                    hot_path="oMX-XORT B_tile=4 wide grouped decode",
                    min_gpu_generation="apple9",
                    t_metal="bfloat16_t",
                    template_defs={"T": "bfloat16_t"},
                    buf_overrides=ov_g,
                )

    results = audit_kernel_specs(ctx.specs, max_workers=8, host_info=info)
    assert len(results) == 49
    for r in results:
        assert r.compile_ok and r.status == "ok", f"{r.label}: {r.compile_error}"
        assert r.spill_bytes == 0, f"{r.label} spilled {r.spill_bytes} B on {info.gpu_generation}"
        assert not r.const_device_violation, f"{r.label}: {r.const_device_error}"
        expected_tg = 4096 if "xort3_g128" in r.label else 0
        assert r.tg_sram_bytes == expected_tg, f"{r.label} used {r.tg_sram_bytes} B TG SRAM (expected {expected_tg})"
