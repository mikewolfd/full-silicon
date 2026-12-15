"""Pure-CPU contract & determinism tests for `fs-yzsa` (`stable_ties=True` across all 6 remaining callers).

Runs MLX checks in a child Python process so collecting/running `packages/fast-search/tests/`
in a single pytest session never pollutes `sys.modules` with `mlx` for MLX-free `fast-search` tests.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _require_mlx_spec() -> None:
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("mlx is not installed in standalone fast-search environment")


def _run_mlx_cpu_script(body: str) -> None:
    _require_mlx_spec()
    code = (
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "mx.set_default_device(mx.cpu)\n"
        "mx.random.seed(20261215)\n"
        + textwrap.dedent(body)
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def _extract_hist11_calls(rel_path: str) -> list[tuple[int, bool]]:
    """Return `(lineno, has_stable_ties_true)` for every call to `hist11_fp16bin_topk_f32_metal`."""
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    found: list[tuple[int, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            if name == "hist11_fp16bin_topk_f32_metal":
                st_true = any(
                    kw.arg == "stable_ties"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                found.append((node.lineno, st_true))
    return sorted(found)


def test_yzsa_all_six_remaining_callers_pass_stable_ties_true_cpu() -> None:
    """Verify all 6 non-grammar callers explicitly pass `stable_ties=True` (joining vpack & pq4d)."""
    expected_counts = {
        "packages/fast-shared/src/fast_shared/qsa_indexer_32b.py": 1,
        "packages/fast-shared/src/fast_shared/chunked_head.py": 1,
        "packages/fast-qwen4/src/fast_qwen4/_qsa_indexer_metal.py": 1,
        "packages/fast-qwen4/src/fast_qwen4/qsa.py": 2,
        "packages/fast-gemma4/src/fast_gemma4/playbook_compiler.py": 1,
        # Already-migrated retrieval callers remain stable_ties=True
        "packages/fast-search/src/fast_search/vpack.py": 1,
        "packages/fast-search/src/fast_search/codecs/pq4d.py": 1,
    }
    total_six = 0
    for rel_path, exp_n in expected_counts.items():
        calls = _extract_hist11_calls(rel_path)
        assert len(calls) == exp_n, f"{rel_path}: expected {exp_n} hist11 calls, found {calls}"
        for lineno, is_stable in calls:
            assert is_stable, f"{rel_path}:{lineno} missing explicit stable_ties=True"
        if not rel_path.startswith("packages/fast-search/"):
            total_six += len(calls)
    assert total_six == 6


def test_yzsa_runtime_callers_forward_stable_ties_true_cpu() -> None:
    """Verify live runtime dispatch in QSA, chunked_head, and playbook_compiler forwards `stable_ties=True`."""
    _run_mlx_cpu_script(
        """
        import math
        import os
        import mlx.nn as nn
        from fast_search.backends import metal_topk as mt
        from fast_shared import chunked_head as ch
        from fast_shared.qsa_indexer_32b import QSAIndexer32BCache
        from fast_qwen4 import _qsa_indexer_metal as qim
        from fast_gemma4 import playbook_compiler as pc

        os.environ.pop("FAST_SILICON_CPU_ONLY", None)
        orig_gpu = mt._is_gpu_metal
        orig_fn = mt.hist11_fp16bin_topk_f32_metal
        seen = []

        def _spy(scores, complete=None, *, k=512, force_metal=False, stable_ties=False):
            seen.append((tuple(int(d) for d in scores.shape), int(k), bool(stable_ties)))
            comp = mx.full(scores.shape[:-1], int(scores.shape[-1]), dtype=mx.int32) if complete is None else complete
            return mt._argpartition_topk_fallback(scores, comp, int(k), stable_ties=stable_ties)

        mt._is_gpu_metal = lambda: True
        mt.hist11_fp16bin_topk_f32_metal = _spy
        ch.hist11_fp16bin_topk_f32_metal = _spy
        qim.hist11_fp16bin_topk_f32_metal = _spy
        pc.hist11_fp16bin_topk_f32_metal = _spy
        try:
            # 1. qsa_indexer_32b.select_blocks_prefill
            cache = QSAIndexer32BCache(mode="rb2_112_32b", compress_ratio=4, cal_blocks=16)
            cache.append_blocks((mx.random.normal((32, 128)) * 0.25).astype(mx.bfloat16))
            iq = (mx.random.normal((1, 4, 4, 128)) * 0.25).astype(mx.bfloat16)
            comp = mx.array([4, 8, 16, 32], dtype=mx.int32)
            out_qsa = cache.select_blocks_prefill(iq, comp, block_topk=8)
            mx.eval(out_qsa)
            assert len(seen) == 1 and seen[-1][2] is True

            # 2. _qsa_indexer_metal._select_topk_from_scores (R=64, N=2048 -> triggers hist11)
            sc_qim = mx.zeros((1, 64, 2048), dtype=mx.float32)
            comp_qim = mx.full((1, 64), 2048, dtype=mx.int32)
            out_qim = qim._select_topk_from_scores(sc_qim, comp_qim, 32)
            mx.eval(out_qim)
            assert len(seen) == 2 and seen[-1] == ((1, 64, 2048), 32, True)

            # 3. chunked_head.chunked_dynamic_kl_loss (c=64, V=2048 -> triggers hist11)
            head = nn.Linear(16, 2048, bias=False)
            head.weight = (mx.random.normal((2048, 16)) * 0.25).astype(mx.float32)
            hx = mx.random.normal((64, 16)).astype(mx.float32)
            ht = mx.random.normal((64, 16)).astype(mx.float32)
            zt = head(ht)
            t_lse = mx.logsumexp(zt, axis=-1)
            t_ids = mx.argpartition(zt, kth=-8, axis=-1)[:, -8:].astype(mx.int32)
            t_probs = mx.exp(mx.take_along_axis(zt, t_ids, axis=-1) - t_lse[:, None])
            mx.eval(head.weight, hx, ht, t_lse, t_ids, t_probs)
            loss_ch = ch.chunked_dynamic_kl_loss(head, hx, ht, t_lse, t_ids, t_probs, k_cand=16, chunk_size=64)
            mx.eval(loss_ch)
            assert len(seen) == 3 and seen[-1] == ((64, 2048), 16, True)

            # 4. playbook_compiler.extract_teacher_topk_logits (c=64, V=2048 -> triggers hist11)
            class _MiniZero:
                num_layers = 0
                window_size = 16
                softcap = 30.0
                eps = 1e-6
                act_dtype = mx.float32
                layers = []
                def __init__(self):
                    emb = nn.Embedding(2048, 16)
                    emb.weight = head.weight
                    self.embed_tokens = emb
                    self.lm_head = emb
                    self.embed_scale = mx.array(4.0, dtype=mx.float32)
                    self.norm_w = mx.ones((16,), dtype=mx.float32)
                def _compute_embed_and_pli(self, toks):
                    return self.embed_tokens(toks) * self.embed_scale, None

            full_ids = [int(i % 2048) for i in range(68)]
            _ = pc.extract_teacher_topk_logits(_MiniZero(), full_ids, prompt_len=4, top_k=32, chunk_size=64)
            assert len(seen) == 4 and seen[-1] == ((64, 2048), 32, True)
        finally:
            mt._is_gpu_metal = orig_gpu
            mt.hist11_fp16bin_topk_f32_metal = orig_fn
            ch.hist11_fp16bin_topk_f32_metal = orig_fn
            qim.hist11_fp16bin_topk_f32_metal = orig_fn
            pc.hist11_fp16bin_topk_f32_metal = orig_fn
        """
    )


def test_yzsa_200way_tie_plateau_edge_cases_12_repeated_cpu() -> None:
    """Verify 0/12 cross-run diffs and exact highest-index parity on 200-way ties, N<k, complete<k, -inf/NaN."""
    _run_mlx_cpu_script(
        """
        from fast_search.backends.metal_topk import (
            _argpartition_topk_fallback,
            hist11_fp16bin_topk_f32_metal,
        )

        def _exact_ref(row: np.ndarray, complete: int, k: int) -> tuple[set[int], int]:
            n = int(row.shape[0])
            eff = max(0, min(int(complete), n))
            if eff <= k:
                return set(range(eff)), k - eff
            sub = row[:eff].astype(np.float32, copy=True)
            raw = sub.view(np.uint32)
            is_nan = (raw & 0x7FFFFFFF) > 0x7F800000
            raw[raw == 0x80000000] = 0
            ord32 = np.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000)
            ord32[is_nan] = 0xFFFFFFFF
            order = np.argsort(ord32, kind="stable")
            return {int(i) for i in order[-k:]}, 0

        rng = np.random.default_rng(20261215)
        n_cols, k = 1536, 64
        sc = rng.normal(-5.0, 1.0, size=(8, n_cols)).astype(np.float32)
        comp = np.full((8,), n_cols, dtype=np.int32)

        # Row 0..1: 200-way tie plateau at cutoff k (32 strict + 200 tied at 1.5 -> must pick 32 strict + indices 268..299)
        for r in (0, 1):
            sc[r, :] = -10.0
            sc[r, :32] = np.linspace(5.0, 10.0, 32, dtype=np.float32)
            sc[r, 100:300] = 1.5
        # Row 2: >1024-way overflow tie plateau (1100 tied at 2.0)
        sc[2, :] = -10.0
        sc[2, :16] = 9.0
        sc[2, 200:1300] = 2.0
        # Row 3: complete < k
        comp[3] = 19
        sc[3, 19:] = 1e6
        # Row 4: complete == 0
        comp[4] = 0
        # Row 5: all -inf valid with k < complete < N
        comp[5] = 200
        sc[5, :200] = -np.inf
        sc[5, 200:] = np.inf
        # Row 6: NaN, +inf, -0.0, +0.0, -inf mix
        sc[6, :] = -np.inf
        sc[6, [3, 17, 99]] = np.nan
        sc[6, [10, 20]] = np.inf
        sc[6, 50:300:2] = -0.0
        sc[6, 51:300:2] = 0.0

        sc_mx = mx.array(sc, dtype=mx.float32)
        comp_mx = mx.array(comp, dtype=mx.int32)
        runs = []
        for _ in range(12):
            out = hist11_fp16bin_topk_f32_metal(sc_mx, comp_mx, k=k, stable_ties=True)
            mx.eval(out)
            runs.append(np.sort(np.asarray(out, dtype=np.int32), axis=-1))

        assert all(np.array_equal(runs[0], r) for r in runs[1:])
        fb = _argpartition_topk_fallback(sc_mx, comp_mx, k, stable_ties=True)
        mx.eval(fb)
        assert np.array_equal(runs[0], np.sort(np.asarray(fb, dtype=np.int32), axis=-1))

        for r in range(8):
            ref_set, ref_neg = _exact_ref(sc[r], int(comp[r]), k)
            got_row = runs[0][r]
            assert {int(v) for v in got_row if v >= 0} == ref_set
            assert int(np.sum(got_row < 0)) == ref_neg

        # N < k case
        short = hist11_fp16bin_topk_f32_metal(
            mx.full((2, 12), 1.0, dtype=mx.float32),
            mx.array([20, 5], dtype=mx.int32),
            k=32,
            stable_ties=True,
        )
        mx.eval(short)
        s_np = np.asarray(short, dtype=np.int32)
        assert s_np[0].tolist() == list(range(12)) + [-1] * 20
        assert s_np[1].tolist() == list(range(5)) + [-1] * 27
        """
    )
