"""Pure-CPU tests for `gpt-oss-120b` engine budgeting, `SessionSuffixTree` (`K <= 3`),
shared LSE telemetry (`logit_tile_stats`), and `gpt-oss pack` / `serve` CLI."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import threading
from types import SimpleNamespace
from typing import Any, Sequence
import warnings

import mlx.core as mx
import numpy as np
import pytest

import fast_gpt_oss
from fast_gpt_oss import cli as gpt_oss_cli
from fast_gpt_oss import packager as gpt_oss_packager
from fast_gpt_oss.engine import (
    FastGptOssEngine,
    recommended_max_wave_batch,
    select_gpt_oss_plan,
)
from fast_gpt_oss.model import (
    FastGptOssModel,
    rewind_b1_cache,
    snapshot_b1_swa_slots,
)
from fast_shared.cold_head import logit_tile_stats
from fast_shared.idle_evict import SubprocessIdleEngineManager


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. Weight-Aware `recommended_max_wave_batch` & `select_gpt_oss_plan`
# ---------------------------------------------------------------------------


def test_recommended_max_wave_batch_20b_backward_compat_and_120b_tiers() -> None:
    # 1-arg / 20B (<25 GiB) remains 100% backward compatible.
    assert recommended_max_wave_batch(None) == 64
    assert recommended_max_wave_batch(16 << 30) == 8
    assert recommended_max_wave_batch(24 << 30) == 16
    assert recommended_max_wave_batch(32 << 30) == 32
    assert recommended_max_wave_batch(48 << 30) == 64
    assert recommended_max_wave_batch(48 << 30, weight_bytes=12 << 30) == 64
    assert recommended_max_wave_batch(24 << 30, weight_bytes=12 << 30) == 16

    # 120B class (>= 25 GiB weights): headroom = max(0, 0.75 * mem - weight).
    assert recommended_max_wave_batch(48 << 30, weight_bytes=32 << 30) == 4  # headroom 4.0 GiB
    assert recommended_max_wave_batch(48 << 30, weight_bytes=35 << 30) == 1  # headroom 1.0 < 1.5 GiB
    assert recommended_max_wave_batch(36 << 30, weight_bytes=32 << 30) == 1  # headroom 0.0 < 1.5 GiB
    assert recommended_max_wave_batch(64 << 30, weight_bytes=32 << 30) == 8  # headroom 16 GiB, <= 72 GiB
    assert recommended_max_wave_batch(96 << 30, weight_bytes=32 << 30) == 16  # > 72 GiB
    assert recommended_max_wave_batch(None, weight_bytes=32 << 30) == 4


def test_select_gpt_oss_plan_clamps_120b_batch_with_warning() -> None:
    # 20B on 48 GiB: batch_size=16 passes unclamped with zero warnings.
    with warnings.catch_warnings(record=True) as rec_20b:
        warnings.simplefilter("always")
        plan_20b = select_gpt_oss_plan(
            "batched", 16, 16, memory_bytes=48 << 30, weight_bytes=12 << 30
        )
    assert plan_20b == ("batched", 16)
    assert len(rec_20b) == 0

    # 120B (32 GiB) on 48 GiB: benchmark_outcomes batch_size=16 clamps to B=4 with UserWarning!
    with pytest.warns(UserWarning, match="Clamping wave batch_size from 16 to 4"):
        plan_120b = select_gpt_oss_plan(
            "batched", 16, 16, memory_bytes=48 << 30, weight_bytes=32 << 30
        )
    assert plan_120b == ("batched", 4)

    # Tight 120B (35 GiB) on 48 GiB: clamps to B=1 with UserWarning!
    with pytest.warns(UserWarning, match="Clamping wave batch_size from 8 to 1"):
        plan_tight = select_gpt_oss_plan(
            "auto", 8, 8, memory_bytes=48 << 30, weight_bytes=35 << 30
        )
    assert plan_tight == ("batched", 1)

    # Default auto batch size without explicit batch_size chooses mem_cap cleanly without warning.
    with warnings.catch_warnings(record=True) as rec_auto:
        warnings.simplefilter("always")
        plan_auto = select_gpt_oss_plan(
            "auto", 16, None, memory_bytes=48 << 30, weight_bytes=32 << 30
        )
    assert plan_auto == ("batched", 4)
    assert len(rec_auto) == 0


# ---------------------------------------------------------------------------
# 2. Engine Init: 120B Watermarks, Cache/Prefix Caps, `--uma-ceiling` & Shed
# ---------------------------------------------------------------------------


def _make_stub_checkpoint_dir(tmp_path: Path, name: str, *, num_layers: int = 36, is_omx: bool = True) -> Path:
    mdir = tmp_path / name
    mdir.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "architectures": ["GptOssForCausalLM"],
        "hidden_size": 2880,
        "intermediate_size": 2880,
        "num_hidden_layers": num_layers,
        "num_local_experts": 128 if num_layers >= 32 else 32,
    }
    if is_omx:
        cfg["omx_xort"] = {
            "format": "omx_xort_v1",
            "preset": "uniform-xort",
            "xort_L": 12,
            "hot_format": "none",
            "n_hot_per_layer": [0] * num_layers,
            "source_repo": "mlx-community/gpt-oss-120b-mxfp4-bf16",
        }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (mdir / "model.safetensors").write_bytes(b"")
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    return mdir


def test_engine_init_120b_memory_tuning_watermarks_and_uma_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_gpt_oss.engine as eng_mod

    mdir = _make_stub_checkpoint_dir(tmp_path, "gpt-oss-120b-uniform-xort", num_layers=36, is_omx=True)
    host_48g = 48 << 30
    rec_ws_40g = 40 << 30

    recorded_model_kwargs: list[dict[str, Any]] = []
    recorded_cache_limits: list[int] = []
    recorded_wired_limits: list[int] = []

    class _DummyTokenizer:
        final_channel_seq = (200005, 17196, 200008)
        final_stop_token_ids = frozenset((200002, 199999))
        analysis_stop_token_ids = frozenset((200002, 199999))
        end_token_id = 200007
        call_token_id = 200012
        return_token_id = 200002
        eos_token_id = 199999

        def __init__(self, _path: Path) -> None:
            pass

        def encode(self, _text: str) -> list[int]:
            return [10, 11]

    class _Dummy120BModel:
        def __init__(self, model_dir: Path, **kw: Any) -> None:
            recorded_model_kwargs.append(dict(kw))
            self.model_dir = str(model_dir)
            self.num_layers = 36
            self.num_local_experts = 128
            self.H = 2880
            self.d_ff = 2880
            self.q_dim = 4096
            self.kv_dim = 512
            self.vocab_n = 131072
            self.full_vocab_size = 201088
            self.is_omx_xort = True
            self.omx_xort_meta = {"n_hot_per_layer": [0] * 36, "source_repo": "mlx-community/gpt-oss-120b-mxfp4-bf16"}
            self.config = SimpleNamespace(num_hidden_layers=36, num_local_experts=128)
            self._mmap_embed = object()
            self.weight_bytes = 35 << 30  # 35 GiB -> watermark max(34.56, 36.0) = 36.0 GiB (0.75)

        def close(self) -> None:
            pass

    monkeypatch.setattr(eng_mod, "FastGptOssTokenizer", _DummyTokenizer)
    monkeypatch.setattr(eng_mod, "FastGptOssModel", _Dummy120BModel)
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"memory_size": host_48g, "max_recommended_working_set_size": rec_ws_40g},
    )

    orig_set_cache = mx.set_cache_limit

    def _spy_set_cache(n: int) -> int:
        recorded_cache_limits.append(int(n))
        return orig_set_cache(n)

    monkeypatch.setattr(mx, "set_cache_limit", _spy_set_cache)

    def _spy_set_wired(n: int) -> int:
        recorded_wired_limits.append(int(n))
        return 0

    monkeypatch.setattr(mx, "set_wired_limit", _spy_set_wired, raising=False)
    monkeypatch.delenv("FAST_GPT_OSS_UMA_CEILING", raising=False)
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    # 1. Invalid uma_ceiling values fail closed BEFORE touching model load.
    for bad_val in (0.85, 0.40, 0.499, 0.781, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="uma_ceiling"):
            FastGptOssEngine(model_dir=mdir, warmup=False, uma_ceiling=bad_val)  # type: ignore[arg-type]

    # 2. Valid explicit uma_ceiling=0.78 + 120B memory tuning.
    eng = FastGptOssEngine(
        model_dir=mdir,
        warmup=False,
        uma_ceiling=0.78,
        mmap_embed_tokens="on",
        allow_quantized_router=False,
        kv_mode="q4_quarot",
    )
    try:
        assert recorded_model_kwargs[-1]["mmap_embed_tokens"] is True
        assert recorded_model_kwargs[-1]["allow_quantized_router"] is False
        assert eng.kv_mode == "q4_quarot"
        assert eng.model_name == "gpt-oss-120b-uniform-xort"
        assert eng._effective_cache_limit_bytes == (128 << 20)
        assert (128 << 20) in recorded_cache_limits
        assert eng._memory_governor.shed_cooldown_sec == pytest.approx(5.0)
        assert eng.prefix_tree is not None
        assert eng.prefix_tree.byte_budget <= (256 << 20)
        # Weight-aware wave-GC watermark: min(0.76*48G=36.48G, max(0.72*48G=34.56G, 35G+1G=36.0G)) = 36.0G -> 0.75
        assert eng._wave_reclaimer.uma_pressure_fraction == pytest.approx(36.0 / 48.0, abs=1e-6)
        assert eng.default_max_b_slots == 1  # 35 GiB on 48 GiB -> headroom 1.0 < 1.5 GiB -> B=1
        assert eng._suffix_speculative is True
        expected_wired = min(int(0.78 * host_48g), rec_ws_40g)
        assert expected_wired in recorded_wired_limits

        # Suffix cache reset on clear_suffix_cache and _on_memory_shed.
        eng._session_suffix_tree.begin_request([1, 2, 3, 4, 5])
        assert eng._session_suffix_tree.total_tokens_streamed == 5
        eng._on_memory_shed()
        assert eng._session_suffix_tree.total_tokens_streamed == 0
    finally:
        eng.close()

    # 3. FAST_GPT_OSS_UMA_CEILING env fallback + warning when FAST_WORKER_SAFE_WIRED_LIMIT_BYTES is lower.
    monkeypatch.setenv("FAST_GPT_OSS_UMA_CEILING", "0.77")
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(34 << 30))
    with pytest.warns(UserWarning, match="FAST_WORKER_SAFE_WIRED_LIMIT_BYTES"):
        eng_env = FastGptOssEngine(model_dir=mdir, warmup=False)
    try:
        assert eng_env.uma_ceiling == pytest.approx(0.77)
        # Effective wired limit still respects the lower worker safety cap!
        assert eng_env._memory_lifecycle.applied_wired_limit_bytes == (34 << 30)
    finally:
        eng_env.close()

    # 4. Verify 36 GiB weights clamp watermark at 0.76 * host, and 32 GiB weights floor at 0.72 * host.
    monkeypatch.delenv("FAST_GPT_OSS_UMA_CEILING", raising=False)
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    for w_gib, exp_frac, exp_b in ((32, 0.72, 4), (36, 0.76, 1)):
        class _SizedModel(_Dummy120BModel):
            def __init__(self, model_dir: Path, **kw: Any) -> None:
                super().__init__(model_dir, **kw)
                self.weight_bytes = w_gib << 30

        monkeypatch.setattr(eng_mod, "FastGptOssModel", _SizedModel)
        eng_s = FastGptOssEngine(model_dir=mdir, warmup=False)
        try:
            assert eng_s._wave_reclaimer.uma_pressure_fraction == pytest.approx(exp_frac, abs=1e-4)
            assert eng_s.default_max_b_slots == exp_b
        finally:
            eng_s.close()


# ---------------------------------------------------------------------------
# 3. `SessionSuffixTree` (`K <= 3`) Bit-Exact Parity + SWA Wrap + Grammar + Q4 KV
# ---------------------------------------------------------------------------


class _DeterministicStatefulGptOssModel:
    """Pure-CPU stateful model using REAL `snapshot_b1_swa_slots` + `rewind_b1_cache` (FP16 & `q4_quarot`).

    Next-token logits depend deterministically on the actual SWA-128 & Full-Attention KV contents
    at every position so ANY corrupted SWA ring wrap, stale full-KV slot, or missing rewind
    causes an immediate logit & token mismatch vs `speculative=False`!
    """

    def __init__(
        self,
        *,
        vocab_n: int = 128,
        target_seq: Sequence[int] = (),
        swa: int = 128,
        n_kv: int = 2,
        hd: int = 64,
        eos_id: int = 1,
    ) -> None:
        self.vocab_n = int(vocab_n)
        self.full_vocab_size = int(vocab_n)
        self.new_to_old = np.arange(self.vocab_n, dtype=np.int32)
        self.old_to_new = np.arange(self.vocab_n, dtype=np.int32)
        self.swa = int(swa)
        self.n_kv = int(n_kv)
        self.hd = int(hd)
        self.H = int(hd)
        self.layer_types = ["sliding_attention", "full_attention"]
        self._cold_lm_head = None
        self._last_hf_2d = None
        self._target_seq = [int(t) for t in target_seq]
        self._eos_id = int(eos_id)
        self.forward_calls: list[int] = []
        self.rewind_calls: list[tuple[int, bool]] = []
        self.make_cache_kv_modes: list[str] = []

    def make_b1_cache(self, max_full_len: int, *, kv_mode: str = "auto") -> list[dict[str, Any]]:
        self.make_cache_kv_modes.append(str(kv_mode))
        eff_kv = "q4_quarot" if str(kv_mode).lower() in ("q4_quarot", "q4") else "fp16"
        c: list[dict[str, Any]] = []
        # Layer 0: real SWA-128 circular ring buffer
        c.append(
            {
                "k": mx.zeros((1, self.n_kv, self.swa, self.hd), dtype=mx.float16),
                "v": mx.zeros((1, self.n_kv, self.swa, self.hd), dtype=mx.float16),
                "pos": 0,
                "idx": 0,
                "cap": self.swa,
                "is_full": False,
                "kv_mode": "fp16",
            }
        )
        # Layer 1: real FP16 or real `QuantizedKVCache` (`q4_quarot` + Sink8 + Hot32)
        if eff_kv == "q4_quarot":
            from fast_shared.kv_quant import QuantizedKVCache, get_hadamard_bank

            qc = QuantizedKVCache(
                bits=4,
                group_size=64,
                use_quarot=True,
                bf16_window=True,
                n_sinks=8,
                n_hot=32,
            )
            c.append(
                {
                    "k": None,
                    "v": None,
                    "qcache": qc,
                    "quarot_bank": get_hadamard_bank(self.hd),
                    "pos": 0,
                    "idx": 0,
                    "cap": max(1, int(max_full_len)),
                    "is_full": True,
                    "kv_mode": "q4_quarot",
                }
            )
        else:
            cap = max(1, int(max_full_len))
            c.append(
                {
                    "k": mx.zeros((1, self.n_kv, cap, self.hd), dtype=mx.float16),
                    "v": mx.zeros((1, self.n_kv, cap, self.hd), dtype=mx.float16),
                    "pos": 0,
                    "idx": 0,
                    "cap": cap,
                    "is_full": True,
                    "kv_mode": "fp16",
                }
            )
        return c

    def snapshot_b1_swa_slots(self, cache: Sequence[dict[str, Any]], k_spec: int = 0) -> dict[int, dict[str, Any]]:
        return snapshot_b1_swa_slots(cache, k_spec=k_spec)

    def rewind_b1_cache(
        self,
        cache: Sequence[dict[str, Any]],
        new_pos: int,
        swa_backup: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.rewind_calls.append((int(new_pos), swa_backup is not None))
        rewind_b1_cache(cache, new_pos, swa_backup=swa_backup)

    def _encode_tok_kv(self, tid: int, pos: int) -> tuple[mx.array, mx.array]:
        # Distinct deterministic (k, v) vector per (tid, pos) in FP16 so ring corruption is immediately visible.
        k_vec = np.zeros((1, self.n_kv, 1, self.hd), dtype=np.float16)
        v_vec = np.zeros((1, self.n_kv, 1, self.hd), dtype=np.float16)
        k_vec[0, :, 0, 0] = np.float16((int(tid) % 97) * 0.25 + 0.5)
        k_vec[0, :, 0, 1] = np.float16((int(pos) % 61) * 0.125 + 0.25)
        v_vec[0, :, 0, 0] = np.float16((int(tid) % 89) * 0.25 + 0.5)
        v_vec[0, :, 0, 1] = np.float16((int(pos) % 53) * 0.125 + 0.25)
        return mx.array(k_vec, dtype=mx.float16), mx.array(v_vec, dtype=mx.float16)

    def _logits_for_step(self, cache: list[dict[str, Any]], step_pos: int, tok_in: int) -> np.ndarray:
        # Read ACTUAL chronological SWA-128 ring contents and full-cache offset to prove KV exactness!
        lc_swa = cache[0]
        lc_full = cache[1]
        assert int(lc_swa["pos"]) == step_pos + 1
        assert int(lc_full["pos"]) == step_pos + 1
        valid = min(int(lc_swa["pos"]), int(lc_swa["cap"]))
        ring_idx = mx.arange(lc_swa["idx"] - valid, lc_swa["idx"], dtype=mx.int32) % lc_swa["cap"]
        k_chrono = np.asarray(mx.take(lc_swa["k"], ring_idx, axis=2).astype(mx.float32))
        # Exact chronological checksum of SWA window
        swa_sig = float(np.sum(k_chrono[0, 0, :, 0]) + 0.5 * np.sum(k_chrono[0, 0, :, 1]))

        # Base logits depend on swa_sig so any wrong ring state changes logits immediately!
        logits = np.full((self.vocab_n,), -6.0, dtype=np.float32)
        base_idx = int(round(abs(swa_sig) * 10.0)) % self.vocab_n
        logits[base_idx] = -1.0
        # Deterministic target token determined by position (anchored to target_seq when in range)
        if 0 <= step_pos < len(self._target_seq):
            win_tok = self._target_seq[step_pos]
        else:
            win_tok = (tok_in + step_pos + 3) % (self.vocab_n - 4) + 4
        # Make winner depend smoothly on swa_sig integrity (exact same swa_sig -> exact same logits!)
        logits[win_tok] = 8.0 + float(swa_sig * 1e-4)
        logits[(win_tok + 1) % self.vocab_n] = 3.5 + float(swa_sig * 1e-4)
        logits[(win_tok + 2) % self.vocab_n] = 1.25
        return logits

    def forward_b1(
        self,
        tokens: mx.array,
        cache: list[dict[str, Any]],
        last_only: bool = True,
    ) -> mx.array:
        toks = [int(t) for t in np.asarray(tokens).reshape(-1).tolist()]
        self.forward_calls.append(len(toks))
        rows: list[np.ndarray] = []
        for tid in toks:
            cur_pos = int(cache[0]["pos"])
            k_one, v_one = self._encode_tok_kv(tid, cur_pos)
            # Update SWA ring (Layer 0)
            lc0 = cache[0]
            slot = int(lc0["idx"]) % int(lc0["cap"])
            lc0["k"][:, :, slot : slot + 1, :] = k_one
            lc0["v"][:, :, slot : slot + 1, :] = v_one
            lc0["pos"] = cur_pos + 1
            lc0["idx"] = int(lc0["idx"]) + 1
            # Update Full Attn (Layer 1: FP16 or QuantizedKVCache)
            lc1 = cache[1]
            if lc1.get("qcache") is not None:
                qc = lc1["qcache"]
                bank = lc1.get("quarot_bank")
                k_in = bank.transform(k_one) if bank is not None else k_one
                v_in = bank.transform(v_one) if bank is not None else v_one
                qc.write(k_in, v_in)
                lc1["pos"] = int(qc.offset)
            else:
                lc1["k"][:, :, cur_pos : cur_pos + 1, :] = k_one
                lc1["v"][:, :, cur_pos : cur_pos + 1, :] = v_one
                lc1["pos"] = cur_pos + 1
            rows.append(self._logits_for_step(cache, cur_pos, tid))
        if last_only:
            return mx.array(rows[-1][None, None, :], dtype=mx.float32)
        return mx.array(np.stack(rows, axis=0)[None, :, :], dtype=mx.float32)

    # Minimal batched methods for B > 1 tests
    def alloc_batch_cache(self, sp: Any, *, B: int, suf_max: int, max_dec: int) -> dict[str, Any]:
        del sp, suf_max, max_dec
        return {"B": B, "pos": 0, "layers": []}

    def prefill_batch_suffixes(self, suf_lists: list[list[int]], bc: dict[str, Any], **kw: Any) -> mx.array:
        del kw
        bc["pos"] = max(len(s) for s in suf_lists)
        rows = []
        for bi, s in enumerate(suf_lists):
            lg = np.full((self.vocab_n,), -5.0, dtype=np.float32)
            win = (s[-1] + bi + 5) % (self.vocab_n - 4) + 4
            lg[win] = 7.0
            lg[(win + 1) % self.vocab_n] = 3.0
            rows.append(lg)
        return mx.array(np.stack(rows, axis=0), dtype=mx.float32)

    def decode_step_batch(
        self, tok_mx: mx.array, bc: dict[str, Any], *, samp_indices: Any = None, **kw: Any
    ) -> mx.array:
        del kw
        bc["pos"] = int(bc.get("pos", 0)) + 1
        toks = [int(t) for t in np.asarray(tok_mx).reshape(-1).tolist()]
        idxs = (
            [int(i) for i in np.asarray(samp_indices).reshape(-1).tolist()]
            if samp_indices is not None
            else list(range(len(toks)))
        )
        rows = []
        for r in idxs:
            lg = np.full((self.vocab_n,), -5.0, dtype=np.float32)
            win = (toks[r] + bc["pos"] + 2) % (self.vocab_n - 4) + 4
            lg[win] = 6.5
            lg[(win + 1) % self.vocab_n] = 2.5
            rows.append(lg)
        return mx.array(np.stack(rows, axis=0), dtype=mx.float32)

    def compact_batch_cache(self, bc: dict[str, Any], keep_local: list[int]) -> None:
        bc["B"] = len(keep_local)

    def extract_b1_cache(self, bc: dict[str, Any], slot: int, *, max_rem: int) -> list[dict[str, Any]]:
        del slot
        c = self.make_b1_cache(int(bc.get("pos", 0)) + max_rem + 8, kv_mode="fp16")
        return c


def _make_bare_engine(
    model: Any,
    *,
    prompt_ids: list[int],
    eos_id: int = 1,
    kv_mode: str = "auto",
    suffix_speculative: bool = True,
) -> FastGptOssEngine:
    eng = FastGptOssEngine.__new__(FastGptOssEngine)
    eng.model = model
    eng.kv_mode = kv_mode
    eng._suffix_speculative = suffix_speculative
    eng._suffix_speculative_cfg = suffix_speculative
    eng._session_suffix_tree = None  # exercises lazy _ensure_suffix_tree()
    eng.prefix_tree = None
    eng.prefix_disk_store = None
    eng._grammar_cache = {}  # type: ignore[assignment]
    eng._lock = threading.RLock()
    eng.default_mode = "auto"
    eng.default_reasoning_effort = "skip"
    eng._dummy_pad_id = 0
    eng._trans_ids = ()
    eng._final_channel_seq = ()
    eng._host_memory_bytes = 48 << 30
    eng._model_weight_bytes = 32 << 30
    eng._effective_cache_limit_bytes = 128 << 20
    eng._memory_governor = None
    eng._wave_reclaimer = None
    eng._maybe_reclaim_wave_memory = lambda **kw: False  # type: ignore[method-assign]
    eng.tokenizer = SimpleNamespace(
        eos_token_id=eos_id,
        end_token_id=eos_id,
        call_token_id=2,
        return_token_id=eos_id,
        analysis_stop_token_ids=frozenset((eos_id,)),
        final_stop_token_ids=frozenset((eos_id,)),
        final_channel_seq=(),
        encode=lambda s: list(prompt_ids),
        decode=lambda ids, skip_special_tokens=False: " ".join(str(int(t)) for t in ids),
    )
    eng.encode_prompts = lambda prompts, **kw: [list(prompt_ids) for _ in prompts]  # type: ignore[method-assign]
    eng._get_or_compute_prefix = lambda ids, **kw: ({"L_sys": 0}, 0.0, False)  # type: ignore[method-assign]
    return eng


def _sha256_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()


@pytest.mark.parametrize("kv_mode", ["fp16", "q4_quarot"])
def test_suffix_speculative_bit_exact_swa_wrap_partial_reject_and_q4_kv(kv_mode: str) -> None:
    """Verify 100% SHA-256 bit-exact greedy parity at `pos > 128` SWA ring wrap with partial rejections
    on BOTH FP16 and `q4_quarot` Full-Attention KV caches."""
    # Prompt length 140 > swa=128 containing repeated 6-token motif [10,11,12,13,14,15]
    motif = [10, 11, 12, 13, 14, 15]
    prompt_ids = [20 + (i % 7) for i in range(110)] + motif * 5  # len = 140 > 128
    assert len(prompt_ids) == 140

    # Target sequence starting at step_pos=139 (last prompt token predicts target[139]):
    # Mix full 3-token draft hits AND partial rejections (matches 1 of 3, mismatches 2nd) + EOS!
    target_gen = [
        10, 11, 12, 13, 14, 15,  # full suffix matches
        10, 11, 99,              # partial match then mismatch (forces rewind_b1_cache at pos > 145!)
        10, 11, 12, 13, 88,      # partial match then mismatch
        10, 11, 12, 13, 14, 15,  # full matches again
        1,                       # EOS stop
    ]
    target_seq = [0] * (len(prompt_ids) - 1) + target_gen

    m_base = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    m_spec = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_base = _make_bare_engine(m_base, prompt_ids=prompt_ids, kv_mode=kv_mode)
    eng_spec = _make_bare_engine(m_spec, prompt_ids=prompt_ids, kv_mode=kv_mode)

    res_base = eng_base.generate_batch(["p"], max_tokens=32, mode="b1", speculative=False)
    res_spec = eng_spec.generate_batch(["p"], max_tokens=32, mode="b1", speculative=True)

    # 1. 100% bit-exact SHA-256 parity!
    assert res_spec.items[0].token_ids == res_base.items[0].token_ids
    assert _sha256_ids(res_spec.items[0].token_ids) == _sha256_ids(res_base.items[0].token_ids)
    assert res_spec.items[0].finish_reason == res_base.items[0].finish_reason == "stop"

    # 2. kv_mode forwarded into make_b1_cache!
    assert m_spec.make_cache_kv_modes == [kv_mode]

    # 3. Suffix drafter actively proposed & accepted K <= 3 (L_q <= 4) AND rewound SWA ring with backup!
    assert res_spec.stats["suffix_draft_steps"] > 0
    assert res_spec.stats["suffix_draft_attempts"] > 0
    assert res_spec.stats["suffix_draft_accepted"] > 0
    assert res_base.stats["suffix_draft_steps"] == 0
    assert all(l_q <= 4 for l_q in m_spec.forward_calls[1:])  # post-prefill strictly L_q <= 4!
    assert any(has_bk for _, has_bk in m_spec.rewind_calls)
    # Fewer forward passes than autoregressive baseline!
    assert len(m_spec.forward_calls) < len(m_base.forward_calls)


def test_suffix_speculative_grammar_constrained_rollback_and_no_ff_splicing() -> None:
    """Verify bit-exact parity under grammar constraints, `rollback_matcher_exact` usage during drafting,
    and zero suffix drafting spliced onto `compute_ff_tokens()` runs (Row 216 / fs-6aj0)."""

    class _RollbackGrammarMatcher:
        """Minimal rollback-capable grammar matcher with a forced-token (`ff`) transition + rollback spy."""

        def __init__(self, allowed_seq: list[int], ff_after_idx: int, ff_toks: list[int], eos_id: int) -> None:
            self._seq = list(allowed_seq)
            self._ff_after_idx = int(ff_after_idx)
            self._ff_toks = list(ff_toks)
            self._eos = int(eos_id)
            self._hist: list[int] = []
            self.rollback_calls: int = 0
            self.deep_copy_calls: int = 0

        def is_stopped(self) -> bool:
            return len(self._hist) > 0 and self._hist[-1] == self._eos

        def _legal_set(self) -> set[int]:
            pos = len(self._hist)
            if pos >= len(self._seq):
                return {self._eos}
            # Allow true token plus a distractor token so drafting exercises valid/invalid branches.
            return {self._seq[pos], 77}

        def validate_tokens(self, toks: Sequence[int]) -> bool:
            if not toks:
                return True
            t = int(toks[0])
            return t in self._legal_set()

        def consume_token(self, tok: int) -> bool:
            if not self.validate_tokens([tok]):
                return False
            self._hist.append(int(tok))
            return True

        def consume_tokens(self, toks: Sequence[int]) -> bool:
            for t in toks:
                self._hist.append(int(t))
            return True

        def try_consume_tokens(self, toks: Sequence[int]) -> int:
            n = 0
            for t in toks:
                if not self.validate_tokens([t]):
                    break
                self._hist.append(int(t))
                n += 1
            return n

        def rollback(self, count: int) -> bool:
            self.rollback_calls += 1
            n = int(count)
            if n < 0 or n > len(self._hist):
                return False
            if n > 0:
                del self._hist[-n:]
            return True

        def compute_ff_tokens(self) -> list[int]:
            if len(self._hist) == self._ff_after_idx:
                return list(self._ff_toks)
            return []

        def deep_copy(self) -> "_RollbackGrammarMatcher":
            self.deep_copy_calls += 1
            c = _RollbackGrammarMatcher(self._seq, self._ff_after_idx, self._ff_toks, self._eos)
            c._hist = list(self._hist)
            return c

    class _MockGrammar:
        def __init__(self, seq: list[int], ff_after: int, ff_toks: list[int], eos_id: int) -> None:
            self.new_to_old = np.arange(128, dtype=np.int32)
            self.upfront_ff: list[int] = []
            self.schema_obj = None
            self._seq = seq
            self._ff_after = ff_after
            self._ff_toks = ff_toks
            self._eos_id = eos_id
            self.last_matcher: _RollbackGrammarMatcher | None = None

        def new_matcher(self) -> _RollbackGrammarMatcher:
            self.last_matcher = _RollbackGrammarMatcher(
                self._seq, self._ff_after, self._ff_toks, self._eos_id
            )
            return self.last_matcher

        def pick_valid_token(
            self,
            matcher: _RollbackGrammarMatcher,
            logits_fn: Any,
            top1_new: int,
            **_kw: Any,
        ) -> tuple[int, bool]:
            cand = int(self.new_to_old[top1_new])
            if matcher.validate_tokens([cand]):
                return cand, False
            logits = logits_fn()
            legal = sorted(matcher._legal_set())
            best = max(legal, key=lambda t: float(logits[t]))
            return int(best), True

        def validate_token_sequence(self, full_ids: Sequence[int]) -> bool:
            return list(full_ids) == self._seq

    # Prompt contains repeated grammar motif [30, 31, 32, 33, 34, 35]
    motif = [30, 31, 32, 33, 34, 35]
    prompt_ids = [10, 11, 12, 13] + motif * 3
    # Sequence: 30, 31, 32, 33 -> FF injects [40, 41] -> 30, 31, 32, 33, 34, 35, EOS(1)
    grammar_seq = [30, 31, 32, 33, 40, 41, 30, 31, 32, 33, 34, 35, 1]
    # Note: model emits token at pos `len(prompt_ids)-1` -> 30, then after 30 -> 31, ...,
    # after 33 + FF[40,41] (3 tokens fed at once!) -> next pos predicts 30, etc.
    target_seq = [0] * (len(prompt_ids) - 1) + grammar_seq

    m_base = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    m_spec = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_base = _make_bare_engine(m_base, prompt_ids=prompt_ids)
    eng_spec = _make_bare_engine(m_spec, prompt_ids=prompt_ids)

    g_base = _MockGrammar(grammar_seq, ff_after=4, ff_toks=[40, 41], eos_id=1)
    g_spec = _MockGrammar(grammar_seq, ff_after=4, ff_toks=[40, 41], eos_id=1)

    r_base = eng_base.generate_batch(["g"], json_schema=g_base, max_tokens=24, mode="b1", speculative=False)
    r_spec = eng_spec.generate_batch(["g"], json_schema=g_spec, max_tokens=24, mode="b1", speculative=True)

    assert r_spec.items[0].token_ids == r_base.items[0].token_ids == grammar_seq
    assert r_spec.stats["suffix_draft_steps"] > 0
    assert r_spec.stats["suffix_draft_accepted"] > 0
    assert r_spec.stats["ff_tokens"] == r_base.stats["ff_tokens"] == 2
    assert g_spec.last_matcher is not None
    # Zero-clone rollback path exercised cleanly without deep_copy!
    assert g_spec.last_matcher.rollback_calls > 0
    assert g_spec.last_matcher.deep_copy_calls == 0


def test_suffix_speculative_k0_adaptive_bypass_on_novel_prose() -> None:
    """On cold novel prose with no repeating n-grams, `SessionSuffixTree` falls back cleanly to `K=0`."""
    prompt_ids = list(range(10, 30))  # 20 unique tokens
    novel_gen = list(range(30, 50)) + [1]  # all novel, zero matches in prompt
    target_seq = [0] * (len(prompt_ids) - 1) + novel_gen

    m_base = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    m_spec = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_base = _make_bare_engine(m_base, prompt_ids=prompt_ids)
    eng_spec = _make_bare_engine(m_spec, prompt_ids=prompt_ids)

    r_base = eng_base.generate_batch(["novel"], max_tokens=30, mode="b1", speculative=False)
    r_spec = eng_spec.generate_batch(["novel"], max_tokens=30, mode="b1", speculative=True)

    assert r_spec.items[0].token_ids == r_base.items[0].token_ids == novel_gen
    assert r_spec.stats["suffix_draft_steps"] == 0
    assert r_spec.stats["suffix_draft_attempts"] == 0
    assert eng_spec._session_suffix_tree is not None
    assert eng_spec._session_suffix_tree.stats()["k0_fallbacks"] > 0


def test_suffix_speculative_disabled_for_batch_temp_telemetry_and_compatible_with_ignore_eos() -> None:
    motif = [10, 11, 12, 13, 14, 15]
    prompt_ids = motif * 4
    target_gen = motif * 3 + [1]
    target_seq = [0] * (len(prompt_ids) - 1) + target_gen

    # 1. Disabled at B > 1
    m_b2 = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_b2 = _make_bare_engine(m_b2, prompt_ids=prompt_ids)
    r_b2 = eng_b2.generate_batch(["a", "b"], max_tokens=10, mode="batched", batch_size=2, speculative=True)
    assert r_b2.stats["suffix_draft_steps"] == 0
    assert r_b2.stats["suffix_draft_attempts"] == 0

    # 2. Disabled at temperature > 0
    m_t = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_t = _make_bare_engine(m_t, prompt_ids=prompt_ids)
    r_t = eng_t.generate_batch(["a"], max_tokens=10, mode="b1", temperature=0.7, speculative=True)
    assert r_t.stats["suffix_draft_steps"] == 0

    # 3. Disabled when collect_telemetry=True or collect_valid_lse=True
    for tel_kw in ({"collect_telemetry": True}, {"collect_valid_lse": True}):
        m_tel = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
        eng_tel = _make_bare_engine(m_tel, prompt_ids=prompt_ids)
        r_tel = eng_tel.generate_batch(["a"], max_tokens=10, mode="b1", speculative=True, **tel_kw)
        assert r_tel.stats["suffix_draft_steps"] == 0

    # 4. ignore_eos=True compatibility: repetitive EOS model reaches exact max_tokens with bit-exact parity!
    eos_seq = [0] * (len(prompt_ids) - 1) + [1] * 24
    m_ig_base = _DeterministicStatefulGptOssModel(target_seq=eos_seq, eos_id=1)
    m_ig_spec = _DeterministicStatefulGptOssModel(target_seq=eos_seq, eos_id=1)
    eng_ig_base = _make_bare_engine(m_ig_base, prompt_ids=prompt_ids)
    eng_ig_spec = _make_bare_engine(m_ig_spec, prompt_ids=prompt_ids)

    r_ig_base = eng_ig_base.generate_batch(["a"], max_tokens=16, mode="b1", speculative=False, ignore_eos=True)
    r_ig_spec = eng_ig_spec.generate_batch(["a"], max_tokens=16, mode="b1", speculative=True, ignore_eos=True)
    assert r_ig_spec.items[0].token_ids == r_ig_base.items[0].token_ids == [1] * 16
    assert r_ig_spec.items[0].finish_reason == "length"
    assert r_ig_spec.stats["suffix_draft_steps"] > 0


# ---------------------------------------------------------------------------
# 4. Shared LSE Telemetry via `fast_shared.cold_head.logit_tile_stats`
# ---------------------------------------------------------------------------


def test_shared_lse_telemetry_b1_batched_and_grammar_valid_lse() -> None:
    prompt_ids = [10, 11, 12, 13]
    target_gen = [20, 21, 22, 23, 24, 1]
    target_seq = [0] * (len(prompt_ids) - 1) + target_gen

    # 1. Default disabled -> telemetry is None (zero overhead).
    m_off = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_off = _make_bare_engine(m_off, prompt_ids=prompt_ids)
    r_off = eng_off.generate_batch(["a"], max_tokens=8, mode="b1", speculative=False)
    assert r_off.items[0].telemetry is None

    # 2. B=1 collect_telemetry=True -> exact finite margin/entropy/lse/valid_lse matching logit_tile_stats.
    m_on = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_on = _make_bare_engine(m_on, prompt_ids=prompt_ids)
    r_on = eng_on.generate_batch(["a"], max_tokens=8, mode="b1", collect_telemetry=True)
    tel = r_on.items[0].telemetry
    assert isinstance(tel, dict)
    assert tel["n_steps"] == len(target_gen)
    assert len(tel["step_margins"]) == len(target_gen)
    assert len(tel["step_entropies"]) == len(target_gen)
    assert len(tel["step_valid_lse"]) == len(target_gen)
    assert math.isfinite(tel["min_window_margin"])
    assert math.isfinite(tel["mean_entropy"])
    assert tel["mean_entropy"] >= 0.0
    # Margin in _DeterministicStatefulGptOssModel is 8.0 - 3.5 = 4.5 at every step!
    assert tel["min_window_margin"] == pytest.approx(4.5, abs=1e-4)

    # Cross-check step 0 directly against fast_shared.cold_head.logit_tile_stats
    c_chk = m_on.make_b1_cache(64)
    lg0 = m_on.forward_b1(mx.array([prompt_ids], dtype=mx.int32), c_chk, last_only=True)[0, 0]
    _, ref_s5 = logit_tile_stats(lg0, 0, True, None)
    mx.eval(ref_s5)
    ref_vals = [float(v) for v in ref_s5.tolist()]
    assert tel["step_margins"][0] == pytest.approx(ref_vals[0] - ref_vals[1], abs=1e-5)
    assert tel["step_lse"][0] == pytest.approx(ref_vals[2], abs=1e-5)
    assert tel["step_entropies"][0] == pytest.approx(ref_vals[3], abs=1e-5)
    assert tel["step_valid_lse"][0] == pytest.approx(ref_vals[4], abs=1e-5)

    # 3. Batched B=2 collect_telemetry=True produces independent finite telemetry per item.
    m_b2 = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_b2 = _make_bare_engine(m_b2, prompt_ids=prompt_ids)
    r_b2 = eng_b2.generate_batch(["a", "b"], max_tokens=6, mode="batched", batch_size=2, collect_telemetry=True)
    for it in r_b2.items:
        assert isinstance(it.telemetry, dict)
        assert it.telemetry["n_steps"] == 6
        assert math.isfinite(it.telemetry["min_window_margin"])
        assert math.isfinite(it.telemetry["mean_entropy"])

    # 4. Grammar + collect_valid_lse=True -> valid_lse strictly < lse_all when mask restricts tokens!
    class _RestrictedMatcher:
        def __init__(self) -> None:
            self.n = 0

        def is_stopped(self) -> bool:
            return self.n >= 2

        def validate_tokens(self, toks: Sequence[int]) -> bool:
            # Restrict legal tokens to a tiny 2-token subset (excluding some high-logit tokens)
            return int(toks[0]) in (20, 21)

        def consume_token(self, tok: int) -> bool:
            self.n += 1
            return True

        def compute_ff_tokens(self) -> list[int]:
            return []

    class _RestrictedGrammar:
        new_to_old = np.arange(128, dtype=np.int32)
        upfront_ff: list[int] = []
        schema_obj = None

        def new_matcher(self) -> _RestrictedMatcher:
            return _RestrictedMatcher()

        def active_valid_mask(self, matcher: _RestrictedMatcher) -> np.ndarray:
            mask = np.zeros(128, dtype=np.bool_)
            mask[20] = True
            mask[21] = True
            return mask

        def pick_valid_token(self, matcher: Any, logits_fn: Any, top1_new: int, **_kw: Any) -> tuple[int, bool]:
            if matcher.validate_tokens([top1_new]):
                return int(top1_new), False
            return 20, True

        def validate_token_sequence(self, _ids: Sequence[int]) -> bool:
            return True

    m_vl = _DeterministicStatefulGptOssModel(target_seq=target_seq, eos_id=1)
    eng_vl = _make_bare_engine(m_vl, prompt_ids=prompt_ids)
    r_vl = eng_vl.generate_batch(
        ["a"],
        json_schema=_RestrictedGrammar(),
        max_tokens=4,
        mode="b1",
        collect_valid_lse=True,
    )
    tel_vl = r_vl.items[0].telemetry
    assert isinstance(tel_vl, dict)
    assert tel_vl["n_steps"] == 2
    for v_lse, all_lse in zip(tel_vl["step_valid_lse"], tel_vl["step_lse"]):
        assert math.isfinite(v_lse) and math.isfinite(all_lse)
        assert v_lse < all_lse


# ---------------------------------------------------------------------------
# 5. CLI: `gpt-oss pack`, Common 120B Args, `serve` Default & Lazy Exports
# ---------------------------------------------------------------------------


def test_cli_pack_flags_parity_and_invocation_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = gpt_oss_cli.build_parser()
    pkg_parser = gpt_oss_packager.build_arg_parser()

    # Verify every flag from `packager.build_arg_parser()` exists 1:1 on `gpt-oss pack`!
    sub_actions = [a for a in parser._actions if isinstance(a, type(parser._subparsers._group_actions[0]))]
    pack_sub = sub_actions[0].choices["pack"]
    pkg_opts = {opt for a in pkg_parser._actions for opt in a.option_strings if opt != "-h" and opt != "--help"}
    cli_opts = {opt for a in pack_sub._actions for opt in a.option_strings if opt != "-h" and opt != "--help"}
    assert pkg_opts == cli_opts

    cal_path = tmp_path / "cal.json"
    cal_payload = {"traffic_counts": [[10, 5, 1, 0]]}
    cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")
    out_dir = tmp_path / "packed_out"

    captured: dict[str, Any] = {}

    def _fake_pack(source: Any, output: Any, **kw: Any) -> Any:
        captured["source"] = source
        captured["output"] = output
        captured["kwargs"] = dict(kw)
        return SimpleNamespace(to_dict=lambda: {"status": "ok", "output_dir": str(output), "preset": kw["preset"]})

    monkeypatch.setattr(gpt_oss_packager, "pack_gpt_oss_checkpoint", _fake_pack)

    args = parser.parse_args(
        [
            "pack",
            "--source",
            "mlx-community/gpt-oss-120b-mxfp4-bf16",
            "--output",
            str(out_dir),
            "--preset",
            "omx-xort",
            "--xort-L",
            "14",
            "--n-alpha",
            "3",
            "--eden-beta",
            "0.75",
            "--n-hot",
            "8",
            "--hot-format",
            "mxfp4",
            "--embed-quant",
            "q4",
            "--lm-head-quant",
            "q8",
            "--attn-quant",
            "keep",
            "--stream-hf-shards",
            "--revision",
            "rev-123",
            "--resume",
            "--calibration-json",
            str(cal_path),
            "--h-diag-npz",
            str(tmp_path / "h.npz"),
            "--expert-chunk",
            "8",
            "--allow-quantized-router",
            "--force-cpu",
        ]
    )
    rc = gpt_oss_cli._cmd_pack(args)
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["preset"] == "omx-xort"
    assert captured["source"] == "mlx-community/gpt-oss-120b-mxfp4-bf16"
    assert captured["output"] == str(out_dir)
    kw = captured["kwargs"]
    assert kw["preset"] == "omx-xort"
    assert kw["xort_L"] == 14
    assert kw["n_alpha"] == 3
    assert kw["eden_beta"] == pytest.approx(0.75)
    assert kw["n_hot"] == 8
    assert kw["hot_format"] == "mxfp4"
    assert kw["embed_quant"] == "q4"
    assert kw["lm_head_quant"] == "q8"
    assert kw["attn_quant"] == "keep"
    assert kw["stream_hf_shards"] is True
    assert kw["revision"] == "rev-123"
    assert kw["resume"] is True
    assert kw["calibration"] == cal_payload
    assert kw["h_diag_npz"] == str(tmp_path / "h.npz")
    assert kw["expert_chunk"] == 8
    assert kw["allow_quantized_router"] is True
    assert kw["force_cpu"] is True


def test_cli_common_120b_flags_serve_default_idle_unload_and_lazy_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = gpt_oss_cli.build_parser()

    # 1. Common args validation & forwarding
    for bad in ("0.85", "0.40", "nan", "inf"):
        with pytest.raises(SystemExit):
            parser.parse_args(["generate", "--uma-ceiling", bad, "hi"])

    args_gen = parser.parse_args(
        [
            "generate",
            "--uma-ceiling",
            "0.78",
            "--kv-mode",
            "q4_quarot",
            "--mmap-embed-tokens",
            "on",
            "--suffix-speculative",
            "hello",
        ]
    )
    kw_gen = gpt_oss_cli._engine_kwargs(args_gen)
    assert kw_gen["uma_ceiling"] == pytest.approx(0.78)
    assert kw_gen["kv_mode"] == "q4_quarot"
    assert kw_gen["mmap_embed_tokens"] is True
    assert kw_gen["suffix_speculative"] is True

    args_off = parser.parse_args(
        ["generate", "--mmap-embed-tokens", "off", "--no-suffix-speculative", "hello"]
    )
    kw_off = gpt_oss_cli._engine_kwargs(args_off)
    assert kw_off["mmap_embed_tokens"] is False
    assert kw_off["suffix_speculative"] is False

    # 2. `serve` auto-defaults `idle_unload_sec=300.0` for 120B/omx_xort checkpoints, overridable by `--idle-unload-sec 0`
    dir_120b = _make_stub_checkpoint_dir(tmp_path, "gpt-oss-120b-xort", num_layers=36, is_omx=True)
    dir_20b = _make_stub_checkpoint_dir(tmp_path, "gpt-oss-20b-mxfp4", num_layers=24, is_omx=False)

    seen_engs: list[Any] = []
    make_engine_calls: list[Any] = []

    class _DummySrv:
        host = "127.0.0.1"
        port = 0

        def __init__(self, model_name: str) -> None:
            self.adapter = SimpleNamespace(model_name=model_name)

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def close(self) -> None:
            pass

    def _fake_build_srv(args: Any, eng: Any, *, is_subprocess_idle: bool = False) -> _DummySrv:
        seen_engs.append((eng, is_subprocess_idle))
        return _DummySrv(getattr(eng, "model_name", "m"))

    def _fake_make_engine(args: Any) -> Any:
        make_engine_calls.append(args.model_dir)
        return SimpleNamespace(
            model_name="in-process-model",
            default_mode="auto",
            model=SimpleNamespace(vocab_n=131072),
            close=lambda: None,
        )

    monkeypatch.setattr(gpt_oss_cli, "_build_serve_server", _fake_build_srv)
    monkeypatch.setattr(gpt_oss_cli, "_make_engine", _fake_make_engine)

    # 2a. 120B omitted --idle-unload-sec -> defaults to 300.0 + SubprocessIdleEngineManager!
    args_120_def = parser.parse_args(["serve", "--model-dir", str(dir_120b), "--no-warmup"])
    assert gpt_oss_cli._cmd_serve(args_120_def) == 0
    out_120 = capsys.readouterr().out
    assert "idle_unload_sec=300.0" in out_120
    eng_120, is_sub_120 = seen_engs[-1]
    assert is_sub_120 is True
    assert isinstance(eng_120, SubprocessIdleEngineManager)
    assert eng_120._idle_unload_sec == pytest.approx(300.0)
    assert eng_120.model_name == "gpt-oss-120b-xort"
    assert len(make_engine_calls) == 0

    # 2b. 120B explicit --idle-unload-sec 0 -> disables subprocess eviction cleanly!
    args_120_zero = parser.parse_args(
        ["serve", "--model-dir", str(dir_120b), "--idle-unload-sec", "0", "--no-warmup"]
    )
    assert gpt_oss_cli._cmd_serve(args_120_zero) == 0
    _ = capsys.readouterr()
    _, is_sub_zero = seen_engs[-1]
    assert is_sub_zero is False
    assert len(make_engine_calls) == 1

    # 2c. 20B omitted --idle-unload-sec -> remains in-process (idle_unload_sec=None)!
    args_20_def = parser.parse_args(["serve", "--model-dir", str(dir_20b), "--no-warmup"])
    assert gpt_oss_cli._cmd_serve(args_20_def) == 0
    out_20 = capsys.readouterr().out
    assert "idle_unload_sec=None" in out_20
    _, is_sub_20 = seen_engs[-1]
    assert is_sub_20 is False
    assert len(make_engine_calls) == 2

    # 3. Lazy exports in `fast_gpt_oss.__init__`
    assert fast_gpt_oss.DEFAULT_120B_HF_REPO == "mlx-community/gpt-oss-120b-mxfp4-bf16"
    assert fast_gpt_oss.PackGptOssReport is gpt_oss_packager.PackGptOssReport
    assert fast_gpt_oss.pack_gpt_oss_checkpoint is gpt_oss_packager.pack_gpt_oss_checkpoint


def test_serve_detect_120b_never_downloads_and_offline_repo_id_heuristic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """BLOCKER 1: `gpt-oss serve --model-dir <120b repo> --no-local-files-only` must never call HF download in parent."""
    import fast_gpt_oss.paths as gpt_paths

    resolve_calls: list[tuple[str, bool]] = []

    def _spy_resolve_hf(_mdir: Path, repo_id: str, *, local_files_only: bool = False) -> Path:
        resolve_calls.append((str(repo_id), bool(local_files_only)))
        if not local_files_only:
            raise AssertionError("Parent serve process must never trigger network HF download!")
        raise FileNotFoundError(f"Offline cache miss for {repo_id}")

    monkeypatch.setattr(gpt_paths, "resolve_hf_model_dir", _spy_resolve_hf)

    seen_engs: list[tuple[Any, bool]] = []

    class _DummySrv:
        host = "127.0.0.1"
        port = 0

        def __init__(self, model_name: str) -> None:
            self.adapter = SimpleNamespace(model_name=model_name)

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def close(self) -> None:
            pass

    def _fake_build_srv(_args: Any, eng: Any, *, is_subprocess_idle: bool = False) -> _DummySrv:
        seen_engs.append((eng, is_subprocess_idle))
        return _DummySrv(getattr(eng, "model_name", "m"))

    monkeypatch.setattr(gpt_oss_cli, "_build_serve_server", _fake_build_srv)
    monkeypatch.setattr(
        gpt_oss_cli,
        "_make_engine",
        lambda _a: (_ for _ in ()).throw(AssertionError("_make_engine should not run when idle_unload_sec=300")),
    )

    parser = gpt_oss_cli.build_parser()
    args = parser.parse_args(
        [
            "serve",
            "--home",
            str(tmp_path / "home_offline"),
            "--model-dir",
            "mlx-community/gpt-oss-120b-mxfp4-bf16",
            "--no-local-files-only",
        ]
    )
    assert args.local_files_only is False
    assert gpt_oss_cli._cmd_serve(args) == 0
    out = capsys.readouterr().out
    assert "idle_unload_sec=300.0" in out
    assert resolve_calls, "Expected local_files_only=True cache probe"
    assert all(lfo is True for _, lfo in resolve_calls), f"Saw network resolve call: {resolve_calls}"
    eng, is_sub = seen_engs[-1]
    assert is_sub is True
    assert isinstance(eng, SubprocessIdleEngineManager)
    assert eng._idle_unload_sec == pytest.approx(300.0)
    assert eng.model_name == "mlx-community/gpt-oss-120b-mxfp4-bf16"


def test_20b_uniform_xort_never_misreports_120b_model_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WARNING 3: A 20B checkpoint packed with `uniform-xort` (`n_layers=24, n_experts=32`) must never report 120B."""
    import fast_gpt_oss.engine as eng_mod
    from fast_gpt_oss.paths import DEFAULT_120B_HF_REPO, DEFAULT_HF_REPO

    # Generic directory name `"weights"` with no `source_repo` inside `omx_xort`.
    mdir_20b_xort = tmp_path / "weights"
    mdir_20b_xort.mkdir(parents=True)
    (mdir_20b_xort / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GptOssForCausalLM"],
                "hidden_size": 2880,
                "intermediate_size": 2880,
                "num_hidden_layers": 24,
                "num_local_experts": 32,
                "omx_xort": {
                    "format": "omx_xort_v1",
                    "preset": "uniform-xort",
                    "xort_L": 12,
                    "hot_format": "none",
                    "n_hot_per_layer": [0] * 24,
                },
            }
        ),
        encoding="utf-8",
    )
    (mdir_20b_xort / "model.safetensors").write_bytes(b"")
    (mdir_20b_xort / "tokenizer.json").write_text("{}", encoding="utf-8")

    # 1. CLI `_detect_120b_serve_target`: defaults idle eviction for omx_xort, but NEVER labels as 120B!
    parser = gpt_oss_cli.build_parser()
    args_20_xort = parser.parse_args(["serve", "--model-dir", str(mdir_20b_xort)])
    should_idle, inferred = gpt_oss_cli._detect_120b_serve_target(args_20_xort)
    assert should_idle is True
    assert inferred != DEFAULT_120B_HF_REPO
    assert inferred is None

    # 2. With explicit `omx_xort.source_repo`, CLI returns that exact source_repo.
    mdir_20b_src = tmp_path / "src_repo_case" / "weights"
    mdir_20b_src.mkdir(parents=True)
    (mdir_20b_src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GptOssForCausalLM"],
                "num_hidden_layers": 24,
                "num_local_experts": 32,
                "omx_xort": {"format": "omx_xort_v1", "source_repo": "openai/gpt-oss-20b"},
            }
        ),
        encoding="utf-8",
    )
    should_idle_src, inferred_src = gpt_oss_cli._detect_120b_serve_target(
        parser.parse_args(["serve", "--model-dir", str(mdir_20b_src)])
    )
    assert should_idle_src is True
    assert inferred_src == "openai/gpt-oss-20b"

    # 3. Engine `_update_model_name_from_loaded`: 20B uniform-xort never reports DEFAULT_120B_HF_REPO!
    class _DummyTok:
        final_channel_seq = (200005, 17196, 200008)
        final_stop_token_ids = frozenset((200002, 199999))
        analysis_stop_token_ids = frozenset((200002, 199999))
        end_token_id = 200007
        call_token_id = 200012
        return_token_id = 200002
        eos_token_id = 199999

        def __init__(self, _path: Path) -> None:
            pass

        def encode(self, _text: str) -> list[int]:
            return [10, 11]

    class _Dummy20BXortModel:
        def __init__(self, model_dir: Path, **_kw: Any) -> None:
            self.model_dir = str(model_dir)
            self.num_layers = 24
            self.num_local_experts = 32
            self.H = 2880
            self.d_ff = 2880
            self.q_dim = 4096
            self.kv_dim = 512
            self.vocab_n = 131072
            self.full_vocab_size = 201088
            self.is_omx_xort = True
            cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
            self.omx_xort_meta = cfg.get("omx_xort")
            self.config = SimpleNamespace(num_hidden_layers=24, num_local_experts=32)
            self._mmap_embed = object()
            self.weight_bytes = 6 << 30

        def close(self) -> None:
            pass

    monkeypatch.setattr(eng_mod, "FastGptOssTokenizer", _DummyTok)
    monkeypatch.setattr(eng_mod, "FastGptOssModel", _Dummy20BXortModel)
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"memory_size": 48 << 30, "max_recommended_working_set_size": 40 << 30},
    )

    eng_no_src = FastGptOssEngine(model_dir=mdir_20b_xort, warmup=False)
    try:
        assert eng_no_src.model_name != DEFAULT_120B_HF_REPO
        assert eng_no_src.model_name == DEFAULT_HF_REPO
    finally:
        eng_no_src.close()

    (mdir_20b_src / "model.safetensors").write_bytes(b"")
    (mdir_20b_src / "tokenizer.json").write_text("{}", encoding="utf-8")
    eng_with_src = FastGptOssEngine(model_dir=mdir_20b_src, warmup=False)
    try:
        assert eng_with_src.model_name == "openai/gpt-oss-20b"
    finally:
        eng_with_src.close()


def test_two_phase_phase1_call_stop_records_telemetry_b1_and_batched() -> None:
    """WARNING 2: Explicit two-phase Phase 1 stopping on `<|call|>` must record real step telemetry (not n_steps=0)."""
    call_tid = 9
    prompt_ids = [10, 11, 12, 13, 14]
    # `_logits_for_step` indexes by `step_pos`: last prefill token is `step_pos=4`, then 5, 6.
    # Emit two normal analysis tokens (20, 21), then `<|call|>` (9) in Phase 1.
    p1_emit = [20, 21, call_tid]
    target_seq = [0] * (len(prompt_ids) - 1) + p1_emit + [22, 23]

    class _TargetSeqBatchedModel(_DeterministicStatefulGptOssModel):
        def alloc_batch_cache(self, sp: Any, *, B: int, suf_max: int, max_dec: int) -> dict[str, Any]:
            del sp, suf_max, max_dec
            return {"B": B, "pos": 0, "dec_cnt": 0, "step": 0, "layers": []}

        def _row_logits_for_emit(self, win: int) -> np.ndarray:
            lg = np.full((self.vocab_n,), -5.0, dtype=np.float32)
            lg[win] = 8.0
            lg[(win + 1) % self.vocab_n] = 3.5
            return lg

        def prefill_batch_suffixes(self, suf_lists: list[list[int]], bc: dict[str, Any], **kw: Any) -> mx.array:
            del kw
            bc["pos"] = max(len(s) for s in suf_lists)
            bc["step"] = 0
            rows = [self._row_logits_for_emit(p1_emit[0]) for _ in suf_lists]
            return mx.array(np.stack(rows, axis=0), dtype=mx.float32)

        def decode_step_batch(
            self, tok_mx: mx.array, bc: dict[str, Any], *, samp_indices: Any = None, **kw: Any
        ) -> mx.array:
            del kw
            bc["step"] = int(bc.get("step", 0)) + 1
            bc["pos"] = int(bc.get("pos", 0)) + 1
            bc["dec_cnt"] = int(bc.get("dec_cnt", 0)) + 1
            toks = [int(t) for t in np.asarray(tok_mx).reshape(-1).tolist()]
            idxs = (
                [int(i) for i in np.asarray(samp_indices).reshape(-1).tolist()]
                if samp_indices is not None
                else list(range(len(toks)))
            )
            win = p1_emit[min(bc["step"], len(p1_emit) - 1)]
            rows = [self._row_logits_for_emit(win) for _ in idxs]
            return mx.array(np.stack(rows, axis=0), dtype=mx.float32)

        def append_batch_suffixes(
            self, extra_lists: list[list[int]], bc: dict[str, Any], **kw: Any
        ) -> mx.array:
            del bc, kw
            rows = [self._row_logits_for_emit(1) for _ in extra_lists]
            return mx.array(np.stack(rows, axis=0), dtype=mx.float32)

    # 1. B=1 explicit two-phase (`reasoning_effort="low"`, `reasoning_budget=6`, `json_schema=None`)
    m_b1 = _TargetSeqBatchedModel(target_seq=target_seq, eos_id=1)
    eng_b1 = _make_bare_engine(m_b1, prompt_ids=prompt_ids)
    eng_b1.tokenizer.call_token_id = call_tid
    r_b1 = eng_b1.generate_batch(
        ["call tool"],
        max_tokens=8,
        mode="b1",
        reasoning_effort="low",
        reasoning_budget=6,
        collect_telemetry=True,
    )
    tel_b1 = r_b1.items[0].telemetry
    assert isinstance(tel_b1, dict)
    assert tel_b1["n_steps"] == 3
    assert math.isfinite(float(tel_b1["min_window_margin"]))
    assert math.isfinite(float(tel_b1["mean_entropy"]))
    assert r_b1.items[0].token_ids == [20, 21, call_tid]

    # 2. Batched B=2 explicit two-phase stopping on `<|call|>` in Phase 1
    m_b2 = _TargetSeqBatchedModel(target_seq=target_seq, eos_id=1)
    eng_b2 = _make_bare_engine(m_b2, prompt_ids=prompt_ids)
    eng_b2.tokenizer.call_token_id = call_tid
    r_b2 = eng_b2.generate_batch(
        ["call tool a", "call tool b"],
        max_tokens=8,
        mode="batched",
        batch_size=2,
        reasoning_effort="low",
        reasoning_budget=6,
        collect_telemetry=True,
    )
    for it in r_b2.items:
        assert isinstance(it.telemetry, dict)
        assert it.telemetry["n_steps"] == 3
        assert math.isfinite(float(it.telemetry["min_window_margin"]))
        assert math.isfinite(float(it.telemetry["mean_entropy"]))
        assert it.token_ids == [20, 21, call_tid]


def test_nits_bool_weight_bytes_uma_ceiling_reclaimer_cap_and_first_token_kv_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NITs: reject bool weight_bytes, cap WaveMemoryReclaimer by explicit uma_ceiling < 0.72, forward kv_mode in first_token_logits."""
    import fast_gpt_oss.engine as eng_mod

    # 1. `model.weight_bytes = True` must not short-circuit `_estimate_model_weight_bytes` to 1 byte!
    eng_stub = FastGptOssEngine.__new__(FastGptOssEngine)
    eng_stub.model_dir = None
    eng_stub.model = SimpleNamespace(
        weight_bytes=True,
        num_layers=36,
        num_local_experts=128,
        H=2880,
        d_ff=2880,
        q_dim=4096,
        kv_dim=512,
        vocab_n=131072,
        full_vocab_size=201088,
        is_omx_xort=True,
        omx_xort_meta={"n_hot_per_layer": [0] * 36},
        _mmap_embed=object(),
    )
    est = eng_stub._estimate_model_weight_bytes(post_load_active_bytes=0)
    assert est > (10 << 30), f"bool weight_bytes leaked through: {est}"

    # 2. Explicit `--uma-ceiling 0.65` (< 0.72) caps `reclaimer.uma_pressure_fraction <= 0.65` on both 120B and 20B!
    mdir_120 = _make_stub_checkpoint_dir(tmp_path, "gpt-oss-120b-cap", num_layers=36, is_omx=True)
    mdir_20 = _make_stub_checkpoint_dir(tmp_path, "gpt-oss-20b-cap", num_layers=24, is_omx=False)

    class _DummyTok:
        final_channel_seq = (200005, 17196, 200008)
        final_stop_token_ids = frozenset((200002, 199999))
        analysis_stop_token_ids = frozenset((200002, 199999))
        end_token_id = 200007
        call_token_id = 200012
        return_token_id = 200002
        eos_token_id = 199999

        def __init__(self, _path: Path) -> None:
            pass

        def encode(self, _text: str) -> list[int]:
            return [10, 11]

    class _CapTestModel:
        def __init__(self, model_dir: Path, **_kw: Any) -> None:
            cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
            n_l = int(cfg["num_hidden_layers"])
            self.model_dir = str(model_dir)
            self.num_layers = n_l
            self.num_local_experts = int(cfg["num_local_experts"])
            self.H = 2880
            self.d_ff = 2880
            self.q_dim = 4096
            self.kv_dim = 512
            self.vocab_n = 131072
            self.full_vocab_size = 201088
            self.is_omx_xort = bool(cfg.get("omx_xort"))
            self.omx_xort_meta = cfg.get("omx_xort")
            self.config = SimpleNamespace(num_hidden_layers=n_l, num_local_experts=self.num_local_experts)
            self._mmap_embed = object() if self.is_omx_xort else None
            self.weight_bytes = (33 << 30) if n_l >= 32 else (12 << 30)

        def close(self) -> None:
            pass

    monkeypatch.setattr(eng_mod, "FastGptOssTokenizer", _DummyTok)
    monkeypatch.setattr(eng_mod, "FastGptOssModel", _CapTestModel)
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {"memory_size": 48 << 30, "max_recommended_working_set_size": 40 << 30},
    )

    for mdir_case in (mdir_120, mdir_20):
        eng_c = FastGptOssEngine(model_dir=mdir_case, warmup=False, uma_ceiling=0.65)
        try:
            assert eng_c._wave_reclaimer.uma_pressure_fraction <= 0.65 + 1e-6
        finally:
            eng_c.close()

    # 3. `first_token_logits` forwards `kv_mode=self.kv_mode` to `make_b1_cache`.
    seen_kv_modes: list[str] = []
    m_ft = _DeterministicStatefulGptOssModel(target_seq=[5, 6], eos_id=1)
    orig_mk = m_ft.make_b1_cache

    def _spy_mk(max_full_len: int, *, kv_mode: str = "auto") -> dict[str, Any]:
        seen_kv_modes.append(kv_mode)
        return orig_mk(max_full_len, kv_mode=kv_mode)

    m_ft.make_b1_cache = _spy_mk  # type: ignore[method-assign]
    eng_ft = _make_bare_engine(m_ft, prompt_ids=[10, 11, 12], kv_mode="q4_quarot")
    eng_ft.tokenizer.vocab_size = m_ft.vocab_n
    out_logits = eng_ft.first_token_logits(["hi"])
    assert out_logits.shape == (1, m_ft.vocab_n)
    assert seen_kv_modes == ["q4_quarot"]
