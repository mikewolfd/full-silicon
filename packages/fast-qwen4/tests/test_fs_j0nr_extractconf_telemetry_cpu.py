"""Pure-CPU unit tests for `fs-j0nr`: decouple `emit_extractconf` from `collect_telemetry=True`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fast_qwen4 import (
    FastQwen4Engine,
    GenerationBatchResult,
    Qwen4Tokenizer,
    extract_jsonl,
    extract_parquet,
)
from fast_qwen4.grammar import Qwen4GrammarHelper
from fast_shared.extractconf import (
    EXTRACTCONF_FEATURE_NAMES,
    ExtractConfCalibrator,
    compute_extractconf_risk,
)
import fast_shared.pipeline_llm as pllm

from test_fast_qwen4_pipeline_cpu import _PerSlotScriptedModel
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(23)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


SCHEMA_X = {
    "type": "object",
    "properties": {"x": {"enum": [1, 2]}},
    "required": ["x"],
    "additionalProperties": False,
}

SAMPLE_TELEMETRY = {
    "mean_h_pre": 1.8,
    "max_h_pre": 2.4,
    "mean_neg_log_z_valid": 1.2,
    "max_neg_log_z_valid": 1.9,
    "mean_top2_margin": 0.2,
    "min_top2_margin": 0.05,
}


class _TelemetrySpyEngine:
    def __init__(self, *, auto_collect: bool | None = None) -> None:
        self.seen_flags: list[bool] = []
        self.seen_present: list[bool] = []
        if auto_collect is not None:
            self.auto_collect_extractconf_telemetry = auto_collect

    def generate_batch(
        self,
        prompts: list[str],
        *,
        collect_telemetry: bool = False,
        **_kwargs: Any,
    ) -> GenerationBatchResult:
        self.seen_flags.append(bool(collect_telemetry))
        self.seen_present.append(True)
        items = [
            SimpleNamespace(
                text='{"x": 1}',
                parsed={"x": 1},
                valid_json=True,
                valid_schema=True,
                finish_reason="stop",
                prompt_tokens=12,
                completion_tokens=6,
                telemetry=(dict(SAMPLE_TELEMETRY) if collect_telemetry else None),
            )
            for _ in prompts
        ]
        return GenerationBatchResult(
            items=items,
            stats={"docs": len(items), "decode_sec": 0.01},
        )


def _dummy_calibrator() -> ExtractConfCalibrator:
    weights = [0.0] * len(EXTRACTCONF_FEATURE_NAMES)
    weights[0] = 2.0  # has_telemetry
    weights[1] = 0.8  # mean_h_pre
    return ExtractConfCalibrator(
        method="logistic",
        weights=weights,
        bias=-0.5,
        fitted=True,
    )


def test_qwen4_pipeline_default_skips_telemetry_and_preserves_extractconf_parity_cpu(
    tmp_path: Path,
) -> None:
    in_pq = tmp_path / "in.parquet"
    pq.write_table(pa.table({"id": [1], "text": ["hello"]}), in_pq)
    in_jl = tmp_path / "in.jsonl"
    in_jl.write_text(json.dumps({"id": 1, "text": "hello"}) + "\n", encoding="utf-8")

    expected_structural = compute_extractconf_risk(
        parsed={"x": 1},
        response_text='{"x": 1}',
        json_schema=SCHEMA_X,
        prompt_tokens=12,
        completion_tokens=6,
        max_tokens=32,
        valid_json=True,
        valid_schema=True,
        finish_reason="stop",
        telemetry=None,
    )
    expected_with_tel = compute_extractconf_risk(
        parsed={"x": 1},
        response_text='{"x": 1}',
        json_schema=SCHEMA_X,
        prompt_tokens=12,
        completion_tokens=6,
        max_tokens=32,
        valid_json=True,
        valid_schema=True,
        finish_reason="stop",
        telemetry=SAMPLE_TELEMETRY,
    )
    assert expected_with_tel != pytest.approx(expected_structural)

    # 1. Default emit_extractconf=True with no calibrator on opt-out engine -> collect_telemetry=False.
    spy_pq = _TelemetrySpyEngine(auto_collect=False)
    out_pq = tmp_path / "out_default.parquet"
    extract_parquet(spy_pq, in_pq, out_pq, system_prompt="sys", json_schema=SCHEMA_X, max_tokens=32, mlx_cache_limit_mb=None)
    assert spy_pq.seen_flags == [False]
    row_pq = pq.read_table(out_pq).to_pylist()[0]
    assert row_pq["extractconf_risk"] == pytest.approx(expected_structural, abs=1e-6)

    spy_jl = _TelemetrySpyEngine(auto_collect=False)
    out_jl = tmp_path / "out_default.jsonl"
    extract_jsonl(spy_jl, in_jl, out_jl, system_prompt="sys", json_schema=SCHEMA_X, max_tokens=32, mlx_cache_limit_mb=None)
    assert spy_jl.seen_flags == [False]
    row_jl = json.loads(out_jl.read_text(encoding="utf-8").strip())
    assert row_jl["extractconf_risk"] == pytest.approx(round(expected_structural, 6), abs=1e-6)

    # Engine opting into auto telemetry (default True) matches pipeline_llm.py and gets collect_telemetry=True.
    spy_optin = _TelemetrySpyEngine()
    extract_parquet(
        spy_optin,
        in_pq,
        tmp_path / "out_optin.parquet",
        system_prompt="sys",
        json_schema=SCHEMA_X,
        max_tokens=32,
        mlx_cache_limit_mb=None,
    )
    assert spy_optin.seen_flags == [True]

    # 2. Explicit collect_telemetry=True -> full telemetry collected, exact ExtractConf parity.
    spy_tel_pq = _TelemetrySpyEngine()
    out_tel_pq = tmp_path / "out_tel.parquet"
    extract_parquet(
        spy_tel_pq,
        in_pq,
        out_tel_pq,
        system_prompt="sys",
        json_schema=SCHEMA_X,
        max_tokens=32,
        collect_telemetry=True,
        mlx_cache_limit_mb=None,
    )
    assert spy_tel_pq.seen_flags == [True]
    assert pq.read_table(out_tel_pq).to_pylist()[0]["extractconf_risk"] == pytest.approx(
        expected_with_tel, abs=1e-6
    )

    # 3. Calibrator supplied -> collect_telemetry=True, exact calibrated parity.
    cal = _dummy_calibrator()
    expected_cal = compute_extractconf_risk(
        parsed={"x": 1},
        response_text='{"x": 1}',
        json_schema=SCHEMA_X,
        prompt_tokens=12,
        completion_tokens=6,
        max_tokens=32,
        valid_json=True,
        valid_schema=True,
        finish_reason="stop",
        telemetry=SAMPLE_TELEMETRY,
        calibrator=cal,
    )
    spy_cal = _TelemetrySpyEngine(auto_collect=False)
    out_cal = tmp_path / "out_cal.jsonl"
    extract_jsonl(
        spy_cal,
        in_jl,
        out_cal,
        system_prompt="sys",
        json_schema=SCHEMA_X,
        max_tokens=32,
        extractconf_calibrator=cal,
        mlx_cache_limit_mb=None,
    )
    assert spy_cal.seen_flags == [True]
    assert json.loads(out_cal.read_text(encoding="utf-8").strip())["extractconf_risk"] == pytest.approx(
        round(expected_cal, 6), abs=1e-6
    )

    # 4. Explicit collect_telemetry=False overrides calibrator auto-enable; emit_extractconf=False disables it.
    spy_override = _TelemetrySpyEngine(auto_collect=False)
    extract_parquet(
        spy_override,
        in_pq,
        tmp_path / "out_override.parquet",
        system_prompt="sys",
        json_schema=SCHEMA_X,
        max_tokens=32,
        extractconf_calibrator=cal,
        collect_telemetry=False,
        mlx_cache_limit_mb=None,
    )
    assert spy_override.seen_flags == [False]

    spy_off = _TelemetrySpyEngine(auto_collect=False)
    extract_parquet(
        spy_off,
        in_pq,
        tmp_path / "out_off.parquet",
        system_prompt="sys",
        json_schema=SCHEMA_X,
        max_tokens=32,
        emit_extractconf=False,
        extractconf_calibrator=cal,
        mlx_cache_limit_mb=None,
    )
    assert spy_off.seen_flags == [False]

    # 5. Strict engine without collect_telemetry kwarg does not receive unexpected kwarg.
    class _StrictEngine:
        def generate_batch(
            self,
            prompts: list[str],
            *,
            system_prompt: str = "",
            json_schema: Any = None,
            max_tokens: int = 32,
            temperature: float = 0.0,
            whitespace_flexible: Any = None,
            batch_size: int = 1,
        ) -> GenerationBatchResult:
            _ = (system_prompt, json_schema, max_tokens, temperature, whitespace_flexible, batch_size)
            items = [
                SimpleNamespace(
                    text='{"x": 1}',
                    parsed={"x": 1},
                    valid_json=True,
                    valid_schema=True,
                    finish_reason="stop",
                    prompt_tokens=5,
                    completion_tokens=4,
                )
                for _ in prompts
            ]
            return GenerationBatchResult(items=items, stats={"docs": len(items), "decode_sec": 0.01})

    extract_parquet(
        _StrictEngine(),
        in_pq,
        tmp_path / "out_strict.parquet",
        system_prompt="sys",
        json_schema=SCHEMA_X,
        max_tokens=32,
        mlx_cache_limit_mb=None,
    )


def test_shared_pipeline_llm_respects_engine_opt_out_and_keeps_generic_default_cpu(
    tmp_path: Path,
) -> None:
    assert FastQwen4Engine.auto_collect_extractconf_telemetry is False

    in_pq = tmp_path / "in.parquet"
    pq.write_table(pa.table({"id": [1], "text": ["hello"]}), in_pq)

    # Generic engine (other model families) still gets collect_telemetry=True by default.
    spy_generic = _TelemetrySpyEngine()
    pllm.extract_parquet(
        spy_generic,
        in_pq,
        tmp_path / "g.parquet",
        system_prompt="sys",
        json_schema=SCHEMA_X,
        emit_extractconf=True,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert spy_generic.seen_flags == [True]

    # Opt-out engine (e.g. FastQwen4Engine) skips implicit collect_telemetry unless calibrator or explicit flag is set.
    spy_q4 = _TelemetrySpyEngine(auto_collect=False)
    pllm.extract_parquet(
        spy_q4,
        in_pq,
        tmp_path / "q4.parquet",
        system_prompt="sys",
        json_schema=SCHEMA_X,
        emit_extractconf=True,
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert spy_q4.seen_flags == [False]

    pllm.extract_parquet(
        spy_q4,
        in_pq,
        tmp_path / "q4_cal.parquet",
        system_prompt="sys",
        json_schema=SCHEMA_X,
        emit_extractconf=True,
        extractconf_calibrator=_dummy_calibrator(),
        mlx_cache_limit_mb=None,
        use_wired_limit=False,
    )
    assert spy_q4.seen_flags == [False, True]

    # Deferred retries also respect auto_collect_extractconf_telemetry.
    req = pllm.ExtractRetryRequest(
        row_index=0,
        attempt=1,
        system_prompt="sys",
        prompt="hello",
        json_schema=json.dumps(SCHEMA_X),
        json_schema_dict=SCHEMA_X,
        max_tokens=32,
        valid_json=False,
        valid_schema=False,
        finish_reason="length",
        extractconf_risk=0.95,
    )
    spy_retry = _TelemetrySpyEngine(auto_collect=False)
    pllm.run_deferred_retries(spy_retry, [req], emit_extractconf=True, use_rolling=False)
    assert spy_retry.seen_flags == [False]


def test_real_qwen4_engine_pipeline_preserves_b1_handoff_and_fast_paths_cpu(
    tmp_path: Path,
    toy_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    helper = Qwen4GrammarHelper(tok, SCHEMA_X)
    target = tok.encode('{"x": 1}')
    rem = target[len(helper.upfront_ff) :] + [tok.eos_token_id]

    in_pq = tmp_path / "real.parquet"
    pq.write_table(pa.table({"id": [1], "text": ["prompt"]}), in_pq)

    model = _PerSlotScriptedModel(tok.mapped_vocab_size, {0: rem})
    mtp_checks: list[dict[str, Any]] = []
    with FastQwen4Engine(model=model, tokenizer=tok, prefix_cache_mb=0) as eng:
        def _spy_mtp_draft_k(*, has_grammar: bool, speculative: Any) -> int:
            mtp_checks.append({"has_grammar": has_grammar, "speculative": speculative})
            return 0

        monkeypatch.setattr(eng, "_resolve_mtp_draft_k", _spy_mtp_draft_k)

        # Default emit_extractconf=True -> collect_telemetry=False -> _maybe_b1_handoff checks MTP!
        model.cursors[0] = 0
        extract_parquet(
            eng,
            in_pq,
            tmp_path / "real_default.parquet",
            system_prompt="sys",
            json_schema=SCHEMA_X,
            gpu_batch_size=1,
            max_tokens=24,
            speculative=True,
            mlx_cache_limit_mb=None,
        )
        assert len(mtp_checks) >= 1

        # Explicit collect_telemetry=True -> _maybe_b1_handoff skips MTP.
        mtp_checks.clear()
        model.cursors[0] = 0
        extract_parquet(
            eng,
            in_pq,
            tmp_path / "real_tel.parquet",
            system_prompt="sys",
            json_schema=SCHEMA_X,
            gpu_batch_size=1,
            max_tokens=24,
            speculative=True,
            collect_telemetry=True,
            mlx_cache_limit_mb=None,
        )
        assert mtp_checks == []
