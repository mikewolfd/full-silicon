"""Pure-CPU tests for fs-8o3b: CLI --audit-mode rk3_deep_faithfulness wiring, refit_command fix, lazy exports, and honest score backend defaults."""

from __future__ import annotations

from contextlib import nullcontext
import json
from math import exp
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_decision_models import _determinism_cases as fixture
from fast_decision_models import cli, genrm
from fast_shared import hw_check


def _pkg_src_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "src"


def _make_dual_mode_judge_cls(
    *,
    std_macos_build: list[str],
    rk3_macos_build: list[str],
    recorded_init_kwargs: list[dict[str, Any]],
    force_missing_rk3_fp: list[bool] | None = None,
) -> type:
    """Dual-mode GenRMScorer stub supporting both standard and rk3_deep_faithfulness with real profile.decide()."""
    std_base = genrm.load_ragtruth_profile()
    rk3_base = genrm.load_ragtruth_rk3_profile()
    std_scores = {
        case["id"]: values[0]
        for case, values in zip(fixture.JUDGE_CASES, fixture.JUDGE_SCORES, strict=True)
    }
    rk3_scores = {
        case["id"]: round(values[0] + 0.35, 6)
        for case, values in zip(fixture.JUDGE_CASES, fixture.JUDGE_SCORES, strict=True)
    }

    class _DualModeJudge:
        def __init__(
            self,
            *,
            model_dir: Any = None,
            batch_size: int | None = None,
            audit_mode: str | None = None,
        ) -> None:
            recorded_init_kwargs.append(
                {"model_dir": model_dir, "batch_size": batch_size, "audit_mode": audit_mode}
            )
            self.model_dir = model_dir
            self.batch_size = batch_size
            self.audit_mode = audit_mode

        def __enter__(self) -> _DualModeJudge:
            return self

        def __exit__(self, *_exc: Any) -> None:
            pass

        def score_yes_no_logprob(self, prompts: Any, **_kwargs: Any) -> list[float]:
            val = 0.88 if self.audit_mode == genrm.AUDIT_MODE_RK3_DEEP_FAITHFULNESS else 0.72
            return [val for _ in prompts]

        def decide_ragtruth_faithfulness(
            self,
            cases: Any,
            *,
            profile: Any,
            behaviour_digest: str | None = None,
            prompt_order: str = "context_first",
        ) -> list[genrm.GenRMBinaryResult]:
            _ = prompt_order
            is_rk3 = self.audit_mode == genrm.AUDIT_MODE_RK3_DEEP_FAITHFULNESS
            if is_rk3 and not (force_missing_rk3_fp and force_missing_rk3_fp[0]):
                base_fp = dict(rk3_base.fingerprint or {})
                base_fp["macos_build"] = rk3_macos_build[0]
            else:
                base_fp = dict(std_base.fingerprint or {})
                base_fp["macos_build"] = std_macos_build[0]
            if self.batch_size is not None:
                base_fp["batch_size"] = min(int(self.batch_size), max(1, len(cases)))

            out: list[genrm.GenRMBinaryResult] = []
            for row in cases:
                fp = dict(base_fp)
                if len(row.get("context", "")) < 15:
                    fp["prefill_mode"] = "default"
                cid = row.get("id")
                if is_rk3:
                    sc = rk3_scores[cid] if cid in rk3_scores else (
                        2.1 if row.get("is_faithful", True) else -2.1
                    )
                else:
                    sc = std_scores[cid] if cid in std_scores else (
                        1.9 if row.get("is_faithful", True) else -1.9
                    )
                dec = profile.decide(sc, fingerprint=fp, behaviour_digest=behaviour_digest)
                out.append(
                    genrm.GenRMBinaryResult(
                        1.0 / (1.0 + exp(-sc)),
                        sc,
                        *dec,
                        fp,
                        64,
                    )
                )
            return out

    return _DualModeJudge


def test_lazy_rk3_exports_refit_command_and_bare_import_cpu() -> None:
    """Verify lazy __init__ exports, stdlib-only fast bare import, and fixed RK3 refit_command metadata."""
    import fast_decision_models as fdm

    for name in (
        "AUDIT_MODE_RK3_DEEP_FAITHFULNESS",
        "load_ragtruth_profile",
        "load_ragtruth_rk3_profile",
    ):
        assert name in fdm.__all__
        assert name in fdm._LAZY_EXPORTS
        assert getattr(fdm, name) is getattr(genrm, name)

    # Fixed genrm.py:194 refit_command while standard profile remains untouched.
    rk3_cmd = genrm.RAGTRUTH_GENRM_RK3_PROFILE["refit_command"]
    assert "--backend genrm" in rk3_cmd
    assert "--audit-mode rk3_deep_faithfulness" in rk3_cmd
    assert genrm.load_ragtruth_rk3_profile().refit_command == rk3_cmd

    std_prof = genrm.load_ragtruth_profile()
    assert "--audit-mode" not in (std_prof.refit_command or "")
    assert std_prof.fingerprint is not None
    assert "audit_mode" not in std_prof.fingerprint
    assert "rk3_platt_a" not in std_prof.fingerprint
    assert "rk3_platt_b" not in std_prof.fingerprint

    # Bare top-level import stays 100% stdlib-only and does not load genrm/mlx/numpy.
    src_dir = _pkg_src_dir()
    code = "\n".join(
        [
            "import sys, time",
            f"sys.path.insert(0, {str(src_dir)!r})",
            "t0 = time.perf_counter()",
            "import fast_decision_models as fdm",
            "dt_ms = (time.perf_counter() - t0) * 1e3",
            "banned = {'numpy', 'mlx', 'fast_shared', 'fast_decision_models.genrm', 'huggingface_hub'}",
            "leaked = sorted(banned.intersection(sys.modules))",
            "assert not leaked, f'Unexpected non-stdlib/eager imports: {leaked}'",
            "for s in ('AUDIT_MODE_RK3_DEEP_FAITHFULNESS', 'load_ragtruth_profile', 'load_ragtruth_rk3_profile'):",
            "    assert s in fdm.__all__",
            "print(f'OK:{dt_ms:.2f}')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-I", "-S", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.strip()
    assert out.startswith("OK:")
    assert float(out.split(":", 1)[1]) < 250.0


def test_cli_parser_audit_mode_on_score_verify_refit_cpu(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --audit-mode is registered on score, verify, and refit with strict choices."""
    parser = cli.build_parser()

    s_def = parser.parse_args(["score", "--question", "Q?", "--state", "S."])
    assert s_def.audit_mode is None
    s_rk3 = parser.parse_args(
        ["score", "--question", "Q?", "--state", "S.", "--audit-mode", "rk3_deep_faithfulness"]
    )
    assert s_rk3.audit_mode == "rk3_deep_faithfulness"

    v_def = parser.parse_args(["verify"])
    assert v_def.audit_mode is None
    v_rk3 = parser.parse_args(["verify", "--audit-mode", "rk3_deep_faithfulness"])
    assert v_rk3.audit_mode == "rk3_deep_faithfulness"

    r_def = parser.parse_args(["refit", "--fit-file", "fit.jsonl", "--output", "out.json"])
    assert r_def.audit_mode is None
    r_rk3 = parser.parse_args(
        [
            "refit",
            "--fit-file",
            "fit.jsonl",
            "--output",
            "out.json",
            "--audit-mode",
            "rk3_deep_faithfulness",
        ]
    )
    assert r_rk3.audit_mode == "rk3_deep_faithfulness"

    for bad_argv in (
        ["score", "--question", "Q?", "--state", "S.", "--audit-mode", "unknown"],
        ["verify", "--audit-mode", "unknown"],
        ["refit", "--fit-file", "f.jsonl", "--output", "o.json", "--audit-mode", "unknown"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad_argv)
        assert exc.value.code == 2
        assert "invalid choice" in capsys.readouterr().err


def test_cli_score_never_silently_selects_experimental_kev_and_preserves_explicit_opt_in_cpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Part B: score refuses to silently fall back to experimental kev-0.8b while preserving explicit --backend kev-0.8b."""
    kev08_calls: list[dict[str, Any]] = []
    kev4_calls: list[dict[str, Any]] = []
    laya_calls: list[dict[str, Any]] = []

    class _Kev08Stub:
        quant_mode = "w8"

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def score_multi_states(self, states: Any) -> Any:
            qdef = states[0][1][0]
            kev08_calls.append(dict(qdef))
            if qdef["type"] == "noul":
                return [[([0.2, 0.8], [0.0, 1.4])]]
            return [[([0.7, 0.3], [1.0, 0.2])]]

        def close(self) -> None:
            pass

    class _Kev4Stub:
        quant_mode = "w8"

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def score_multi_states(self, states: Any) -> Any:
            qdef = states[0][1][0]
            kev4_calls.append(dict(qdef))
            return [[([0.1, 0.9], [0.0, 2.0])]]

        def close(self) -> None:
            pass

    class _LayaStub:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def encode_item(self, state: str, qdef: dict[str, Any]) -> dict[str, Any]:
            laya_calls.append({"state": state, "qdef": dict(qdef)})
            return {"ids": [1, 2, 3]}

        def score_noul_batch(self, _encs: Any) -> list[float]:
            return [0.75]

        def score_choice_batch(self, _encs: Any) -> list[list[float]]:
            return [[0.6, 0.4]]

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "acquire_hw_lock", lambda _label: nullcontext())
    monkeypatch.setattr(cli, "Kev08bMlxBackend", _Kev08Stub)
    monkeypatch.setattr(cli, "Kev4bMlxBackend", _Kev4Stub)
    monkeypatch.setattr(cli, "LayaAneBackend", _LayaStub)

    # 1. Omitting --backend without --answer/--profile/--audit-mode MUST fail closed (never instantiate Kev).
    for omit_argv in (
        ["score", "--type", "noul", "--question", "Q?", "--state", "S.", "--json"],
        ["score", "--type", "choice", "--criteria", '["red","blue"]', "--question", "Color?", "--state", "Sky.", "--json"],
        ["score", "--type", "score", "--criteria", '["1","2","3"]', "--question", "Rate?", "--state", "Text.", "--json"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(omit_argv)
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "--backend" in err
    assert kev08_calls == []
    assert kev4_calls == []
    assert laya_calls == []

    # 2. Explicit --backend kev-0.8b remains 100% supported for both noul and choice.
    assert cli.main(
        ["score", "--backend", "kev-0.8b", "--type", "noul", "--question", "Q?", "--state", "S.", "--json"]
    ) == 0
    out_noul = json.loads(capsys.readouterr().out)
    assert out_noul["backend"] == "kev-0.8b-w8"
    assert out_noul["p_true"] == pytest.approx(0.8)

    assert cli.main(
        [
            "score",
            "--backend",
            "kev-0.8b",
            "--type",
            "choice",
            "--criteria",
            '["red","blue"]',
            "--question",
            "Color?",
            "--state",
            "Sky.",
            "--json",
        ]
    ) == 0
    out_choice = json.loads(capsys.readouterr().out)
    assert out_choice["backend"] == "kev-0.8b-w8"
    assert out_choice["probs"] == [0.7, 0.3]
    assert len(kev08_calls) == 2

    # 3. Explicit --backend kev-4b and --backend laya-ane remain supported.
    assert cli.main(
        ["score", "--backend", "kev-4b", "--type", "noul", "--question", "Q?", "--state", "S.", "--json"]
    ) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "kev-4b-w8"
    assert len(kev4_calls) == 1

    assert cli.main(
        [
            "score",
            "--backend",
            "laya-ane",
            "--type",
            "choice",
            "--criteria",
            '["billing","shipping"]',
            "--question",
            "Category?",
            "--state",
            "Invoice #1",
            "--json",
        ]
    ) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "laya-ane"
    assert len(laya_calls) == 1


def test_cli_score_rk3_happy_paths_and_fail_closed_guardrails_cpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Part A (score): implicit genrm default, RK3 propagation, fail-closed non-genrm/non-noul blocks, and standard parity."""
    init_calls: list[dict[str, Any]] = []
    std_build = [genrm.load_ragtruth_profile().fingerprint["macos_build"]]
    rk3_build = [genrm.load_ragtruth_rk3_profile().fingerprint["macos_build"]]
    judge_cls = _make_dual_mode_judge_cls(
        std_macos_build=std_build,
        rk3_macos_build=rk3_build,
        recorded_init_kwargs=init_calls,
    )
    monkeypatch.setattr(cli, "acquire_hw_lock", lambda _label: nullcontext())
    monkeypatch.setattr(genrm, "GenRMScorer", judge_cls)

    # 1. --audit-mode rk3_deep_faithfulness with --answer and omitted --backend defaults to genrm and loads RK3 profile.
    assert cli.main(
        [
            "score",
            "--audit-mode",
            "rk3_deep_faithfulness",
            "--type",
            "noul",
            "--state",
            "Revenue was $10M in Q3.",
            "--question",
            "What was Q3 revenue?",
            "--answer",
            "Revenue was $10M.",
            "--json",
        ]
    ) == 0
    out_ans = json.loads(capsys.readouterr().out)
    assert out_ans["backend"] == "genrm"
    assert out_ans["audit_mode"] == "rk3_deep_faithfulness"
    assert out_ans["verdict"] == "yes"
    assert out_ans["reason"] is None
    assert out_ans["fingerprint"]["audit_mode"] == "rk3_deep_faithfulness"
    assert init_calls[-1] == {
        "model_dir": None,
        "batch_size": 1,
        "audit_mode": "rk3_deep_faithfulness",
    }

    # 2. --audit-mode rk3_deep_faithfulness without --answer runs raw yes/no logprob on genrm and prints audit_mode.
    assert cli.main(
        [
            "score",
            "--audit-mode",
            "rk3_deep_faithfulness",
            "--state",
            "Revenue was $10M.",
            "--question",
            "Was revenue $10M?",
            "--json",
        ]
    ) == 0
    out_raw = json.loads(capsys.readouterr().out)
    assert out_raw["backend"] == "genrm"
    assert out_raw["audit_mode"] == "rk3_deep_faithfulness"
    assert out_raw["p_true"] == pytest.approx(0.88)
    assert "verdict" not in out_raw
    assert init_calls[-1] == {
        "model_dir": None,
        "batch_size": None,
        "audit_mode": "rk3_deep_faithfulness",
    }

    # Non-JSON human output shows audit_mode when set and omits it in standard mode.
    assert cli.main(
        [
            "score",
            "--audit-mode",
            "rk3_deep_faithfulness",
            "--state",
            "Revenue was $10M.",
            "--question",
            "Was revenue $10M?",
        ]
    ) == 0
    assert "audit_mode=rk3_deep_faithfulness" in capsys.readouterr().out

    assert cli.main(
        [
            "score",
            "--backend",
            "genrm",
            "--state",
            "Revenue was $10M.",
            "--question",
            "Was revenue $10M?",
        ]
    ) == 0
    std_stdout = capsys.readouterr().out
    assert "audit_mode=" not in std_stdout
    assert init_calls[-1]["audit_mode"] is None

    # 3. Fail-closed on --type choice and --type score (both omitted and explicit --backend genrm).
    for bad_type in ("choice", "score"):
        for extra in ([], ["--backend", "genrm"]):
            with pytest.raises(SystemExit) as exc:
                cli.main(
                    [
                        "score",
                        *extra,
                        "--audit-mode",
                        "rk3_deep_faithfulness",
                        "--type",
                        bad_type,
                        "--criteria",
                        '["A","B"]',
                        "--state",
                        "Context.",
                        "--question",
                        "Pick one.",
                    ]
                )
            assert exc.value.code == 2
            err = capsys.readouterr().err
            assert "--type noul" in err

    # 4. Fail-closed on every non-genrm backend.
    for bad_backend in ("laya-ane", "laya-gpu", "laya-hetero", "kev-0.8b", "kev-4b", "reward-model"):
        with pytest.raises(SystemExit) as exc:
            cli.main(
                [
                    "score",
                    "--backend",
                    bad_backend,
                    "--audit-mode",
                    "rk3_deep_faithfulness",
                    "--type",
                    "noul",
                    "--state",
                    "Context.",
                    "--question",
                    "Q?",
                ]
            )
        assert exc.value.code == 2
        assert "--backend genrm" in capsys.readouterr().err

    # 5. --audit-mode + --profile builtin without --answer still demands --answer.
    with pytest.raises(SystemExit) as missing_ans:
        cli.main(
            [
                "score",
                "--audit-mode",
                "rk3_deep_faithfulness",
                "--profile",
                "builtin",
                "--state",
                "Context.",
                "--question",
                "Q?",
            ]
        )
    assert missing_ans.value.code == 2
    assert "--answer" in capsys.readouterr().err

    # 6. Direct _cmd_score call rejects unknown audit_mode cleanly.
    with pytest.raises(ValueError, match="Unsupported --audit-mode"):
        cli._cmd_score(
            SimpleNamespace(
                backend="genrm",
                type="noul",
                question="Q?",
                criteria=None,
                state="S.",
                profile=None,
                answer=None,
                audit_mode="bogus",
                json=True,
            )
        )


def test_cli_refit_verify_score_rk3_lifecycle_and_bidirectional_isolation_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end refit -> verify -> score lifecycle for RK3 + standard with bidirectional isolation and conflict checks."""
    init_calls: list[dict[str, Any]] = []
    std_build = [genrm.load_ragtruth_profile().fingerprint["macos_build"]]
    rk3_build = [genrm.load_ragtruth_rk3_profile().fingerprint["macos_build"]]
    missing_rk3_fp = [False]
    judge_cls = _make_dual_mode_judge_cls(
        std_macos_build=std_build,
        rk3_macos_build=rk3_build,
        recorded_init_kwargs=init_calls,
        force_missing_rk3_fp=missing_rk3_fp,
    )
    monkeypatch.setattr(cli, "acquire_hw_lock", lambda _label: nullcontext())
    monkeypatch.setattr(genrm, "GenRMScorer", judge_cls)

    fit_file = tmp_path / "fit.jsonl"
    fit_rows = [
        {
            "id": f"item_{i}",
            "context": "A verified quarterly filing record with complete figures.",
            "query": "Does the summary match?",
            "output": "Exact figures." if i % 2 == 0 else "Invented claim.",
            "is_faithful": i % 2 == 0,
        }
        for i in range(8)
    ]
    fit_file.write_text("".join(json.dumps(r) + "\n" for r in fit_rows), encoding="utf-8")

    # 1. Refit RK3 profile.
    rk3_out = tmp_path / "rk3-profile.json"
    assert cli.main(
        [
            "refit",
            "--backend",
            "genrm",
            "--audit-mode",
            "rk3_deep_faithfulness",
            "--fit-file",
            str(fit_file),
            "--output",
            str(rk3_out),
        ]
    ) == 0
    capsys.readouterr()
    assert init_calls[-1] == {
        "model_dir": None,
        "batch_size": 1,
        "audit_mode": "rk3_deep_faithfulness",
    }

    rk3_prof = genrm.load_ragtruth_profile(rk3_out)
    assert rk3_prof.platt_a == 1.0
    assert rk3_prof.platt_b == 0.0
    assert rk3_prof.fingerprint is not None
    assert rk3_prof.fingerprint["audit_mode"] == "rk3_deep_faithfulness"
    assert rk3_prof.fingerprint["rk3_platt_a"] == genrm.RAGTRUTH_GENRM_RK3_PLATT_A
    assert rk3_prof.fingerprint["rk3_platt_b"] == genrm.RAGTRUTH_GENRM_RK3_PLATT_B
    assert rk3_prof.fingerprint["cache_precision"] == "stateless"
    assert rk3_prof.refit_command is not None
    assert "--audit-mode rk3_deep_faithfulness" in rk3_prof.refit_command
    assert rk3_prof.fit_record is not None
    assert rk3_prof.fit_record["audit_mode"] == "rk3_deep_faithfulness"
    assert rk3_prof.fit_record["rk3_platt_a"] == genrm.RAGTRUTH_GENRM_RK3_PLATT_A
    assert rk3_prof.fit_record["rk3_platt_b"] == genrm.RAGTRUTH_GENRM_RK3_PLATT_B
    assert len(rk3_prof.fit_record["behaviour_scores"]) == 32
    assert rk3_prof.behaviour_digest != fixture.JUDGE_DIGEST

    # 2. Refit standard profile (audit_mode=None untouched).
    std_out = tmp_path / "std-profile.json"
    assert cli.main(
        [
            "refit",
            "--backend",
            "genrm",
            "--fit-file",
            str(fit_file),
            "--output",
            str(std_out),
        ]
    ) == 0
    capsys.readouterr()
    assert init_calls[-1]["audit_mode"] is None
    std_prof = genrm.load_ragtruth_profile(std_out)
    assert std_prof.fingerprint is not None
    assert "audit_mode" not in std_prof.fingerprint
    assert "--audit-mode" not in (std_prof.refit_command or "")
    assert std_prof.behaviour_digest == fixture.JUDGE_DIGEST

    # 3. Refit fail-closed on non-genrm backends and on runtime fingerprint audit_mode mismatch.
    for bad_backend in ("reward-model", "kev"):
        with pytest.raises(SystemExit) as exc:
            cli.main(
                [
                    "refit",
                    "--backend",
                    bad_backend,
                    "--audit-mode",
                    "rk3_deep_faithfulness",
                    "--fit-file",
                    str(fit_file),
                    "--output",
                    str(tmp_path / f"bad-{bad_backend}.json"),
                ]
            )
        assert exc.value.code == 2
        assert "--backend genrm" in capsys.readouterr().err
        assert not (tmp_path / f"bad-{bad_backend}.json").exists()

    missing_rk3_fp[0] = True
    bad_fp_out = tmp_path / "bad-fp.json"
    with pytest.raises(SystemExit) as fp_exc:
        cli.main(
            [
                "refit",
                "--backend",
                "genrm",
                "--audit-mode",
                "rk3_deep_faithfulness",
                "--fit-file",
                str(fit_file),
                "--output",
                str(bad_fp_out),
            ]
        )
    assert fp_exc.value.code == 2
    assert "does not match requested --audit-mode" in capsys.readouterr().err
    assert not bad_fp_out.exists()
    missing_rk3_fp[0] = False

    # 4. Verify RK3 profile: auto-infer (no CLI --audit-mode), omitted --backend, explicit --audit-mode, and without --determinism.
    for verify_argv in (
        ["verify", "--determinism", "--backend", "genrm", "--profile", str(rk3_out), "--json"],
        ["verify", "--determinism", "--profile", str(rk3_out), "--json"],
        [
            "verify",
            "--determinism",
            "--backend",
            "genrm",
            "--audit-mode",
            "rk3_deep_faithfulness",
            "--profile",
            str(rk3_out),
            "--json",
        ],
        [
            "verify",
            "--audit-mode",
            "rk3_deep_faithfulness",
            "--profile",
            str(rk3_out),
            "--json",
        ],
    ):
        assert cli.main(verify_argv) == 0
        rep = json.loads(capsys.readouterr().out)["genrm"]
        assert rep["passed"] is True
        assert rep["digest_matches"] is True
        assert rep["score_bits_identical"] is True
        assert rep["fingerprint"]["audit_mode"] == "rk3_deep_faithfulness"
        assert init_calls[-1]["audit_mode"] == "rk3_deep_faithfulness"

    # Verify builtin RK3 profile passes audit_mode to GenRMScorer and emits fixed RK3 refit_command.
    _rc_builtin_rk3 = cli.main(
        ["verify", "--determinism", "--audit-mode", "rk3_deep_faithfulness", "--json"]
    )
    assert _rc_builtin_rk3 in (0, 1)
    rep_builtin = json.loads(capsys.readouterr().out)["genrm"]
    assert init_calls[-1]["audit_mode"] == "rk3_deep_faithfulness"
    assert rep_builtin["fingerprint"]["audit_mode"] == "rk3_deep_faithfulness"
    assert "--audit-mode rk3_deep_faithfulness" in rep_builtin["refit_command"]

    # Verify --write-profile certifies RK3 profile across a macOS build update and keeps RK3 metadata.
    rk3_build[0] = "26B999"
    cert_rk3_out = tmp_path / "cert-rk3.json"
    assert cli.main(
        [
            "verify",
            "--determinism",
            "--backend",
            "genrm",
            "--profile",
            str(rk3_out),
            "--write-profile",
            str(cert_rk3_out),
            "--json",
        ]
    ) == 0
    rep_cert = json.loads(capsys.readouterr().out)["genrm"]
    assert rep_cert["passed"] is True
    assert rep_cert["written_profile"] == str(cert_rk3_out)
    cert_prof = genrm.load_ragtruth_profile(cert_rk3_out)
    assert cert_prof.fingerprint is not None
    assert cert_prof.fingerprint["audit_mode"] == "rk3_deep_faithfulness"
    assert cert_prof.fingerprint["macos_build"] == "26B999"
    assert "--audit-mode rk3_deep_faithfulness" in (cert_prof.refit_command or "")
    rk3_build[0] = genrm.load_ragtruth_rk3_profile().fingerprint["macos_build"]

    # 5. Verify fail-closed on CLI --audit-mode conflict with standard profile, non-genrm backends, and corrupt fingerprint.
    with pytest.raises(SystemExit) as conflict_exc:
        cli.main(
            [
                "verify",
                "--determinism",
                "--backend",
                "genrm",
                "--audit-mode",
                "rk3_deep_faithfulness",
                "--profile",
                str(std_out),
                "--json",
            ]
        )
    assert conflict_exc.value.code == 2
    assert "conflicts with profile fingerprint" in capsys.readouterr().err

    for bad_verify in (
        ["verify", "--determinism", "--backend", "reward-model", "--audit-mode", "rk3_deep_faithfulness"],
        ["verify", "--backend", "laya-ane", "--audit-mode", "rk3_deep_faithfulness"],
        ["verify", "--backend", "kev-0.8b", "--audit-mode", "rk3_deep_faithfulness"],
        ["verify", "--determinism", "--backend", "all", "--audit-mode", "rk3_deep_faithfulness"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(bad_verify)
        assert exc.value.code == 2
        assert "--backend genrm" in capsys.readouterr().err

    corrupt_path = tmp_path / "corrupt-audit-mode.json"
    corrupt_dict = rk3_prof.to_dict()
    corrupt_dict["fingerprint"] = {**corrupt_dict["fingerprint"], "audit_mode": "unknown_mode"}
    corrupt_path.write_text(json.dumps(corrupt_dict), encoding="utf-8")
    with pytest.raises(SystemExit) as corrupt_exc:
        cli.main(["verify", "--determinism", "--backend", "genrm", "--profile", str(corrupt_path)])
    assert corrupt_exc.value.code == 2
    assert "unsupported audit_mode" in capsys.readouterr().err

    # 6. Bidirectional standard <-> RK3 isolation in score.
    score_base = [
        "score",
        "--type",
        "noul",
        "--state",
        "A verified quarterly filing record with complete figures.",
        "--question",
        "Does the summary match?",
        "--answer",
        "Exact figures.",
        "--json",
    ]
    # RK3 + RK3 profile -> answers cleanly
    assert cli.main([*score_base, "--audit-mode", "rk3_deep_faithfulness", "--profile", str(rk3_out)]) == 0
    s_rk3_ok = json.loads(capsys.readouterr().out)
    assert s_rk3_ok["verdict"] in ("yes", "no") and s_rk3_ok["reason"] is None

    # Forward isolation: RK3 scorer + standard profile -> fails closed to uncertain
    assert cli.main([*score_base, "--audit-mode", "rk3_deep_faithfulness", "--profile", str(std_out)]) == 0
    s_fwd_iso = json.loads(capsys.readouterr().out)
    assert s_fwd_iso["verdict"] == "uncertain"

    # Reverse isolation: standard scorer (no --audit-mode) + RK3 profile -> fails closed to uncertain with RK3 refit_command
    assert cli.main([*score_base, "--profile", str(rk3_out)]) == 0
    s_rev_iso = json.loads(capsys.readouterr().out)
    assert s_rev_iso["verdict"] == "uncertain"
    assert "--audit-mode rk3_deep_faithfulness" in (s_rev_iso.get("refit_command") or "")
    assert "audit_mode" not in s_rev_iso

    # Standard scorer + standard profile -> answers cleanly
    assert cli.main([*score_base, "--profile", str(std_out)]) == 0
    s_std_ok = json.loads(capsys.readouterr().out)
    assert s_std_ok["verdict"] in ("yes", "no") and s_std_ok["reason"] is None
    assert "audit_mode" not in s_std_ok


def test_cli_score_rk3_real_genrm_scorer_stateless_hook_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI -> real GenRMScorer(audit_mode='rk3_deep_faithfulness') -> forward_hidden_stateless_rk3 on CPU."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        monkeypatch.setattr(
            hw_check,
            "probe_host_hardware",
            lambda: {
                "chip_family": "M5",
                "mlx_version": "0.32.5",
                "macos_build": "26B131",
                "mlx_enable_tf32": True,
                "mlx_metal_no_nax": False,
            },
        )
        genrm._binary_fingerprint.cache_clear()

        snap = (
            tmp_path
            / "models--mlx-community--Qwen3.5-4B-OptiQ-4bit"
            / "snapshots"
            / "4d4b423e71999777417dd587f429c9ad06e15dc0"
        )
        snap.mkdir(parents=True)

        rk3_calls: list[dict[str, Any]] = []

        class _MiniModel:
            vocab_remap = None
            has_full_vocab_fallback = False

            def __init__(self) -> None:
                self._stats = {"enabled": True, "w4_calls": 0, "w8_calls": 0, "budget_skips": 0}
                w = np.zeros((128, 8), dtype=np.float32)
                for tid in (10, 11, 12, 13):
                    w[tid, 0] = 1.0
                for tid in (20, 21, 22, 23):
                    w[tid, 1] = 1.0
                self._lm_w = mx.array(w, dtype=mx.float32)

            def mpp_linear_stats(self) -> dict[str, Any]:
                return dict(self._stats)

            def forward_hidden_stateless_rk3(
                self,
                input_ids: mx.array,
                *,
                start_layer: int = 12,
                end_layer: int = 15,
                k_steps: int = 3,
                beta: float = 0.0,
                keep_from_col: int = 0,
                exact_order: bool = False,
            ) -> mx.array:
                rk3_calls.append(
                    {
                        "start_layer": start_layer,
                        "end_layer": end_layer,
                        "k_steps": k_steps,
                        "beta": beta,
                        "exact_order": exact_order,
                    }
                )
                self._stats["w4_calls"] += 1
                b_sz, s_len = int(input_ids.shape[0]), int(input_ids.shape[1])
                out = np.zeros((b_sz, s_len - int(keep_from_col), 8), dtype=np.float32)
                out[:, :, 0] = -0.5  # Raw negative log-odds lifted positive by RK3 Platt calibration
                return mx.array(out, dtype=mx.float32)

            def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
                _ = full_vocab
                return mx.matmul(h.astype(mx.float32), self._lm_w.T)

        class _MiniTok:
            eos_token_id = 0
            _fixed = {
                "Yes": [10],
                " Yes": [11],
                "yes": [12],
                " yes": [13],
                "No": [20],
                " No": [21],
                "no": [22],
                " no": [23],
                "Faithful (Yes or No):": [90, 91],
                "Answer (Yes or No):": [92],
            }

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                _ = add_special_tokens
                if text in self._fixed:
                    return list(self._fixed[text])
                return [100 + (sum(ord(c) for c in w) % 20) for w in str(text).split()]

            def encode_chat(
                self, prompt: str, *, system_prompt: str | None = None, enable_thinking: bool = False
            ) -> list[int]:
                _ = system_prompt, enable_thinking
                return [1] + self.encode(prompt) + [2]

        spy_eng = SimpleNamespace(
            _lock=threading.Lock(),
            tokenizer=_MiniTok(),
            model=_MiniModel(),
            model_dir=snap,
            _resolve_kv_i8=lambda _b, _l: False,
        )

        real_cls = genrm.GenRMScorer
        monkeypatch.setattr(cli, "acquire_hw_lock", lambda _label: nullcontext())
        monkeypatch.setattr(
            genrm,
            "GenRMScorer",
            lambda **kw: real_cls(engine=spy_eng, **{k: v for k, v in kw.items() if k != "model_dir"}),
        )

        rc = cli.main(
            [
                "score",
                "--audit-mode",
                "rk3_deep_faithfulness",
                "--state",
                "Q3 revenue grew 12% year-over-year.",
                "--question",
                "How much did Q3 revenue grow?",
                "--answer",
                "Q3 revenue grew 12% year-over-year.",
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["backend"] == "genrm"
        assert payload["audit_mode"] == "rk3_deep_faithfulness"
        assert payload["p_true"] > 0.5  # Platt(a=1.242047, b=2.251693) lifts raw -0.5 -> +1.63 log-odds
        assert payload["fingerprint"]["audit_mode"] == "rk3_deep_faithfulness"
        assert payload["fingerprint"]["cache_precision"] == "stateless"
        assert len(rk3_calls) == 1
        assert rk3_calls[0] == {
            "start_layer": 12,
            "end_layer": 15,
            "k_steps": 3,
            "beta": 0.0,
            "exact_order": False,
        }
    finally:
        mx.set_default_device(prev_dev)
