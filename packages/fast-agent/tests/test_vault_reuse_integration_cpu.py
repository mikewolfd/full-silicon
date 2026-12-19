"""Pure-CPU integration tests for `SealedHoldoutVault` & certified REUSE budget wiring (`fs-ejuy`).

Covers:
- Declarative `holdout_vault` / `reuse_budget` manifest parsing, alias validation, symlink rejection,
  raw-key rejection, strict non-bool int & finite float guards, and certified REUSE validation.
- Backward-compatible `evidence.input_digest` when `holdout_vault` is unset (cryptographically pinned).
- `DagRunner` preflight integrity verification, tamper/corruption fail-closed, preflight & mid-run
  Protocol A (`halt_on_k`) and Protocol B (`continue_after_k`) REUSE hard-halts, `STATE.md`
  `holdout_tallies` rendering (< 50 lines even on 40-node DAGs), `RunSummary.holdout_status`,
  `DAG_COMPLETE` event emission, and zero secret/plaintext leaks across every run artifact.
- CLI integration for `validate`, `run`, `status`, and `vault {status, budget, seal}`.
- Pure Python 3.12+ stdlib ONLY (`non_stdlib == []`) and `< 10 ms` bare `python3 -S` import latency.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
from typing import Any

import pytest

from fast_agent.beacons import BeaconStore, atomic_write_text
from fast_agent.cli import main as cli_main
from fast_agent.evidence import input_digest
from fast_agent.models import (
    DagValidationError,
    ExecTag,
    HoldoutVaultConfig,
    ReuseBudgetConfig,
    load_dag_spec,
)
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.runner import DagRunner
from fast_agent.tournament import ReuseBudgetExhaustedError, SealedHoldoutVault

# Cryptographically pinned pre-holdout input_digest for a canonical manifest with empty skill lists.
_PRE_PROMOTE_CANONICAL_DIGEST = "ada4d3abcb5ecb25de685c357a9862828e16c3b3904739f0061513f9263966f8"


def _base_manifest(
    tmp_path: Path,
    *,
    run_name: str = "run",
    nodes: list[dict[str, Any]] | None = None,
    lanes: list[dict[str, Any]] | None = None,
    holdout_vault: dict[str, Any] | None = None,
    reuse_budget: dict[str, Any] | None = None,
    add_dirs: list[str] | None = None,
) -> dict[str, Any]:
    node_list = nodes or [
        {"id": "N1", "lane": "L0", "prompt_text": "do N1", "review_enabled": False},
    ]
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    doc: dict[str, Any] = {
        "name": f"dag-{run_name}",
        "repo_dir": str(repo),
        "run_dir": str(tmp_path / run_name),
        "add_dirs": add_dirs or [],
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "nodes": node_list,
    }
    if lanes is not None:
        doc["lanes"] = lanes
    elif not any("variants" in n for n in node_list):
        doc["lanes"] = [{"id": "L0", "nodes": [n["id"] for n in node_list]}]
    if holdout_vault is not None:
        doc["holdout_vault"] = holdout_vault
    if reuse_budget is not None:
        doc["reuse_budget"] = reuse_budget
    return doc


def _read_events(run_dir: Path) -> list[dict[str, Any]]:
    ep = run_dir / "events.jsonl"
    if not ep.is_file():
        return []
    return [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------ 1. Manifest Validation & Backward-Compatible Digest


def test_manifest_validation_holdout_vault_and_reuse_budget(tmp_path: Path) -> None:
    vdir = tmp_path / "vault"
    vdir.mkdir()
    key_file = tmp_path / "vault.key"
    key_file.write_bytes(b"k" * 32)

    # Valid certified REUSE config via nested reuse_budget + key_env
    spec = load_dag_spec(
        _base_manifest(
            tmp_path,
            holdout_vault={
                "vault_dir": str(vdir),
                "key_env": "TEST_HOLDOUT_KEY",
                "partition": "holdout",
                "fail_closed": True,
                "reuse_budget": {
                    "n_items": 400,
                    "eps": 0.08,
                    "delta": 0.05,
                    "sigma2": 0.05,
                    "max_promotions": 3,
                    "protocol": "halt_on_k",
                    "bits_per_query": 1,
                    "value_range": 2.0,
                    "binary_paired": False,
                },
            },
        ),
        base_dir=tmp_path,
    )
    assert isinstance(spec.holdout_vault, HoldoutVaultConfig)
    assert isinstance(spec.reuse_budget, ReuseBudgetConfig)
    assert spec.holdout_vault.vault_dir == vdir.resolve()
    assert spec.holdout_vault.key_env == "TEST_HOLDOUT_KEY"
    assert spec.holdout_vault.key_source == "env:TEST_HOLDOUT_KEY"
    assert spec.holdout_vault.partition == "holdout"
    assert spec.holdout_vault.fail_closed is True
    cb = spec.reuse_budget.compute_certified_budget()
    assert cb is not None and cb.certified_max_queries == 59 and cb.winning_bound == "bennett"

    # Valid key_file + top-level reuse_budget + binary_paired=True + reserve partition
    spec2 = load_dag_spec(
        _base_manifest(
            tmp_path,
            holdout_vault={"vault_dir": str(vdir), "key_file": str(key_file), "partition": "reserve"},
            reuse_budget={
                "n_items": 200,
                "eps": 0.10,
                "delta": 0.05,
                "sigma2": 0.05,
                "max_promotions": 3,
                "binary_paired": True,
            },
        ),
        base_dir=tmp_path,
    )
    assert spec2.holdout_vault is not None
    assert spec2.holdout_vault.key_file == key_file.resolve()
    assert spec2.holdout_vault.partition == "reserve"
    assert spec2.reuse_budget is not None
    cb2 = spec2.reuse_budget.compute_certified_budget()
    assert cb2 is not None and cb2.certified_max_queries == 188 and cb2.winning_bound == "trinomial_exact"

    # Reject raw key material in manifest!
    for bad_key in ("secret_key", "key", "hmac_key", "raw_key", "vault_key", "secret"):
        with pytest.raises(DagValidationError, match="NEVER store raw vault keys"):
            load_dag_spec(
                _base_manifest(tmp_path, holdout_vault={"vault_dir": str(vdir), bad_key: "leaked-secret"}),
                base_dir=tmp_path,
            )

    # Reject both key_env and key_file
    with pytest.raises(DagValidationError, match="at most one"):
        load_dag_spec(
            _base_manifest(
                tmp_path,
                holdout_vault={"vault_dir": str(vdir), "key_env": "TEST_KEY", "key_file": str(key_file)},
            ),
            base_dir=tmp_path,
        )

    # Reject symlink vault_dir, symlink intermediate component, and symlink key_file
    real_outside = tmp_path / "real_outside"
    real_outside.mkdir()
    sym_vault = tmp_path / "sym_vault"
    sym_vault.symlink_to(real_outside)
    with pytest.raises(DagValidationError, match="symlink"):
        load_dag_spec(_base_manifest(tmp_path, holdout_vault={"vault_dir": str(sym_vault)}), base_dir=tmp_path)

    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_outside)
    with pytest.raises(DagValidationError, match="symlink"):
        load_dag_spec(
            _base_manifest(tmp_path, holdout_vault={"vault_dir": str(sym_parent / "sub")}),
            base_dir=tmp_path,
            check_files=False,
        )

    sym_key = tmp_path / "sym_key"
    sym_key.symlink_to(key_file)
    with pytest.raises(DagValidationError, match="symlink"):
        load_dag_spec(
            _base_manifest(tmp_path, holdout_vault={"vault_dir": str(vdir), "key_file": str(sym_key)}),
            base_dir=tmp_path,
        )

    # Reject vault_dir exposed via add_dirs
    with pytest.raises(DagValidationError, match="add_dirs"):
        load_dag_spec(
            _base_manifest(tmp_path, holdout_vault={"vault_dir": str(vdir)}, add_dirs=[str(vdir)]),
            base_dir=tmp_path,
        )

    # Reject strict type & parameter violations (bool-as-int, NaN/Inf, invalid partition, typos, bad protocol)
    invalid_cases: list[dict[str, Any]] = [
        {"vault_dir": str(vdir), "partition": "staging"},
        {"vault_dir": str(vdir), "key_env": "BAD-ENV-NAME"},
        {"vault_dir": str(vdir), "max_promotion": 3},  # typo guard
        {"vault_dir": str(vdir), "max_promotions": True},
        {"vault_dir": str(vdir), "max_queries": False},
        {"vault_dir": str(vdir), "max_promotions": 0, "protocol": "halt_on_k"},
        {"vault_dir": str(vdir), "max_queries": 0},
        {"vault_dir": str(vdir), "max_queries": 2.5},
        {"vault_dir": str(vdir), "n_items": 200},  # missing eps + max_promotions
        {"vault_dir": str(vdir), "n_items": 200, "eps": float("nan"), "max_promotions": 2},
        {"vault_dir": str(vdir), "n_items": 200, "eps": float("inf"), "max_promotions": 2},
        {"vault_dir": str(vdir), "n_items": 200, "eps": 0.1, "max_promotions": 2, "binary_paired": True},  # needs sigma2
        {"vault_dir": str(vdir), "n_items": 200, "eps": 0.1, "sigma2": 0.05, "max_promotions": 2, "binary_paired": True, "continuous_scores": True},
        {"vault_dir": str(vdir), "protocol": "invalid_proto"},
        {"vault_dir": str(vdir), "fail_closed": "yes"},
    ]
    for bad_hv in invalid_cases:
        with pytest.raises(DagValidationError):
            load_dag_spec(_base_manifest(tmp_path, holdout_vault=bad_hv), base_dir=tmp_path)

    # Reject top-level reuse_budget without holdout_vault
    with pytest.raises(DagValidationError, match="requires a 'holdout_vault'"):
        load_dag_spec(_base_manifest(tmp_path, reuse_budget={"max_promotions": 2}), base_dir=tmp_path)


def test_input_digest_backward_compatible_when_holdout_vault_unset(tmp_path: Path) -> None:
    """Non-vaulted DAG input_digest stays 100% byte-for-byte identical to pre-holdout pinned digest."""
    base = Path("/nonexistent_pre_promote_base")
    canonical_doc = {
        "name": "pre-promote-compat-dag",
        "repo_dir": "/nonexistent_pre_promote_base/repo",
        "run_dir": "/nonexistent_pre_promote_base/run",
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []},
            "reviewer": {
                "provider": "mock",
                "model": "gemini-4-neon-high",
                "mode": "read-only",
                "skills": [],
                "lens_skills": [],
            },
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1"}],
    }
    spec_legacy = load_dag_spec(canonical_doc, base_dir=base, check_files=False)
    assert spec_legacy.holdout_vault is None
    assert input_digest(spec_legacy) == _PRE_PROMOTE_CANONICAL_DIGEST

    # Setting holdout_vault DOES participate in input_digest (changes resume identity if policy edited).
    vdir = tmp_path / "v"
    vdir.mkdir()
    doc_v1 = {**canonical_doc, "holdout_vault": {"vault_dir": str(vdir), "max_promotions": 2}}
    doc_v2 = {**canonical_doc, "holdout_vault": {"vault_dir": str(vdir), "max_promotions": 5}}
    d1 = input_digest(load_dag_spec(doc_v1, base_dir=base, check_files=False))
    d2 = input_digest(load_dag_spec(doc_v2, base_dir=base, check_files=False))
    assert d1 != _PRE_PROMOTE_CANONICAL_DIGEST
    assert d1 != d2


# ------------------------------------------------------------------ 2. Preflight Integrity & Corruption Fail-Closed


def test_runner_fails_closed_on_corrupted_tampered_or_wrong_key_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "SUPER_SECRET_VAULT_KEY_987654321"
    monkeypatch.setenv("TEST_VAULT_KEY_CORRUPT", secret_val)
    vdir = tmp_path / "vault_tamper"
    vault = SealedHoldoutVault(vdir, secret_key=secret_val.encode("utf-8"))
    vault.seal("item1.json", b'{"secret_answer": "DO_NOT_LEAK_42"}', partition="holdout")

    calls: list[str] = []

    def _never_run(req: ProviderRequest) -> ProviderResult:
        calls.append(req.node_id)
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s", final_text="ok")

    # 1. Tamper with 1 byte of sealed ciphertext -> fail closed BEFORE any node executes!
    sealed_p = vdir / "item1.json.sealed"
    buf = bytearray(sealed_p.read_bytes())
    buf[0] ^= 0xFF
    sealed_p.write_bytes(bytes(buf))

    spec_tamper = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_name="run_tamper",
            holdout_vault={"vault_dir": str(vdir), "key_env": "TEST_VAULT_KEY_CORRUPT", "max_promotions": 2},
        ),
        base_dir=tmp_path,
    )
    runner = DagRunner(spec_tamper, backend=MockProviderBackend(_never_run), poll_interval_s=0.02)
    with pytest.raises(DagValidationError, match="integrity verification failed|HMAC tamper"):
        runner.run(install_signals=False)
    assert calls == []
    events = _read_events(tmp_path / "run_tamper")
    assert any(ev["kind"] == "HOLDOUT_VAULT_ERROR" for ev in events)
    # Secret key & plaintext MUST NOT appear in events!
    raw_events = (tmp_path / "run_tamper" / "events.jsonl").read_text(encoding="utf-8")
    assert secret_val not in raw_events
    assert "DO_NOT_LEAK_42" not in raw_events

    # 2. Restore valid ciphertext, then pass WRONG key_env value -> fail closed!
    buf[0] ^= 0xFF
    sealed_p.write_bytes(bytes(buf))
    monkeypatch.setenv("TEST_VAULT_KEY_CORRUPT", "WRONG_KEY_MATERIAL")
    spec_wrong_key = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_name="run_wrong_key",
            holdout_vault={"vault_dir": str(vdir), "key_env": "TEST_VAULT_KEY_CORRUPT"},
        ),
        base_dir=tmp_path,
    )
    with pytest.raises(DagValidationError, match="HMAC tamper"):
        DagRunner(spec_wrong_key, backend=MockProviderBackend(_never_run), poll_interval_s=0.02).run(
            install_signals=False
        )
    assert calls == []

    # 3. Unset key_env -> fail closed!
    monkeypatch.delenv("TEST_VAULT_KEY_CORRUPT")
    spec_missing_env = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_name="run_missing_env",
            holdout_vault={"vault_dir": str(vdir), "key_env": "TEST_VAULT_KEY_CORRUPT"},
        ),
        base_dir=tmp_path,
    )
    with pytest.raises(DagValidationError, match="unset or empty"):
        DagRunner(spec_missing_env, backend=MockProviderBackend(_never_run), poll_interval_s=0.02).run(
            install_signals=False
        )
    assert calls == []

    # 4. NaN inside vault_manifest.json -> fail closed!
    vdir_nan = tmp_path / "vault_nan"
    vdir_nan.mkdir()
    (vdir_nan / "vault_manifest.json").write_text('{"fixtures": {}, "reuse_budget": {"total_queries_spent": NaN}}', encoding="utf-8")
    spec_nan = load_dag_spec(
        _base_manifest(tmp_path, run_name="run_nan", holdout_vault={"vault_dir": str(vdir_nan)}),
        base_dir=tmp_path,
    )
    with pytest.raises(DagValidationError, match="RFC 8259|NaN"):
        DagRunner(spec_nan, backend=MockProviderBackend(_never_run), poll_interval_s=0.02).run(install_signals=False)
    assert calls == []


# ------------------------------------------------------------------ 3. Preflight & Mid-Run REUSE Budget Hard-Halts


def test_runner_preflight_hard_halt_on_exhausted_reuse_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "PREFLIGHT_SECRET_KEY_XYZ"
    monkeypatch.setenv("TEST_PREFLIGHT_VAULT_KEY", secret_val)
    vdir = tmp_path / "vault_exhausted"
    vault = SealedHoldoutVault(vdir, secret_key=secret_val.encode("utf-8"))
    vault.seal("f1.txt", b"TOP_SECRET_FIXTURE_BODY", partition="holdout")
    # Spend 2 promotions against K=2 under Protocol A (halt_on_k)
    vault.record_promotion_query("holdout", promoted=True)
    vault.record_promotion_query("holdout", promoted=True)

    invoked: list[str] = []
    spec = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_name="run_preflight_halt",
            holdout_vault={
                "vault_dir": str(vdir),
                "key_env": "TEST_PREFLIGHT_VAULT_KEY",
                "partition": "holdout",
                "fail_closed": True,
                "reuse_budget": {
                    "n_items": 200,
                    "eps": 0.10,
                    "delta": 0.05,
                    "sigma2": 0.05,
                    "max_promotions": 2,
                    "protocol": "halt_on_k",
                },
            },
        ),
        base_dir=tmp_path,
    )
    runner = DagRunner(
        spec,
        backend=MockProviderBackend(lambda req: (invoked.append(req.node_id), ProviderResult(rc=0, elapsed_s=0.01, session_id="s", final_text="ok"))[1]),
        poll_interval_s=0.02,
    )
    with pytest.raises(DagValidationError, match="Holdout REUSE budget exhausted") as exc_info:
        runner.run(install_signals=False)
    assert isinstance(exc_info.value.__cause__, ReuseBudgetExhaustedError)
    assert invoked == []

    events = _read_events(tmp_path / "run_preflight_halt")
    ex_ev = [e for e in events if e["kind"] == "HOLDOUT_BUDGET_EXHAUSTED"]
    assert len(ex_ev) == 1
    assert ex_ev[0]["promotions_spent"] == 2
    assert ex_ev[0]["max_promotions"] == 2
    assert ex_ev[0]["remaining_promotions"] == 0

    state_md = (tmp_path / "run_preflight_halt" / "STATE.md").read_text(encoding="utf-8")
    assert len(state_md.splitlines()) < 50
    assert "promotions_spent=2/2" in state_md
    assert "remaining_promotions=0" in state_md
    assert "status=HALT" in state_md
    assert secret_val not in state_md
    assert "TOP_SECRET_FIXTURE_BODY" not in state_md

    # Zero certified cap (n_items=5 -> T*=0) also fails closed before any node runs!
    vdir_zero = tmp_path / "vault_zero_cap"
    v_zero = SealedHoldoutVault(vdir_zero, secret_key=secret_val.encode("utf-8"))
    v_zero.seal("z1.txt", b"z", partition="holdout")
    spec_zero = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_name="run_zero_cap",
            holdout_vault={
                "vault_dir": str(vdir_zero),
                "key_env": "TEST_PREFLIGHT_VAULT_KEY",
                "reuse_budget": {"n_items": 5, "eps": 0.10, "delta": 0.05, "max_promotions": 1},
            },
        ),
        base_dir=tmp_path,
    )
    with pytest.raises(DagValidationError, match="Holdout REUSE budget exhausted"):
        DagRunner(spec_zero, backend=MockProviderBackend(), poll_interval_s=0.02).run(install_signals=False)


def test_tournament_mid_run_halt_on_k_and_continue_after_k_and_zero_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "TOURNAMENT_HMAC_SECRET_999888"
    payload_secret = "PLAINTEXT_HOLDOUT_GOLD_TOKEN_777"
    monkeypatch.setenv("TEST_TOURN_VAULT_KEY", secret_val)

    def _seed_pool(vault_obj: SealedHoldoutVault, count: int, prefix: str = "ev") -> None:
        for idx in range(count):
            vault_obj.seal(f"{prefix}_{idx:03d}.txt", f"item-{idx}".encode("utf-8"), partition="holdout")

    vdir = tmp_path / "vault_tourn"
    vault = SealedHoldoutVault(vdir, secret_key=secret_val.encode("utf-8"))
    vault.seal("h1.txt", payload_secret.encode("utf-8"), partition="holdout", is_anchor=True)
    vault.seal("h2.txt", b"second-secret", partition="holdout")
    vault.seal("r1.txt", b"reserve-secret", partition="reserve")
    vault.mark_exposed("h2.txt")
    # Seed 199 additional unexposed holdout items so active unexposed fresh pool == n_items (200).
    _seed_pool(vault, 199, prefix="h_ev")

    # 2 sequential tournament adjudicators T1 -> T2 on lane L0, with max_promotions=1 under halt_on_k!
    invoked: list[str] = []
    manifest = _base_manifest(
        tmp_path,
        run_name="run_tourn_halt",
        holdout_vault={
            "vault_dir": str(vdir),
            "key_env": "TEST_TOURN_VAULT_KEY",
            "partition": "holdout",
            "fail_closed": True,
            "reuse_budget": {
                "n_items": 200,
                "eps": 0.10,
                "delta": 0.05,
                "sigma2": 0.05,
                "max_promotions": 1,
                "protocol": "halt_on_k",
            },
        },
        lanes=[{"id": "L0", "nodes": ["T1", "T2"]}],
        nodes=[
            {
                "id": "T1",
                "lane": "L0",
                "prompt_text": "solve T1",
                "review_enabled": False,
                "variants": [{"id": "a", "prior": "A"}, {"id": "b", "prior": "B"}],
                "adjudicate_prompt": "adjudicate T1",
            },
            {
                "id": "T2",
                "lane": "L0",
                "prompt_text": "solve T2",
                "hard_deps": ["T1"],
                "review_enabled": False,
                "variants": [{"id": "a", "prior": "A"}, {"id": "b", "prior": "B"}],
                "adjudicate_prompt": "adjudicate T2",
            },
        ],
    )
    spec = load_dag_spec(manifest, base_dir=tmp_path)

    def _handler(req: ProviderRequest) -> ProviderResult:
        invoked.append(req.node_id)
        atomic_write_text(
            req.node_dir / "verdict.json",
            json.dumps(
                {
                    "node_id": req.node_id,
                    "tag": "PROCEED",
                    "summary": f"{req.node_id} passed",
                    "hard_invariants_ok": True,
                    "negative_controls_passed": True,
                }
            )
            + "\n",
        )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-{req.lane_id}", final_text="ok")

    runner = DagRunner(spec, backend=MockProviderBackend(_handler), poll_interval_s=0.02)
    summary = runner.run(install_signals=False)

    # T1 ran and promoted (spending 1/1 promotions); T2 was NEVER invoked (fail-closed pre-scoring)!
    assert "T1" in invoked
    assert "T2" not in invoked
    assert summary.ok is False
    assert summary.holdout_status is not None
    assert summary.holdout_status["unexposed"] == 201  # h1 + 199 evolving + r1
    assert summary.holdout_status["exposed"] == 1  # h2
    assert summary.holdout_status["promotions_spent"] == 1
    assert summary.holdout_status["max_promotions"] == 1
    assert summary.holdout_status["remaining_promotions"] == 0
    assert summary.holdout_status["remaining_queries"] == 0
    assert summary.holdout_status["exhausted"] is True
    assert summary.holdout_status["status"] == "HALT"

    store = BeaconStore(tmp_path / "run_tourn_halt")
    assert store.read_exec_tag("T1") == ExecTag.PROCEED
    assert store.read_exec_tag("T2") == ExecTag.ERROR

    events = _read_events(tmp_path / "run_tourn_halt")
    assert any(e["kind"] == "HOLDOUT_QUERY_RECORDED" and e["node"] == "T1" for e in events)
    assert any(e["kind"] == "HOLDOUT_BUDGET_EXHAUSTED" and e["node"] == "T2" for e in events)
    done_ev = [e for e in events if e["kind"] == "DAG_COMPLETE"][-1]
    assert done_ev["holdout_status"]["promotions_spent"] == 1
    assert done_ev["holdout_status"]["remaining_promotions"] == 0

    state_md = (tmp_path / "run_tourn_halt" / "STATE.md").read_text(encoding="utf-8")
    assert len(state_md.splitlines()) < 50
    assert "unexposed=201" in state_md and "exposed=1" in state_md
    assert "promotions_spent=1/1" in state_md and "remaining_promotions=0" in state_md

    # Zero secret key or plaintext fixture leaks anywhere inside run_dir!
    for artifact in (tmp_path / "run_tourn_halt").rglob("*"):
        if artifact.is_file():
            txt = artifact.read_text(encoding="utf-8", errors="ignore")
            assert secret_val not in txt, f"Secret key leaked into {artifact}"
            assert payload_secret not in txt, f"Plaintext payload leaked into {artifact}"

    # Protocol B (`continue_after_k`): after 1 promotion, reject-only KILL query passes, 2nd PROCEED fails closed!
    vdir_b = tmp_path / "vault_proto_b"
    vb = SealedHoldoutVault(vdir_b, secret_key=secret_val.encode("utf-8"))
    vb.seal("b1.txt", b"b1", partition="holdout")
    _seed_pool(vb, 199, prefix="b_ev")
    vb.record_promotion_query("holdout", promoted=True)  # 1/1 promotions spent; queries remain!

    spec_b = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_name="run_proto_b",
            holdout_vault={
                "vault_dir": str(vdir_b),
                "key_env": "TEST_TOURN_VAULT_KEY",
                "partition": "holdout",
                "reuse_budget": {
                    "n_items": 200,
                    "eps": 0.10,
                    "delta": 0.05,
                    "sigma2": 0.05,
                    "max_promotions": 1,
                    "protocol": "continue_after_k",
                },
            },
            lanes=[{"id": "L0", "nodes": ["Q_REJ", "Q_PROMO"]}],
            nodes=[
                {"id": "Q_REJ", "lane": "L0", "prompt_text": "rej", "review_enabled": False, "metadata": {"holdout_query": True}},
                {"id": "Q_PROMO", "lane": "L0", "prompt_text": "promo", "review_enabled": False, "metadata": {"holdout_query": True}},
            ],
        ),
        base_dir=tmp_path,
    )

    def _proto_b_handler(req: ProviderRequest) -> ProviderResult:
        tag = "KILL" if req.node_id == "Q_REJ" else "PROCEED"
        atomic_write_text(
            req.node_dir / "verdict.json",
            json.dumps(
                {
                    "node_id": req.node_id,
                    "tag": tag,
                    "summary": f"{req.node_id} -> {tag}",
                    "hard_invariants_ok": True,
                    "negative_controls_passed": True,
                }
            )
            + "\n",
        )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-b", final_text="ok")

    sum_b = DagRunner(spec_b, backend=MockProviderBackend(_proto_b_handler), poll_interval_s=0.02).run(
        install_signals=False
    )
    st_b = BeaconStore(tmp_path / "run_proto_b")
    assert st_b.read_exec_tag("Q_REJ") == ExecTag.KILL  # reject-only allowed!
    assert st_b.read_exec_tag("Q_PROMO") == ExecTag.ERROR  # 2nd promotion refused fail-closed!
    assert sum_b.ok is False
    assert sum_b.holdout_status is not None
    assert sum_b.holdout_status["queries_spent"] == 2
    assert sum_b.holdout_status["promotions_spent"] == 1


def test_state_md_under_50_lines_with_holdout_tallies_on_40_node_dag(tmp_path: Path) -> None:
    vdir = tmp_path / "vault_big"
    v = SealedHoldoutVault(vdir)
    v.seal("f1.txt", b"1", partition="holdout")
    v.seal("f2.txt", b"2", partition="holdout")

    spec = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_name="run_big_vault",
            holdout_vault={"vault_dir": str(vdir), "max_promotions": 3, "max_queries": 10},
            lanes=[{"id": "L0", "nodes": [f"N{i:02d}" for i in range(40)]}],
            nodes=[{"id": f"N{i:02d}", "lane": "L0", "prompt_text": "x", "review_enabled": False} for i in range(40)],
        ),
        base_dir=tmp_path,
    )
    store = BeaconStore(tmp_path / "run_big_vault", spec=spec)
    store.initialize(spec, resume=False)
    store.render_state_md(
        stop_status="RUNNING",
        deliverability="WITHHELD",
        holdout_tallies={
            "unexposed": 2,
            "exposed": 0,
            "promotions_spent": 1,
            "max_promotions": 3,
            "remaining_promotions": 2,
            "queries_spent": 4,
            "max_queries": 10,
            "remaining_queries": 6,
            "status": "OK",
        },
    )
    lines = (tmp_path / "run_big_vault" / "STATE.md").read_text(encoding="utf-8").splitlines()
    assert len(lines) < 50
    joined = "\n".join(lines)
    assert "unexposed=2" in joined and "promotions_spent=1/3" in joined and "remaining_promotions=2" in joined


# ------------------------------------------------------------------ 4. CLI validate, run, status, vault {status, budget, seal}


def test_cli_validate_run_status_and_vault_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_val = "CLI_SECRET_KEY_NEVER_PRINT_12345"
    plaintext_val = "CLI_SECRET_PLAINTEXT_PAYLOAD_67890"
    monkeypatch.setenv("CLI_VAULT_KEY", secret_val)

    vdir = tmp_path / "cli_vault"
    src_fixture = tmp_path / "gold.txt"
    src_fixture.write_text(plaintext_val, encoding="utf-8")

    # 1. `fast-agent vault seal` (--file + --key-env, JSON + text) NEVER prints secret key or plaintext!
    assert (
        cli_main(
            [
                "vault",
                "seal",
                str(vdir),
                "--name",
                "gold.txt",
                "--file",
                str(src_fixture),
                "--partition",
                "holdout",
                "--anchor",
                "--cell-id",
                "cell_a",
                "--key-env",
                "CLI_VAULT_KEY",
                "--json",
            ]
        )
        == 0
    )
    seal_raw = capsys.readouterr().out
    assert secret_val not in seal_raw
    assert plaintext_val not in seal_raw
    seal_rec = json.loads(seal_raw)
    assert seal_rec["name"] == "gold.txt"
    assert seal_rec["is_anchor"] is True
    assert seal_rec["payload_bytes"] == len(plaintext_val.encode("utf-8"))
    assert "hmac" not in seal_rec and "nonce_hex" not in seal_rec

    # 2. `fast-agent vault status` (--verify --json & text) is read-only and never leaks secrets/payload
    assert cli_main(["vault", "status", str(vdir), "--partition", "holdout", "--verify", "--key-env", "CLI_VAULT_KEY", "--json"]) == 0
    st_raw = capsys.readouterr().out
    assert secret_val not in st_raw and plaintext_val not in st_raw
    st_rec = json.loads(st_raw)
    assert st_rec["integrity"]["ok"] is True and st_rec["integrity"]["fixtures_verified"] == 1
    assert st_rec["exposure_tallies"]["unexposed"] == 1
    assert st_rec["partition_summary"]["partition"] == "holdout"

    # Read-only check: `vault status` on nonexistent dir fails cleanly WITHOUT creating the directory!
    missing_vdir = tmp_path / "does_not_exist_vault"
    assert cli_main(["vault", "status", str(missing_vdir)]) == 1
    capsys.readouterr()
    assert not missing_vdir.exists()

    # Seed 399 additional evolving fixtures so partition 'holdout' has 400 active unexposed items (>= n_items=400).
    v_cli = SealedHoldoutVault(vdir, secret_key=secret_val.encode("utf-8"))
    for idx in range(399):
        v_cli.seal(f"ev_{idx:03d}.txt", f"ev-{idx}".encode("utf-8"), partition="holdout")

    # 3. `fast-agent vault budget` (certified REUSE + 16-bit channel-leakage alarm + text)
    assert (
        cli_main(
            [
                "vault",
                "budget",
                str(vdir),
                "--partition",
                "holdout",
                "--n-items",
                "400",
                "--eps",
                "0.08",
                "--delta",
                "0.05",
                "--sigma2",
                "0.05",
                "--max-promotions",
                "3",
                "--json",
            ]
        )
        == 0
    )
    bud_rec = json.loads(capsys.readouterr().out)
    assert bud_rec["budget"]["max_queries"] == 59
    assert bud_rec["budget"]["remaining_promotions"] == 3
    assert bud_rec["budget"]["status"] == "OK"

    assert (
        cli_main(
            [
                "vault",
                "budget",
                str(vdir),
                "--n-items",
                "400",
                "--eps",
                "0.10",
                "--sigma2",
                "0.05",
                "--max-promotions",
                "3",
                "--bits-per-query",
                "16",
                "--json",
            ]
        )
        == 0
    )
    bud_16 = json.loads(capsys.readouterr().out)
    assert bud_16["budget"]["channel_leakage_alarm"] is True
    assert bud_16["budget"]["max_queries"] == 2

    # 4. `fast-agent validate` surfaces sanitized holdout_vault + certified_budget (zero key material!)
    m_path = tmp_path / "cli_dag.json"
    run_dir = tmp_path / "cli_run"
    m_doc = _base_manifest(
        tmp_path,
        run_name="cli_run",
        holdout_vault={
            "vault_dir": str(vdir),
            "key_env": "CLI_VAULT_KEY",
            "partition": "holdout",
            "reuse_budget": {
                "n_items": 400,
                "eps": 0.08,
                "delta": 0.05,
                "sigma2": 0.05,
                "max_promotions": 3,
            },
        },
    )
    m_path.write_text(json.dumps(m_doc, indent=2), encoding="utf-8")

    assert cli_main(["validate", str(m_path), "--json"]) == 0
    val_raw = capsys.readouterr().out
    assert secret_val not in val_raw
    val_data = json.loads(val_raw)
    assert val_data["holdout_vault"]["key_source"] == "env:CLI_VAULT_KEY"
    assert val_data["holdout_vault"]["certified_budget"]["certified_max_queries"] == 59

    assert cli_main(["validate", str(m_path)]) == 0
    val_txt = capsys.readouterr().out
    assert "Holdout vault:" in val_txt and "certified_max_queries=59" in val_txt
    assert secret_val not in val_txt

    # 5. `fast-agent run --mock --json` & `fast-agent status` (--json & table footer)
    assert cli_main(["run", str(m_path), "--mock", "--json"]) == 0
    run_raw = capsys.readouterr().out
    assert secret_val not in run_raw and plaintext_val not in run_raw
    run_data = json.loads(run_raw)
    assert run_data["ok"] is True
    assert run_data["holdout_status"]["unexposed"] == 400
    assert run_data["holdout_status"]["max_queries"] == 59

    assert cli_main(["status", str(run_dir), "--json"]) == 0
    st_cli_raw = capsys.readouterr().out
    assert secret_val not in st_cli_raw and plaintext_val not in st_cli_raw
    st_cli = json.loads(st_cli_raw)
    assert st_cli["holdout_status"]["max_queries"] == 59

    assert cli_main(["status", str(run_dir)]) == 0
    st_tbl = capsys.readouterr().out
    assert "Holdout [holdout]:" in st_tbl
    assert "queries=0/59" in st_tbl and "promotions=0/3" in st_tbl


# ------------------------------------------------------------------ 4b. Security & Concurrency Regressions (P0-1..5, P1-6..8, NITs)


def test_p0_1_concurrent_holdout_nodes_never_bypass_query_or_promotion_caps(tmp_path: Path) -> None:
    """Two parallel holdout nodes with max_queries=1 or max_promotions=1 can NEVER both PROCEED."""
    # Case A: max_queries=1 with two parallel holdout lanes -> atomic pre-scoring reservation halts one before scoring.
    vdir_q = tmp_path / "vault_conc_q"
    vq = SealedHoldoutVault(vdir_q)
    vq.seal("h1", b"secret-q", partition="holdout")
    manifest_q = _base_manifest(
        tmp_path,
        run_name="run_conc_q",
        lanes=[{"id": "L0", "nodes": ["H1"]}, {"id": "L1", "nodes": ["H2"]}],
        nodes=[
            {"id": "H1", "lane": "L0", "prompt_text": "h1", "review_enabled": False, "metadata": {"holdout_query": True}},
            {"id": "H2", "lane": "L1", "prompt_text": "h2", "review_enabled": False, "metadata": {"holdout_query": True}},
        ],
        holdout_vault={"vault_dir": str(vdir_q), "max_queries": 1},
    )
    entered_q: list[str] = []

    def _handler_q(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            entered_q.append(req.node_id)
            req.node_dir.mkdir(parents=True, exist_ok=True)
            (req.node_dir / "verdict.json").write_text(
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "PROCEED",
                        "summary": "ok",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                ),
                encoding="utf-8",
            )
        return ProviderResult(rc=0, elapsed_s=0.02, session_id=f"s-{req.node_id}", final_text="ok")

    spec_q = load_dag_spec(manifest_q, base_dir=tmp_path)
    runner_q = DagRunner(spec_q, backend=MockProviderBackend(_handler_q), poll_interval_s=0.01)
    summary_q = runner_q.run()
    assert summary_q.exec_counts.get("PROCEED", 0) == 1
    assert summary_q.exec_counts.get("ERROR", 0) == 1
    assert len(entered_q) == 1, f"Expected pre-scoring reservation to block second node, both ran: {entered_q}"
    assert vq.reuse_budget_status(1, partition="holdout")["queries_spent"] == 1

    # Case B: max_promotions=1 (no query cap) with barrier forcing BOTH parallel nodes to run concurrently!
    vdir_p = tmp_path / "vault_conc_p"
    vp = SealedHoldoutVault(vdir_p)
    vp.seal("h1", b"secret-p", partition="holdout")
    manifest_p = _base_manifest(
        tmp_path,
        run_name="run_conc_p",
        lanes=[{"id": "L0", "nodes": ["H1"]}, {"id": "L1", "nodes": ["H2"]}],
        nodes=[
            {"id": "H1", "lane": "L0", "prompt_text": "h1", "review_enabled": False, "metadata": {"holdout_query": True}},
            {"id": "H2", "lane": "L1", "prompt_text": "h2", "review_enabled": False, "metadata": {"holdout_query": True}},
        ],
        holdout_vault={"vault_dir": str(vdir_p), "max_promotions": 1, "protocol": "halt_on_k"},
    )
    barrier = threading.Barrier(2, timeout=5.0)

    def _handler_p(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            barrier.wait()
            req.node_dir.mkdir(parents=True, exist_ok=True)
            (req.node_dir / "verdict.json").write_text(
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "PROCEED",
                        "summary": "ok",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                ),
                encoding="utf-8",
            )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-{req.node_id}", final_text="ok")

    spec_p = load_dag_spec(manifest_p, base_dir=tmp_path)
    runner_p = DagRunner(spec_p, backend=MockProviderBackend(_handler_p), poll_interval_s=0.01)
    summary_p = runner_p.run()
    assert summary_p.exec_counts.get("PROCEED", 0) == 1
    assert summary_p.exec_counts.get("ERROR", 0) == 1
    assert any(e["kind"] == "HOLDOUT_BUDGET_EXHAUSTED" for e in _read_events(spec_p.run_dir))

    # Case C: Mid-scoring vault tamper fails closed post-scoring (turns PROCEED into ERROR).
    vdir_t = tmp_path / "vault_mid_tamper"
    vt = SealedHoldoutVault(vdir_t)
    vt.seal("h1", b"secret-t", partition="holdout")
    manifest_t = _base_manifest(
        tmp_path,
        run_name="run_mid_tamper",
        nodes=[{"id": "H1", "lane": "L0", "prompt_text": "h1", "review_enabled": False, "metadata": {"holdout_query": True}}],
        holdout_vault={"vault_dir": str(vdir_t), "max_queries": 5},
    )

    def _handler_tamper(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            (vdir_t / "h1.sealed").write_bytes(b"TAMPERED!")
            req.node_dir.mkdir(parents=True, exist_ok=True)
            (req.node_dir / "verdict.json").write_text(
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "PROCEED",
                        "summary": "ok",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                ),
                encoding="utf-8",
            )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-t", final_text="ok")

    spec_t = load_dag_spec(manifest_t, base_dir=tmp_path)
    runner_t = DagRunner(spec_t, backend=MockProviderBackend(_handler_tamper), poll_interval_s=0.01)
    summary_t = runner_t.run()
    assert summary_t.exec_counts == {"ERROR": 1}
    assert summary_t.ok is False


def test_p0_2_key_env_scrubbed_from_subprocesses_and_vault_containment_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.providers import SubprocessProviderBackend, provider_environment

    secret_val = "ULTRA_SECRET_HOLDOUT_KEY_DO_NOT_LEAK"
    monkeypatch.setenv("MY_VAULT_SECRET_ENV", secret_val)

    # 1) provider_environment strips scrub_keys even if present in base_env or extra_env
    env_out = provider_environment(
        None,
        {"MY_VAULT_SECRET_ENV": secret_val, "SAFE_VAR": "1"},
        extra_env={"MY_VAULT_SECRET_ENV": secret_val},
        scrub_keys=("MY_VAULT_SECRET_ENV",),
    )
    assert "MY_VAULT_SECRET_ENV" not in env_out
    assert env_out["SAFE_VAR"] == "1"

    # 2) Real SubprocessProviderBackend command node inside DagRunner MUST NOT see holdout_vault.key_env!
    vdir = tmp_path / "vault_env_scrub"
    SealedHoldoutVault(vdir, secret_key=secret_val.encode("utf-8")).seal("f1", b"plain", partition="holdout")
    probe_script = tmp_path / "check_env.py"
    probe_script.write_text(
        """import json, os, sys
from pathlib import Path
nd = Path(sys.argv[1])
leaked = "MY_VAULT_SECRET_ENV" in os.environ
(nd / "verdict.json").write_text(json.dumps({
    "node_id": "C1",
    "tag": "KILL" if leaked else "PROCEED",
    "summary": "LEAKED" if leaked else "CLEAN",
    "hard_invariants_ok": True,
    "negative_controls_passed": True,
    "metrics": {"leaked": leaked},
}), encoding="utf-8")
""",
        encoding="utf-8",
    )
    manifest_cmd = _base_manifest(
        tmp_path,
        run_name="run_env_scrub",
        nodes=[
            {
                "id": "C1",
                "lane": "L0",
                "prompt_text": "check env",
                "review_enabled": False,
                "command": [sys.executable, str(probe_script), "{{NODE_DIR}}"],
            }
        ],
        holdout_vault={"vault_dir": str(vdir), "key_env": "MY_VAULT_SECRET_ENV", "max_queries": 3},
    )
    manifest_cmd["models"]["executor"] = {"provider": "command", "model": "cmd", "max_retries": 0, "skills": [], "lens_skills": []}
    spec_cmd = load_dag_spec(manifest_cmd, base_dir=tmp_path)
    runner_cmd = DagRunner(spec_cmd, backend=SubprocessProviderBackend(), poll_interval_s=0.02)
    summary_cmd = runner_cmd.run()
    assert summary_cmd.ok is True
    assert summary_cmd.exec_counts == {"PROCEED": 1}

    # 3) Manifest validation rejects ALL bidirectional overlaps of vault_dir & key_file with repo_dir/run_dir/add_dirs
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    run_d = tmp_path / "run_ov"
    run_d.mkdir(exist_ok=True)
    vault_in_repo = repo / "vault_bad"
    vault_in_repo.mkdir()
    vault_in_run = run_d / "vault_bad"
    vault_in_run.mkdir()
    sub_in_vault = vdir / "nested_add"
    sub_in_vault.mkdir()
    key_in_repo = repo / "bad.key"
    key_in_repo.write_bytes(b"k" * 32)
    key_in_run = run_d / "bad.key"
    key_in_run.write_bytes(b"k" * 32)
    ext_add = tmp_path / "ext_add"
    ext_add.mkdir()
    key_in_add = ext_add / "bad.key"
    key_in_add.write_bytes(b"k" * 32)

    for bad_hv, bad_adds in (
        ({"vault_dir": str(vault_in_repo)}, []),
        ({"vault_dir": str(vault_in_run)}, []),
        ({"vault_dir": str(vdir)}, [str(sub_in_vault)]),  # ad inside vault_dir!
        ({"vault_dir": str(vdir)}, [str(vdir.parent)]),  # vault_dir inside ad!
        ({"vault_dir": str(vdir), "key_file": str(key_in_repo)}, []),
        ({"vault_dir": str(vdir), "key_file": str(key_in_run)}, []),
        ({"vault_dir": str(vdir), "key_file": str(key_in_add)}, [str(ext_add)]),
    ):
        with pytest.raises(DagValidationError):
            load_dag_spec(
                _base_manifest(tmp_path, run_name="run_ov", holdout_vault=bad_hv, add_dirs=bad_adds),
                base_dir=tmp_path,
            )

    # 4) _add_dirs_for_lane also filters skill parent directories overlapping vault_dir
    skill_in_vault = vdir / "sneaky_skill.md"
    skill_in_vault.write_text("# skill\n", encoding="utf-8")
    m_sk = _base_manifest(tmp_path, run_name="run_sk_filter", holdout_vault={"vault_dir": str(vdir)})
    m_sk["lanes"] = [{"id": "L0", "nodes": ["N1"], "skills": [str(skill_in_vault)]}]
    spec_sk = load_dag_spec(m_sk, base_dir=tmp_path)
    runner_sk = DagRunner(spec_sk, backend=MockProviderBackend())
    ad_dirs = runner_sk._add_dirs_for_lane(spec_sk.lanes[0], spec_sk.nodes[0], "exec")
    assert all(not d.resolve().is_relative_to(vdir.resolve()) for d in ad_dirs)


def test_p0_3_relative_symlinks_rejected_everywhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent.tournament import assert_no_symlink_components, resolve_vault_secret_key

    real_dir = tmp_path / "real_vault"
    real_dir.mkdir()
    real_key = tmp_path / "real.key"
    real_key.write_bytes(b"secret-bytes")
    sym_vault = tmp_path / "sym_vault"
    sym_vault.symlink_to(real_dir)
    sym_key = tmp_path / "sym.key"
    sym_key.symlink_to(real_key)

    monkeypatch.chdir(tmp_path)
    for rel_sym in ("sym_vault", "./sym_vault", "sym_vault/sub", "./sym.key", "sym.key"):
        with pytest.raises(ValueError, match="symlink"):
            assert_no_symlink_components(rel_sym, label="test_rel")
    with pytest.raises(ValueError, match="symlink"):
        resolve_vault_secret_key(vault_dir="sym_vault", key_file="./sym.key")
    assert cli_main(["vault", "status", "sym_vault"]) == 1
    assert cli_main(["vault", "status", "./sym_vault"]) == 1


def test_p0_4_multi_variant_tournament_adjudicator_charges_surviving_variant_count(tmp_path: Path) -> None:
    vdir = tmp_path / "vault_mv"
    vault = SealedHoldoutVault(vdir)
    vault.seal("h1", b"x", partition="holdout")

    def _make_3v_manifest(run_name: str, max_q: int) -> dict[str, Any]:
        return _base_manifest(
            tmp_path,
            run_name=run_name,
            lanes=[
                {"id": "LV1", "nodes": ["T__v1"]},
                {"id": "LV2", "nodes": ["T__v2"]},
                {"id": "LV3", "nodes": ["T__v3"]},
                {"id": "LADJ", "nodes": ["T"]},
            ],
            nodes=[
                {"id": "T__v1", "lane": "LV1", "prompt_text": "v1", "review_enabled": False},
                {"id": "T__v2", "lane": "LV2", "prompt_text": "v2", "review_enabled": False},
                {"id": "T__v3", "lane": "LV3", "prompt_text": "v3", "review_enabled": False},
                {
                    "id": "T",
                    "lane": "LADJ",
                    "prompt_text": "adjudicate",
                    "review_enabled": False,
                    "soft_deps": ["T__v1", "T__v2", "T__v3"],
                },
            ],
            holdout_vault={"vault_dir": str(vdir), "max_queries": max_q},
        )

    # 3 surviving variants require delta_queries=3: max_queries=2 MUST halt pre-scoring!
    spec_2 = load_dag_spec(_make_3v_manifest("run_mv_2", max_q=2), base_dir=tmp_path)
    r2 = DagRunner(spec_2, backend=MockProviderBackend(), poll_interval_s=0.01)
    s2 = r2.run()
    assert r2.store.read_exec_tag("T") == ExecTag.ERROR
    assert vault.reuse_budget_status(2, partition="holdout")["queries_spent"] == 0
    assert s2.ok is False

    # With max_queries=3: T succeeds and charges exactly 3 queries (remaining_queries == 0)!
    spec_3 = load_dag_spec(_make_3v_manifest("run_mv_3", max_q=3), base_dir=tmp_path)
    r3 = DagRunner(spec_3, backend=MockProviderBackend(), poll_interval_s=0.01)
    s3 = r3.run()
    assert r3.store.read_exec_tag("T") == ExecTag.PROCEED
    assert s3.ok is True
    assert s3.holdout_status is not None
    assert s3.holdout_status["queries_spent"] == 3
    assert s3.holdout_status["remaining_queries"] == 0


def test_p0_5_dangling_symlinks_and_fifos_rejected_in_sealed_vault(tmp_path: Path) -> None:
    # 1) Dangling symlink at .vault.key refuses write-through
    v_dkey = tmp_path / "v_dkey"
    v_dkey.mkdir()
    outside = tmp_path / "outside_target"
    (v_dkey / ".vault.key").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        SealedHoldoutVault(v_dkey)
    assert not outside.exists()

    # 2) Dangling symlink at vault.lock refuses open
    v_dlock = tmp_path / "v_dlock"
    v_dlock.mkdir()
    (v_dlock / "vault.lock").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        SealedHoldoutVault(v_dlock)
    assert not outside.exists()

    # 3) Dangling symlink at <name>.sealed refuses write-through on seal()
    v_dseal = tmp_path / "v_dseal"
    vault = SealedHoldoutVault(v_dseal)
    (v_dseal / "fx.sealed").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        vault.seal("fx", b"payload")
    assert not outside.exists()

    # 4) FIFOs at .vault.key, vault.lock, vault_manifest.json, and <name>.sealed fail immediately (no hang!)
    for fname in (".vault.key", "vault.lock", "vault_manifest.json"):
        v_fifo = tmp_path / f"v_fifo_{fname.strip('.')}"
        v_fifo.mkdir()
        os.mkfifo(v_fifo / fname)
        with pytest.raises(ValueError, match="regular file"):
            SealedHoldoutVault(v_fifo)

    v_fseal = tmp_path / "v_fifo_sealed"
    vf = SealedHoldoutVault(v_fseal)
    os.mkfifo(v_fseal / "f1.sealed")
    with pytest.raises(ValueError, match="regular file"):
        vf.seal("f1", b"data")


def test_p1_6_non_certified_continue_after_k_with_zero_promotions_and_runner_reject_only(tmp_path: Path) -> None:
    vdir = tmp_path / "vault_cak0"
    vault = SealedHoldoutVault(vdir)
    vault.seal("h1", b"item", partition="holdout")

    # Non-certified continue_after_k with max_promotions=0 MUST NOT crash and MUST allow reject-only queries!
    st = vault.reuse_budget_status(max_queries=3, max_promotions=0, partition="holdout", protocol="continue_after_k")
    assert st["protocol"] == "continue_after_k"
    assert st["remaining_queries"] == 3
    assert st["remaining_promotions"] == 0
    assert st["can_promote"] is False

    rec = vault.record_promotion_query(
        "holdout", promoted=False, max_queries=3, max_promotions=0, protocol="continue_after_k"
    )
    assert rec["queries_spent"] == 1 and rec["promotions_spent"] == 0
    with pytest.raises(ReuseBudgetExhaustedError):
        vault.record_promotion_query(
            "holdout", promoted=True, max_queries=3, max_promotions=0, protocol="continue_after_k"
        )

    # Runner with non-certified protocol="continue_after_k", max_promotions=0, NO max_queries allows KILL node!
    m_rej = _base_manifest(
        tmp_path,
        run_name="run_cak_rej",
        nodes=[
            {"id": "R1", "lane": "L0", "prompt_text": "kill", "review_enabled": False, "metadata": {"holdout_query": True}},
            {"id": "P1", "lane": "L0", "prompt_text": "promo", "review_enabled": False, "hard_deps": [], "metadata": {"holdout_query": True}},
        ],
        holdout_vault={"vault_dir": str(vdir), "max_promotions": 0, "protocol": "continue_after_k"},
    )

    def _h(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            req.node_dir.mkdir(parents=True, exist_ok=True)
            tag = "KILL" if req.node_id == "R1" else "PROCEED"
            (req.node_dir / "verdict.json").write_text(
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": tag,
                        "summary": tag,
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                ),
                encoding="utf-8",
            )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-{req.node_id}", final_text="ok")

    spec_rej = load_dag_spec(m_rej, base_dir=tmp_path)
    r_rej = DagRunner(spec_rej, backend=MockProviderBackend(_h), poll_interval_s=0.01)
    r_rej.run()
    assert r_rej.store.read_exec_tag("R1") == ExecTag.KILL
    assert r_rej.store.read_exec_tag("P1") == ExecTag.ERROR


def test_p1_7_variance_invalidation_propagation_and_summary_tamper_withholds_deliverability(tmp_path: Path) -> None:
    from fast_agent.models import Deliverability

    vdir = tmp_path / "vault_p1_7"
    vault = SealedHoldoutVault(vdir)
    for idx in range(200):
        vault.seal(f"h{idx:03d}", f"item-{idx}".encode("utf-8"), partition="holdout")

    # 1) Variance invalidation propagation & fail-closed in refresh/enforce/record
    manifest_v = _base_manifest(
        tmp_path,
        run_name="run_var_prop",
        holdout_vault={
            "vault_dir": str(vdir),
            "n_items": 200,
            "eps": 0.10,
            "sigma2": 0.05,
            "max_promotions": 3,
            "protocol": "halt_on_k",
        },
    )
    spec_v = load_dag_spec(manifest_v, base_dir=tmp_path)
    runner_v = DagRunner(spec_v, backend=MockProviderBackend())
    runner_v._init_and_check_holdout_vault()
    st_var = runner_v.refresh_holdout_status(observed_paired_variance=0.09)
    assert st_var is not None
    assert st_var["variance_ceiling_violated"] is True
    assert st_var["hoeffding_fallback_exhausted"] is True
    assert st_var["status"] == "HALT"
    with pytest.raises(ReuseBudgetExhaustedError):
        runner_v.enforce_holdout_budget("N1", observed_paired_variance=0.09)
    with pytest.raises(ReuseBudgetExhaustedError):
        runner_v.record_holdout_query("N1", promoted=False, observed_paired_variance=0.09)
    with pytest.raises(ReuseBudgetExhaustedError):
        runner_v.record_holdout_query("N1", promoted=False, observed_paired_variance=1.5)  # Popoviciu (> 1.0)

    # 2) Mid-run tamper during a non-holdout node MUST be caught in _summary() -> ok=False, WITHHELD!
    vdir_s = tmp_path / "vault_sum_tamper"
    vs = SealedHoldoutVault(vdir_s)
    vs.seal("h1", b"untampered", partition="holdout")
    manifest_s = _base_manifest(
        tmp_path,
        run_name="run_sum_tamper",
        holdout_vault={"vault_dir": str(vdir_s), "max_queries": 5},
    )

    def _tamper_on_exec(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            (vdir_s / "h1.sealed").write_bytes(b"CORRUPTED_MID_RUN")
            req.node_dir.mkdir(parents=True, exist_ok=True)
            (req.node_dir / "verdict.json").write_text(
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "PROCEED",
                        "summary": "ok",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                ),
                encoding="utf-8",
            )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-1", final_text="ok")

    spec_s = load_dag_spec(manifest_s, base_dir=tmp_path)
    runner_s = DagRunner(spec_s, backend=MockProviderBackend(_tamper_on_exec), poll_interval_s=0.01)
    summary_s = runner_s.run()
    assert summary_s.ok is False
    assert summary_s.deliverability == Deliverability.WITHHELD
    assert summary_s.holdout_status is not None
    assert summary_s.holdout_status["integrity_ok"] is False
    assert any(e["kind"] == "HOLDOUT_VAULT_ERROR" and e.get("stage") == "summary" for e in _read_events(spec_s.run_dir))


def test_p1_8_vault_seal_refuses_minting_mismatched_key_into_key_env_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VAULT_SEAL_GUARD_KEY", "env-key-material-12345")
    vdir = tmp_path / "env_keyed_vault"
    f1 = tmp_path / "f1.txt"
    f1.write_text("item-1", encoding="utf-8")
    f2 = tmp_path / "f2.txt"
    f2.write_text("item-2", encoding="utf-8")

    assert cli_main(["vault", "seal", str(vdir), "--name", "item1", "--file", str(f1), "--key-env", "VAULT_SEAL_GUARD_KEY"]) == 0
    capsys.readouterr()
    assert not (vdir / ".vault.key").exists()

    # Sealing a second fixture WITHOUT --key-env or --key-file MUST fail closed and NOT create .vault.key!
    assert cli_main(["vault", "seal", str(vdir), "--name", "item2", "--file", str(f2)]) == 1
    assert "mismatched key" in capsys.readouterr().err
    assert not (vdir / ".vault.key").exists()


def test_nits_strict_alias_types_readonly_bool_counters_and_global_queries_state_md(tmp_path: Path) -> None:
    from fast_agent.tournament import inspect_vault_readonly

    vdir = tmp_path / "vault_nits"
    vault = SealedHoldoutVault(vdir)
    vault.seal("h1", b"item", partition="holdout")

    # NIT-1: True == 1 / False == 0 must not mask alias or multi-source conflicts
    with pytest.raises(DagValidationError, match="conflicting values"):
        load_dag_spec(
            _base_manifest(
                tmp_path,
                holdout_vault={"vault_dir": str(vdir), "bits_per_query": 1, "feedback_bits": True},
            ),
            base_dir=tmp_path,
        )
    with pytest.raises(DagValidationError, match="Conflicting REUSE budget"):
        load_dag_spec(
            _base_manifest(
                tmp_path,
                holdout_vault={"vault_dir": str(vdir), "max_promotions": 1},
                reuse_budget={"max_promotions": True},
            ),
            base_dir=tmp_path,
        )

    # NIT-4: STATE.md renders queries=... when global_max_queries is set even if max_queries is None
    m_gq = _base_manifest(
        tmp_path,
        run_name="run_gq_state",
        holdout_vault={"vault_dir": str(vdir), "global_max_queries": 7},
    )
    spec_gq = load_dag_spec(m_gq, base_dir=tmp_path)
    runner_gq = DagRunner(spec_gq, backend=MockProviderBackend(), poll_interval_s=0.01)
    runner_gq.run()
    state_txt = (spec_gq.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert "`queries=0/7`" in state_txt

    # NIT-3: inspect_vault_readonly(verify=False) rejects bool-as-int in reuse_budget counters
    m_data = json.loads((vdir / "vault_manifest.json").read_text(encoding="utf-8"))
    m_data["reuse_budget"] = {"by_partition": {"holdout": {"queries_spent": True, "promotions_spent": 0}}, "total_queries_spent": 1, "total_promotions_spent": 0}
    (vdir / "vault_manifest.json").write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(ValueError, match="non-negative integer"):
        inspect_vault_readonly(vdir, verify=False)


def test_blind_review_p1_6_verify_cmd_and_defense_witness_cmd_scrub_holdout_key_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-6: Both audit.verify_cmd and audit.defense_witness_cmd subprocesses scrub holdout_vault.key_env."""
    key_env = "TOP_SECRET_HOLDOUT_VAULT_KEY_P16"
    monkeypatch.setenv(key_env, "super-secret-key-material-p16")

    vdir = tmp_path / "vault_p16"
    vault = SealedHoldoutVault(vdir, secret_key=b"super-secret-key-material-p16")
    vault.seal("h1", b"sealed-item", partition="holdout")

    verify_out = tmp_path / "verify_env_seen.txt"
    witness_out = tmp_path / "witness_env_seen.txt"
    verify_script = tmp_path / "check_verify_env.py"
    verify_script.write_text(
        f"import os\n"
        f"open({str(verify_out)!r}, 'w').write('PRESENT' if {key_env!r} in os.environ else 'ABSENT')\n",
        encoding="utf-8",
    )
    witness_script = tmp_path / "check_witness_env.py"
    witness_script.write_text(
        f"import json, os\n"
        f"open({str(witness_out)!r}, 'w').write('PRESENT' if {key_env!r} in os.environ else 'ABSENT')\n"
        f"print(json.dumps({{\n"
        f"  'spec_citation': 'spec section 1',\n"
        f"  'minimal_failing_input': 'x=1',\n"
        f"  'failing_assertion': 'assert env scrubbed',\n"
        f"  'repro_command': ['python3', 'check_witness_env.py'],\n"
        f"  'verified_deterministic': True\n"
        f"}}))\n",
        encoding="utf-8",
    )

    def _kill_and_defective_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            req.node_dir.mkdir(parents=True, exist_ok=True)
            (req.node_dir / "verdict.json").write_text(
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "KILL",
                        "summary": "killed for witness test",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="BEACON_TAG=KILL")
        if req.role == "defense_audit":
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-def",
                final_text=(
                    "```json\n"
                    + json.dumps(
                        {
                            "node_id": req.node_id,
                            "round": "defense_audit",
                            "verdict": "DEFECTIVE_SPEC",
                            "summary": "Rubric defect observed",
                            "defect_class": "harness_bug",
                            "rubric_variable_findings": ["bug"],
                            "spec_vs_trace_discrepancies": ["mismatch"],
                            "inspection_anchors": ["verdict.json:1"],
                            "recommended_triage": "SPEC_REPAIR_AND_RERUN",
                        }
                    )
                    + "\n```"
                ),
            )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-other", final_text="ok")

    manifest = _base_manifest(
        tmp_path,
        run_name="run_p16_scrub",
        holdout_vault={"vault_dir": str(vdir), "key_env": key_env, "max_queries": 5},
    )
    manifest["audit"]["verify_cmd"] = [sys.executable, str(verify_script)]
    manifest["audit"]["defense_audit_on_kill"] = True
    manifest["audit"]["defense_witness_cmd"] = [sys.executable, str(witness_script)]
    manifest["models"]["reviewer"] = {
        "provider": "mock",
        "model": "gemini-4-neon-high",
        "mode": "read-only",
        "skills": [],
        "lens_skills": [],
    }
    manifest["nodes"][0]["review_enabled"] = True

    spec = load_dag_spec(manifest, base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(_kill_and_defective_handler), poll_interval_s=0.01)
    runner.run(install_signals=False)

    assert verify_out.is_file(), "verify_cmd must have executed"
    assert verify_out.read_text(encoding="utf-8") == "ABSENT", f"{key_env} leaked into verify_cmd subprocess!"
    assert witness_out.is_file(), "defense_witness_cmd must have executed"
    assert witness_out.read_text(encoding="utf-8") == "ABSENT", f"{key_env} leaked into defense_witness_cmd subprocess!"
    sc = runner.store.read_defense_audit_json("N1")
    assert sc["witness_verification_status"] == "HOST_VERIFIED"


# ------------------------------------------------------------------ 5. Pure-Stdlib & < 10 ms Bare Import


def test_pure_stdlib_and_bare_import_latency_under_10ms() -> None:
    pkg_src = str(Path(__file__).resolve().parents[1] / "src")
    probe = (
        "import json, sys, time\n"
        f"sys.path.insert(0, {pkg_src!r})\n"
        "t0 = time.perf_counter()\n"
        "import fast_agent\n"
        "dt_root_ms = (time.perf_counter() - t0) * 1000.0\n"
        "import fast_agent.models, fast_agent.evidence, fast_agent.beacons, fast_agent.tournament, fast_agent.runner, fast_agent.cli\n"
        "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names) | {'fast_agent', '__main__', 'builtins'}\n"
        "non_stdlib = sorted(m for m in sys.modules if m.split('.')[0] not in stdlib and not m.startswith('_frozen_'))\n"
        "print(json.dumps({'dt_root_ms': dt_root_ms, 'non_stdlib': non_stdlib}))\n"
    )
    root_ms: list[float] = []
    for _ in range(7):
        proc = subprocess.run([sys.executable, "-S", "-c", probe], capture_output=True, text=True, check=True)
        rec = json.loads(proc.stdout.strip())
        assert rec["non_stdlib"] == [], f"Non-stdlib modules loaded: {rec['non_stdlib']}"
        root_ms.append(float(rec["dt_root_ms"]))
    assert statistics.median(root_ms) < 10.0, f"Bare import fast_agent median >= 10 ms: {root_ms}"
