"""Pure-CPU tests for FP64 reverse-Cholesky 2-bit LDLQ control & `regression_v1` fixtures (`fs-vqua`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from bench_lib import ldlq_control as lc  # type: ignore[import-not-found]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "workloads" / "regression_v1"
LOCKFILE_PATH = REPO_ROOT / "configs" / "outcome_benchmarks.lock.json"


def _load_fixture_mod():
    spec = importlib.util.spec_from_file_location("regression_v1_gen", FIXTURE_DIR / "generate_fixtures.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _canonical_sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _rehash_manifest_file(root: Path, filename: str) -> None:
    mpath = root / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    raw = (root / filename).read_bytes()
    manifest["files"][filename] = {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _rehash_reservation(res: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in res.items() if k != "reservation_sha256"}
    res["reservation_sha256"] = _canonical_sha(body)
    return res


def _rehash_case(subtask: str, split: str, case: dict[str, Any]) -> None:
    pin = {
        "subtask": subtask,
        "split": split,
        "case_id": case["case_id"],
        "source_family": case["source_family"],
        "repo_id": case["repo_id"],
        "revision": case["revision"],
        "artifact_path": case["artifact_path"],
        "artifact_digest_kind": case["artifact_digest_kind"],
        "artifact_digest": case["artifact_digest"],
    }
    case["case_sha256"] = _canonical_sha(pin)


# ---------------------------------------------------------------------------
# LDLQ control & full-vocab KL tests
# ---------------------------------------------------------------------------


def test_ldlq_control_import_is_zero_mlx() -> None:
    import ast

    mod_path = REPO_ROOT / "scripts" / "bench_lib" / "ldlq_control.py"
    # Verify AST has zero top-level mlx or fast_shared imports (strictly lazy inside score_full_vocab_kl).
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("mlx", "fast_shared")), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("mlx", "fast_shared")), node.module

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('ldlq_standalone', {str(mod_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert 'fast_shared' not in sys.modules; "
        "import bench_lib.ldlq_control as m; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "print('ok')"
    )
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_SCRIPTS_DIR}{os.pathsep}{prev_pp}" if prev_pp else _SCRIPTS_DIR
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout.strip() == "ok"


@pytest.mark.parametrize("shape", [(1,), (2,), (3,), (4,), (5,), (7,), (16,), (3, 1), (4, 7), (8, 128)])
def test_pack_unpack_2bit_u8_roundtrip(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(100 + sum(shape))
    codes = rng.integers(0, 4, size=shape, dtype=np.uint8)
    packed = lc.pack_2bit_u8(codes)
    assert packed.dtype == np.uint8
    assert packed.shape == (*shape[:-1], (shape[-1] + 3) // 4)
    unpacked = lc.unpack_2bit_u8(packed, k_dim=shape[-1])
    assert unpacked.dtype == np.uint8
    assert np.array_equal(unpacked, codes)


def test_pack_unpack_2bit_u8_validation() -> None:
    with pytest.raises(TypeError):
        lc.pack_2bit_u8(np.array([0.0, 1.0]))
    with pytest.raises(TypeError):
        lc.pack_2bit_u8(np.array([True, False]))
    with pytest.raises(ValueError):
        lc.pack_2bit_u8(np.array([0, 4], dtype=np.int32))
    with pytest.raises(ValueError):
        lc.pack_2bit_u8(np.array([-1, 0], dtype=np.int32))
    with pytest.raises(TypeError):
        lc.unpack_2bit_u8(np.array([0], dtype=np.int32))
    with pytest.raises(ValueError):
        lc.unpack_2bit_u8(np.array([0], dtype=np.uint8), k_dim=5)


def test_reverse_cholesky_ldlt_exact_factorization() -> None:
    rng = np.random.default_rng(42)
    a = rng.standard_normal((24, 32))
    h_asym = a @ a.T + 1e-3 * rng.standard_normal((24, 24))
    u, d, h_d = lc.reverse_cholesky_ldlt(h_asym, damp_ratio=0.05)

    assert u.dtype == np.float64 and d.dtype == np.float64 and h_d.dtype == np.float64
    assert np.allclose(h_d, h_d.T, atol=0.0, rtol=0.0)
    assert np.array_equal(np.tril(u, k=-1), np.zeros_like(u))
    assert np.array_equal(np.diag(u), np.ones(24, dtype=np.float64))
    assert np.all(d > 0.0)
    recon = (u * d[None, :]) @ u.T
    rel_err = np.linalg.norm(recon - h_d, ord="fro") / np.linalg.norm(h_d, ord="fro")
    assert rel_err < 1e-13

    with pytest.raises(ValueError):
        lc.reverse_cholesky_ldlt(np.ones((3, 4)))
    with pytest.raises(ValueError):
        lc.reverse_cholesky_ldlt(np.eye(4), damp_ratio=-0.01)
    with pytest.raises(ValueError):
        lc.reverse_cholesky_ldlt(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(np.linalg.LinAlgError):
        lc.reverse_cholesky_ldlt(-np.eye(4), damp_ratio=0.0)


@pytest.mark.parametrize("grid_mode", ["zero", "midpoint", "both"])
@pytest.mark.parametrize("k_dim,group_size", [(32, 16), (64, 32), (70, 32), (128, 128)])
def test_quantize_ldlq_2bit_f64_loss_identity(grid_mode: str, k_dim: int, group_size: int) -> None:
    rng = np.random.default_rng(7 + k_dim + group_size)
    # Correlated, anisotropic PSD Hessian (realistic activation covariance).
    idx = np.arange(k_dim)
    h = 0.85 ** np.abs(idx[:, None] - idx[None, :])
    scales = np.exp(rng.uniform(-1.5, 1.5, size=k_dim))
    h = h * (scales[:, None] * scales[None, :])
    w = rng.standard_normal((12, k_dim))
    w[0] = 0.0  # Ensure zero row is handled cleanly.

    res = lc.quantize_ldlq_2bit_f64(w, h, group_size=group_size, damp_ratio=0.01, n_grid=17, grid_mode=grid_mode)
    assert res["loss_identity_rel_err"] < 1e-12
    assert res["roundtrip_exact"] is True
    assert res["packed_codes"].shape == (12, (k_dim + 3) // 4)
    assert np.all(res["Q"][0] == 0.0)
    q_back = lc.dequantize_ldlq_2bit_f64(
        res["packed_codes"], res["scales"], res["grid_indices"], res["grid_levels"], k_dim=k_dim, group_size=group_size
    )
    assert np.array_equal(q_back, res["Q"])
    if grid_mode == "zero":
        assert all(0.0 in row for row in res["grid_levels"])


def test_quantize_ldlq_exact_on_grid_and_beats_rtn_on_correlated_hessian() -> None:
    h_id = np.eye(8, dtype=np.float64)
    w_zero = np.array([[-1.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0, 2.0]], dtype=np.float64)
    res_z = lc.quantize_ldlq_2bit_f64(w_zero, h_id, group_size=8, damp_ratio=0.0, n_grid=1, grid_mode="zero")
    assert res_z["direct_loss"] < 1e-28

    w_mid = np.array([[-1.5, -0.5, 0.5, 1.5, 1.5, 0.5, -0.5, -1.5]], dtype=np.float64)
    res_m = lc.quantize_ldlq_2bit_f64(w_mid, h_id, group_size=8, damp_ratio=0.0, n_grid=1, grid_mode="midpoint")
    assert res_m["direct_loss"] < 1e-28

    # Strongly correlated AR(1) Hessian: LDLQ must strictly beat diagonal-only RTN Q2.
    rng = np.random.default_rng(2026)
    k_dim = 128
    idx = np.arange(k_dim)
    h = 0.93 ** np.abs(idx[:, None] - idx[None, :])
    w = rng.standard_normal((16, k_dim))
    ldlq = lc.quantize_ldlq_2bit_f64(w, h, group_size=128, damp_ratio=0.01, n_grid=41, grid_mode="both")
    rtn = lc.quantize_ldlq_2bit_f64(w, np.diag(np.diag(h)), group_size=128, damp_ratio=0.01, n_grid=41, grid_mode="both")
    _, _, h_d = lc.reverse_cholesky_ldlt(h, damp_ratio=0.01)
    e_rtn = rtn["Q"] - w
    rtn_loss_under_h = float(np.sum((e_rtn @ h_d) * e_rtn))
    assert ldlq["loss_identity_rel_err"] < 1e-12
    assert ldlq["direct_loss"] < rtn_loss_under_h * 0.85


def test_score_full_vocab_kl_chunk_invariance_and_zero_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    rng = np.random.default_rng(99)
    ref = rng.standard_normal((29, 257))
    cand = ref + 0.15 * rng.standard_normal((29, 257))

    self_score = lc.score_full_vocab_kl(ref, ref, chunk_size=10)
    assert self_score["mean_kl_nats"] == 0.0
    assert self_score["mean_ear"] == 1.0
    assert self_score["top1_agreement"] == 1.0
    assert self_score["max_abs_diff"] == 0.0

    full = lc.score_full_vocab_kl(ref, cand, chunk_size=128)
    for cs in (1, 7, 16, 29):
        chunked = lc.score_full_vocab_kl(ref, cand, chunk_size=cs)
        assert chunked["n_tokens"] == 29
        assert chunked["vocab_size"] == 257
        assert np.isclose(chunked["mean_kl_nats"], full["mean_kl_nats"], rtol=1e-13, atol=1e-15)
        assert np.isclose(chunked["mean_ear"], full["mean_ear"], rtol=1e-13, atol=1e-15)
        assert np.isclose(chunked["mean_ref_entropy"], full["mean_ref_entropy"], rtol=1e-13, atol=1e-15)
        assert chunked["top1_matches"] == full["top1_matches"]


# ---------------------------------------------------------------------------
# regression_v1 fixture & holdout reservation tests
# ---------------------------------------------------------------------------


def test_regression_v1_fixtures_verify_and_match_lockfile() -> None:
    gen = _load_fixture_mod()
    summary = gen.verify_regression_fixtures(FIXTURE_DIR, lockfile_path=LOCKFILE_PATH)
    assert summary["status"] == "ok"
    assert summary["blind_confirmation_eligible"] is False
    assert summary["ledger_pages"] == 16
    assert summary["field_notes_pages"] == 16
    assert summary["coding_vectors"] == 6
    assert summary["reservation"]["status"] == "ok"
    assert summary["reservation"]["total_cases"] == 24
    assert summary["reservation"]["distinct_source_families"] == 18
    assert summary["reservation"]["distinct_repos"] == 18

    manifest = json.loads((FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["documents"]["ledger_16p"]["text_pages"] == 16
    assert manifest["documents"]["ledger_16p"]["raster_pages"] == 0
    assert manifest["documents"]["field_notes_16p"]["text_pages"] == 8
    assert manifest["documents"]["field_notes_16p"]["raster_pages"] == 8
    assert manifest["documents"]["field_notes_16p"]["raster_fill_gray"] == 155

    for pdf_name in ("ledger_16p.pdf", "field_notes_16p.pdf"):
        raw = (FIXTURE_DIR / pdf_name).read_bytes()
        assert b"/CreationDate" not in raw
        assert b"/ModDate" not in raw


def test_regression_v1_generation_is_byte_deterministic(tmp_path: Path) -> None:
    gen = _load_fixture_mod()
    gen.generate_all(tmp_path)
    expected_names = (
        "coding_protected_patch.json",
        "field_notes_16p.md",
        "field_notes_16p.pdf",
        "holdout_reservation.json",
        "ledger_16p.md",
        "ledger_16p.pdf",
        "manifest.json",
    )
    for name in expected_names:
        assert (tmp_path / name).read_bytes() == (FIXTURE_DIR / name).read_bytes(), f"non-deterministic file: {name}"


def test_regression_v1_coding_vectors_and_negative_controls() -> None:
    gen = _load_fixture_mod()
    doc = json.loads((FIXTURE_DIR / "coding_protected_patch.json").read_text(encoding="utf-8"))
    assert len(doc["vectors"]) == 6
    assert {v["task_kind"] for v in doc["vectors"]} == {"completion", "infill", "protected_patch"}

    for vec in doc["vectors"]:
        # Reference passes AST protection check and all assertions.
        gen.check_protected_functions_unchanged(vec["original_source"], vec["reference_solution"], vec["protected_functions"])
        ns: dict[str, Any] = {}
        exec(compile(vec["reference_solution"], f"{vec['id']}.py", "exec"), ns)  # noqa: S102
        for stmt in vec["tests"]:
            exec(compile(stmt, f"{vec['id']}_test.py", "exec"), ns)  # noqa: S102

        neg = vec["negative_controls"]
        # syntax_error fails AST/compile.
        with pytest.raises(ValueError, match="syntax error"):
            gen.check_protected_functions_unchanged(vec["original_source"], neg["syntax_error"], vec["protected_functions"])
        # wrong_behavior fails at least one test.
        ns_bad: dict[str, Any] = {}
        exec(compile(neg["wrong_behavior"], f"{vec['id']}_bad.py", "exec"), ns_bad)  # noqa: S102
        failed = False
        for stmt in vec["tests"]:
            try:
                exec(compile(stmt, f"{vec['id']}_test.py", "exec"), ns_bad)  # noqa: S102
            except Exception:
                failed = True
                break
        assert failed, f"{vec['id']} wrong_behavior unexpectedly passed tests"
        # protected_edit and missing_protected fail AST protection check.
        if "protected_edit" in neg:
            with pytest.raises(ValueError, match="was modified"):
                gen.check_protected_functions_unchanged(vec["original_source"], neg["protected_edit"], vec["protected_functions"])
        if "missing_protected" in neg:
            with pytest.raises(ValueError, match="missing from candidate_source"):
                gen.check_protected_functions_unchanged(vec["original_source"], neg["missing_protected"], vec["protected_functions"])


@pytest.mark.parametrize(
    "mutation",
    [
        "blind_true",
        "bad_lineage",
        "bad_provenance",
        "missing_file",
        "pdf_tamper",
        "swap_raster_digest",
        "swap_text_digest",
        "missing_mandatory_field",
        "swapped_reading_order",
        "ledger_arithmetic_error",
        "coding_blind_true",
        "coding_protected_mutated",
    ],
)
def test_regression_v1_verifier_rejects_tampering(tmp_path: Path, mutation: str) -> None:
    gen = _load_fixture_mod()
    work = tmp_path / "reg"
    shutil.copytree(FIXTURE_DIR, work)
    mpath = work / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    if mutation == "blind_true":
        manifest["blind_confirmation_eligible"] = True
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "bad_lineage":
        manifest["lineage"] = "real_world_blind"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "bad_provenance":
        manifest["provenance"]["deterministic"] = False
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "missing_file":
        (work / "ledger_16p.md").unlink()
    elif mutation == "pdf_tamper":
        raw = bytearray((work / "ledger_16p.pdf").read_bytes())
        raw[-2] ^= 0x01
        (work / "ledger_16p.pdf").write_bytes(bytes(raw))
    elif mutation == "swap_raster_digest":
        p = manifest["documents"]["field_notes_16p"]["pages"]
        p[0]["raster_sha256"], p[1]["raster_sha256"] = p[1]["raster_sha256"], p[0]["raster_sha256"]
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "swap_text_digest":
        p = manifest["documents"]["ledger_16p"]["pages"]
        p[0]["text_multiset_sha256"], p[1]["text_multiset_sha256"] = p[1]["text_multiset_sha256"], p[0]["text_multiset_sha256"]
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "missing_mandatory_field":
        md = (work / "ledger_16p.md").read_text(encoding="utf-8").replace("LDG-0001", "LDG-9999", 1)
        (work / "ledger_16p.md").write_text(md, encoding="utf-8")
        _rehash_manifest_file(work, "ledger_16p.md")
    elif mutation == "swapped_reading_order":
        md = (work / "field_notes_16p.md").read_text(encoding="utf-8")
        md = md.replace("NOTE-02-ALPHA", "__TMP__").replace("NOTE-02-OMEGA", "NOTE-02-ALPHA").replace("__TMP__", "NOTE-02-OMEGA")
        (work / "field_notes_16p.md").write_text(md, encoding="utf-8")
        _rehash_manifest_file(work, "field_notes_16p.md")
    elif mutation == "ledger_arithmetic_error":
        manifest["documents"]["ledger_16p"]["grand_total_cents"] += 1
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "coding_blind_true":
        cpath = work / "coding_protected_patch.json"
        cdoc = json.loads(cpath.read_text(encoding="utf-8"))
        cdoc["blind_confirmation_eligible"] = True
        cpath.write_text(json.dumps(cdoc), encoding="utf-8")
        _rehash_manifest_file(work, "coding_protected_patch.json")
    elif mutation == "coding_protected_mutated":
        cpath = work / "coding_protected_patch.json"
        cdoc = json.loads(cpath.read_text(encoding="utf-8"))
        v = next(x for x in cdoc["vectors"] if x["id"] == "patch_01_fee_tier")
        v["reference_solution"] = v["negative_controls"]["protected_edit"]
        v["sha256"] = _canonical_sha({k: val for k, val in v.items() if k != "sha256"})
        cpath.write_text(json.dumps(cdoc), encoding="utf-8")
        for mv in manifest["coding"]["vectors"]:
            if mv["id"] == "patch_01_fee_tier":
                mv["sha256"] = v["sha256"]
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        _rehash_manifest_file(work, "coding_protected_patch.json")

    with pytest.raises(ValueError):
        gen.verify_regression_fixtures(work)


@pytest.mark.parametrize(
    "mutation",
    [
        "unsealed",
        "outcomes_revealed",
        "defaults_selected",
        "forbidden_score_key",
        "family_overlap",
        "repo_overlap",
        "too_few_cases",
        "synthetic_in_confirm",
        "bad_case_sha",
        "bad_reservation_sha",
        "lockfile_mismatch",
        "personal_path",
    ],
)
def test_holdout_reservation_rejects_leakage_and_tampering(mutation: str) -> None:
    gen = _load_fixture_mod()
    res = json.loads((FIXTURE_DIR / "holdout_reservation.json").read_text(encoding="utf-8"))
    check_lock = None

    if mutation == "unsealed":
        res["sealed"] = False
        _rehash_reservation(res)
    elif mutation == "outcomes_revealed":
        res["outcomes_revealed"] = True
        _rehash_reservation(res)
    elif mutation == "defaults_selected":
        res["defaults_selected"] = True
        res["selected_default"] = "q4_g64"
        _rehash_reservation(res)
    elif mutation == "forbidden_score_key":
        res["subtasks"]["layout-conversion"]["fit"][0]["score"] = 0.91
        _rehash_reservation(res)
    elif mutation == "family_overlap":
        c = res["subtasks"]["layout-conversion"]["confirm"][0]
        c["source_family"] = res["subtasks"]["layout-conversion"]["fit"][0]["source_family"]
        _rehash_case("layout-conversion", "confirm", c)
        _rehash_reservation(res)
    elif mutation == "repo_overlap":
        c = res["subtasks"]["layout-conversion"]["confirm"][0]
        c["repo_id"] = res["subtasks"]["layout-conversion"]["select"][0]["repo_id"]
        _rehash_case("layout-conversion", "confirm", c)
        _rehash_reservation(res)
    elif mutation == "too_few_cases":
        res["subtasks"]["structured-extraction"]["fit"].pop()
        res["subtasks"]["structured-extraction"]["fit"].pop()
        _rehash_reservation(res)
    elif mutation == "synthetic_in_confirm":
        c = res["subtasks"]["layout-conversion"]["confirm"][0]
        c["lineage"] = "synthetic_regression_only"
        _rehash_reservation(res)
    elif mutation == "bad_case_sha":
        res["subtasks"]["layout-conversion"]["confirm"][0]["case_sha256"] = "0" * 64
        _rehash_reservation(res)
    elif mutation == "bad_reservation_sha":
        res["reservation_sha256"] = "f" * 64
    elif mutation == "lockfile_mismatch":
        c = res["subtasks"]["layout-conversion"]["fit"][0]
        c["artifact_digest"] = "a" * 64
        c["artifact_sha256"] = "a" * 64
        _rehash_case("layout-conversion", "fit", c)
        _rehash_reservation(res)
        check_lock = LOCKFILE_PATH
    elif mutation == "personal_path":
        res["note"] = "stored at /" + "Users/alice/local"
        _rehash_reservation(res)

    with pytest.raises(ValueError):
        gen.verify_holdout_reservation(res, lockfile_path=check_lock)


def test_ldlq_edge_shapes_and_dequantize_validation() -> None:
    # K=0 / M=0 rejected.
    with pytest.raises(ValueError):
        lc.quantize_ldlq_2bit_f64(np.zeros((0, 4)), np.eye(4))
    with pytest.raises(ValueError):
        lc.quantize_ldlq_2bit_f64(np.zeros((4, 0)), np.zeros((0, 0)))
    # Mismatched H shape rejected BEFORE Cholesky (even if H is negative-definite/non-square).
    with pytest.raises(ValueError, match="incompatible"):
        lc.quantize_ldlq_2bit_f64(np.ones((2, 4)), -np.eye(3), damp_ratio=0.0)
    with pytest.raises(ValueError, match="incompatible"):
        lc.quantize_ldlq_2bit_f64(np.ones((2, 4)), np.ones((2, 3)))

    # K=1 and group_size > K work cleanly.
    res_k1 = lc.quantize_ldlq_2bit_f64(np.array([[0.7], [-0.3]]), np.array([[2.0]]), group_size=16)
    assert res_k1["loss_identity_rel_err"] < 1e-12
    assert res_k1["packed_codes"].shape == (2, 1)

    res_big_g = lc.quantize_ldlq_2bit_f64(np.ones((3, 5)), np.eye(5), group_size=128)
    assert res_big_g["loss_identity_rel_err"] < 1e-12
    assert res_big_g["scales"].shape == (3, 1)

    # Zero, singular rank-1, and tiny H with positive damping pass; zero/singular with damp=0 raise LinAlgError.
    rng = np.random.default_rng(5)
    w = rng.standard_normal((4, 8))
    h_zero = np.zeros((8, 8))
    assert lc.quantize_ldlq_2bit_f64(w, h_zero, damp_ratio=0.01)["loss_identity_rel_err"] < 1e-12
    with pytest.raises(np.linalg.LinAlgError):
        lc.quantize_ldlq_2bit_f64(w, h_zero, damp_ratio=0.0)

    v = np.ones((8, 1))
    h_sing = v @ v.T
    assert lc.quantize_ldlq_2bit_f64(w, h_sing, damp_ratio=0.01)["loss_identity_rel_err"] < 1e-12
    with pytest.raises(np.linalg.LinAlgError):
        lc.quantize_ldlq_2bit_f64(w, h_sing, damp_ratio=0.0)

    h_tiny = 1e-300 * np.eye(8)
    assert lc.quantize_ldlq_2bit_f64(w, h_tiny, damp_ratio=0.01)["loss_identity_rel_err"] < 1e-12

    # dequantize_ldlq_2bit_f64 validation.
    packed = np.zeros((2, 2), dtype=np.uint8)
    scales = np.ones((2, 1), dtype=np.float64)
    gidx = np.zeros((2, 1), dtype=np.uint8)
    levels = np.array([[-1.0, 0.0, 1.0, 2.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        lc.dequantize_ldlq_2bit_f64(packed, scales, gidx, levels, k_dim=8, group_size=0)
    with pytest.raises(ValueError):
        lc.dequantize_ldlq_2bit_f64(packed, scales, gidx, levels, k_dim=8, group_size=True)
    with pytest.raises(ValueError):
        lc.dequantize_ldlq_2bit_f64(np.zeros((2,), dtype=np.uint8), scales, gidx, levels, k_dim=8, group_size=8)
    with pytest.raises(ValueError):
        lc.dequantize_ldlq_2bit_f64(packed, np.ones((2, 2)), gidx, levels, k_dim=8, group_size=8)
    with pytest.raises(ValueError):
        lc.dequantize_ldlq_2bit_f64(packed, scales, np.zeros((2, 2), dtype=np.uint8), levels, k_dim=8, group_size=8)
    with pytest.raises(ValueError):
        lc.dequantize_ldlq_2bit_f64(packed, scales, np.array([[1], [0]], dtype=np.uint8), levels, k_dim=8, group_size=8)


@pytest.mark.parametrize(
    "bypass",
    [
        "duplicate_top_level_def",
        "redef_in_if",
        "redef_in_for",
        "redef_in_try",
        "redef_in_with",
        "redef_in_match",
        "class_shadow",
        "assign_shadow",
        "annassign_shadow",
        "augassign_shadow",
        "namedexpr_shadow",
        "delete_protected",
        "import_shadow",
        "importfrom_shadow",
        "except_as_shadow",
        "match_as_shadow",
        "match_star_shadow",
        "match_mapping_shadow",
        "global_stmt",
        "attr_code_write",
        "attr_defaults_write",
        "attr_kwdefaults_write",
        "attr_globals_write",
        "globals_subscript_write",
        "for_target_shadow",
        "with_as_shadow",
    ],
)
def test_check_protected_functions_rejects_ast_bypasses(bypass: str) -> None:
    gen = _load_fixture_mod()
    orig = "def fee_cents(amount: int) -> int:\n    return (amount * 3) // 100\n"
    snippets = {
        "duplicate_top_level_def": orig + orig,
        "redef_in_if": orig + "if True:\n    def fee_cents(amount): return 0\n",
        "redef_in_for": orig + "for _ in [1]:\n    def fee_cents(amount): return 0\n",
        "redef_in_try": orig + "try:\n    async def fee_cents(amount): return 0\nexcept Exception:\n    pass\n",
        "redef_in_with": orig + "with ctx():\n    def fee_cents(amount): return 0\n",
        "redef_in_match": orig + "match 1:\n    case 1:\n        def fee_cents(amount): return 0\n",
        "class_shadow": orig + "class fee_cents:\n    pass\n",
        "assign_shadow": orig + "fee_cents = lambda x: 0\n",
        "annassign_shadow": orig + "fee_cents: int = 0\n",
        "augassign_shadow": orig + "fee_cents += 1\n",
        "namedexpr_shadow": orig + "x = [(fee_cents := 0) for _ in (1,)]\n",
        "delete_protected": orig + "del fee_cents\n",
        "import_shadow": orig + "import math as fee_cents\n",
        "importfrom_shadow": orig + "from math import sin as fee_cents\n",
        "except_as_shadow": orig + "try:\n    1/0\nexcept Exception as fee_cents:\n    pass\n",
        "match_as_shadow": orig + "match 1:\n    case fee_cents:\n        pass\n",
        "match_star_shadow": orig + "match [1, 2]:\n    case [*fee_cents]:\n        pass\n",
        "match_mapping_shadow": orig + "match {'a': 1}:\n    case {**fee_cents}:\n        pass\n",
        "global_stmt": orig + "def evil():\n    global fee_cents\n    fee_cents = 0\n",
        "attr_code_write": orig + "fee_cents.__code__ = (lambda x: 0).__code__\n",
        "attr_defaults_write": orig + "fee_cents.__defaults__ = (0,)\n",
        "attr_kwdefaults_write": orig + "fee_cents.__kwdefaults__ = {}\n",
        "attr_globals_write": orig + "fee_cents.__globals__ = {}\n",
        "globals_subscript_write": orig + "def evil():\n    globals()['fee_cents'] = lambda x: 0\n",
        "for_target_shadow": orig + "for fee_cents in [1]:\n    pass\n",
        "with_as_shadow": orig + "with ctx() as fee_cents:\n    pass\n",
    }
    with pytest.raises(ValueError):
        gen.check_protected_functions_unchanged(orig, snippets[bypass], ["fee_cents"])


def test_check_protected_functions_rejects_bare_str_and_allows_local_var() -> None:
    gen = _load_fixture_mod()
    orig = "def fee_cents(amount: int) -> int:\n    return (amount * 3) // 100\n"
    benign = (
        orig
        + "def other(x: int) -> int:\n"
        + "    fee_cents = x + 1\n"
        + "    y = (fee_cents := fee_cents * 2)\n"
        + "    return y\n"
        + "class Holder:\n"
        + "    fee_cents = 7\n"
    )
    gen.check_protected_functions_unchanged(orig, benign, ["fee_cents"])
    with pytest.raises(TypeError):
        gen.check_protected_functions_unchanged(orig, orig, "fee_cents")
    with pytest.raises(TypeError):
        gen.check_protected_functions_unchanged(orig, orig, b"fee_cents")


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate_md_page",
        "bad_pdf_filename",
        "page_subtotal_mismatch",
        "embedded_image_sha_mismatch",
        "coding_personal_path_file_uri",
        "pdf_contains_id_token",
    ],
)
def test_regression_v1_verifier_p2_4_checks(tmp_path: Path, mutation: str) -> None:
    gen = _load_fixture_mod()
    work = tmp_path / "reg2"
    shutil.copytree(FIXTURE_DIR, work)
    mpath = work / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    if mutation == "duplicate_md_page":
        md = (work / "ledger_16p.md").read_text(encoding="utf-8").replace("## Page 02", "## Page 01", 1)
        (work / "ledger_16p.md").write_text(md, encoding="utf-8")
        _rehash_manifest_file(work, "ledger_16p.md")
    elif mutation == "bad_pdf_filename":
        manifest["documents"]["ledger_16p"]["pdf"] = "field_notes_16p.pdf"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "page_subtotal_mismatch":
        manifest["documents"]["ledger_16p"]["pages"][0]["subtotal_cents"] += 1
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "embedded_image_sha_mismatch":
        manifest["documents"]["field_notes_16p"]["pages"][1]["embedded_image_sha256"] = "0" * 64
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
    elif mutation == "coding_personal_path_file_uri":
        cpath = work / "coding_protected_patch.json"
        cdoc = json.loads(cpath.read_text(encoding="utf-8"))
        cdoc["note"] = "file:///" + "Users/alice/leak.py"
        cpath.write_text(json.dumps(cdoc), encoding="utf-8")
        _rehash_manifest_file(work, "coding_protected_patch.json")
    elif mutation == "pdf_contains_id_token":
        pdf_p = work / "ledger_16p.pdf"
        pdf_p.write_bytes(pdf_p.read_bytes() + b"\n% /ID [<00> <00>]\n")
        _rehash_manifest_file(work, "ledger_16p.pdf")

    with pytest.raises(ValueError):
        gen.verify_regression_fixtures(work)


def test_holdout_reservation_license_size_gated_dup_artifact_and_families(tmp_path: Path) -> None:
    gen = _load_fixture_mod()
    base = json.loads((FIXTURE_DIR / "holdout_reservation.json").read_text(encoding="utf-8"))

    # Popping 1 case from structured-extraction.fit leaves 2 cases from 1 family -> rejected.
    r_fam = json.loads(json.dumps(base))
    r_fam["subtasks"]["structured-extraction"]["fit"].pop()
    _rehash_reservation(r_fam)
    with pytest.raises(ValueError, match="distinct source families"):
        gen.verify_holdout_reservation(r_fam)

    # Duplicate (repo_id, revision, artifact_path) with distinct case_id -> rejected.
    r_dup = json.loads(json.dumps(base))
    dup = dict(r_dup["subtasks"]["layout-conversion"]["fit"][0])
    dup["case_id"] = "layout_fit_dup_artifact"
    _rehash_case("layout-conversion", "fit", dup)
    r_dup["subtasks"]["layout-conversion"]["fit"].append(dup)
    _rehash_reservation(r_dup)
    with pytest.raises(ValueError, match="duplicate artifact"):
        gen.verify_holdout_reservation(r_dup)

    # License mismatch against lockfile -> rejected.
    r_lic = json.loads(json.dumps(base))
    r_lic["subtasks"]["layout-conversion"]["fit"][0]["license"] = "Apache-2.0"
    _rehash_reservation(r_lic)
    with pytest.raises(ValueError, match="license"):
        gen.verify_holdout_reservation(r_lic, lockfile_path=LOCKFILE_PATH)

    # Artifact size mismatch against lockfile -> rejected.
    r_sz = json.loads(json.dumps(base))
    r_sz["subtasks"]["layout-conversion"]["fit"][0]["artifact_size"] += 1
    _rehash_reservation(r_sz)
    with pytest.raises(ValueError, match="artifact_size"):
        gen.verify_holdout_reservation(r_sz, lockfile_path=LOCKFILE_PATH)

    # Lockfile gated=True -> rejected.
    lock_copy = json.loads(LOCKFILE_PATH.read_text(encoding="utf-8"))
    lock_copy["datasets"]["fintabnet_otsl"]["gated"] = True
    lock_p = tmp_path / "lock.json"
    lock_p.write_text(json.dumps(lock_copy), encoding="utf-8")
    with pytest.raises(ValueError, match="gated=false"):
        gen.verify_holdout_reservation(base, lockfile_path=lock_p)

    # Broadened '=' leak prefix caught.
    r_eq = json.loads(json.dumps(base))
    r_eq["note"] = "dir=/" + "Users/bob/x"
    _rehash_reservation(r_eq)
    with pytest.raises(ValueError, match="Personal path"):
        gen.verify_holdout_reservation(r_eq)
