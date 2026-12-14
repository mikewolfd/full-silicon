"""Pure-CPU unit tests for ``fast_shared.ane_hadamard`` and lazy ``fast_shared`` exports (`fs-maku`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import fast_shared.ane_hadamard as ah
from fast_shared.ane_hadamard import (
    ANE_FFN_INPUT_BLOCK,
    DEFAULT_HADAMARD_SEED,
    hadamard_matrix,
    hadamard_rotate_blocks,
    make_hadamard_signs,
)


def test_hadamard_matrix_orthogonality_and_validation() -> None:
    for n in (1, 4, 16, ANE_FFN_INPUT_BLOCK, 512):
        h = hadamard_matrix(n)
        assert h.dtype == np.float32
        assert h.shape == (n, n)
        gram = h @ h.T
        np.testing.assert_allclose(gram, np.eye(n, dtype=np.float32) * float(n), atol=1e-4, rtol=1e-4)

    for bad in (0, -4, 3, 12, 130):
        with pytest.raises(ValueError, match="power of 2"):
            hadamard_matrix(bad)


def test_make_hadamard_signs_determinism_and_validation() -> None:
    s1 = make_hadamard_signs(256)
    s2 = make_hadamard_signs(256, seed=DEFAULT_HADAMARD_SEED)
    s3 = make_hadamard_signs(256, seed=DEFAULT_HADAMARD_SEED + 1)
    assert s1.dtype == np.float32
    assert s1.shape == (256,)
    assert set(np.unique(s1).tolist()) == {-1.0, 1.0}
    assert np.array_equal(s1, s2)
    assert not np.array_equal(s1, s3)

    for bad in (0, -16):
        with pytest.raises(ValueError, match="positive"):
            make_hadamard_signs(bad)


def test_hadamard_rotate_blocks_preserves_inner_products_1d_2d_3d() -> None:
    rng = np.random.default_rng(2026)
    dim = 512
    signs = make_hadamard_signs(dim)

    # 1D
    v1 = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
    v2 = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
    r1 = hadamard_rotate_blocks(v1, ANE_FFN_INPUT_BLOCK, signs)
    r2 = hadamard_rotate_blocks(v2, ANE_FFN_INPUT_BLOCK, signs)
    np.testing.assert_allclose(float(r1 @ r2), float(v1 @ v2), atol=1e-3, rtol=1e-4)

    # 2D with and without signs
    x = rng.normal(0.0, 1.0, size=(6, dim)).astype(np.float32)
    w = rng.normal(0.0, 1.0, size=(10, dim)).astype(np.float32)
    xr = hadamard_rotate_blocks(x, ANE_FFN_INPUT_BLOCK, signs)
    wr = hadamard_rotate_blocks(w, ANE_FFN_INPUT_BLOCK, signs)
    np.testing.assert_allclose(xr @ wr.T, x @ w.T, atol=1e-3, rtol=1e-4)

    xr_ns = hadamard_rotate_blocks(x, ANE_FFN_INPUT_BLOCK, None)
    wr_ns = hadamard_rotate_blocks(w, ANE_FFN_INPUT_BLOCK, None)
    np.testing.assert_allclose(xr_ns @ wr_ns.T, x @ w.T, atol=1e-3, rtol=1e-4)

    # 3D batch
    t = rng.normal(0.0, 1.0, size=(2, 4, dim)).astype(np.float32)
    tr = hadamard_rotate_blocks(t, ANE_FFN_INPUT_BLOCK, signs)
    assert tr.shape == t.shape
    np.testing.assert_allclose(
        np.linalg.norm(tr, axis=-1),
        np.linalg.norm(t, axis=-1),
        atol=1e-3,
        rtol=1e-4,
    )

    with pytest.raises(ValueError, match=">= 1D"):
        hadamard_rotate_blocks(np.array(1.0, dtype=np.float32), 128)
    with pytest.raises(ValueError, match="divisible"):
        hadamard_rotate_blocks(np.zeros((2, 130), dtype=np.float32), 128)
    with pytest.raises(ValueError, match="signs shape"):
        hadamard_rotate_blocks(np.zeros((2, 256), dtype=np.float32), 128, np.ones(128, dtype=np.float32))


def test_ane_ffn_reexports_exact_ane_hadamard_symbols() -> None:
    import fast_shared.ane_ffn as af

    assert af.ANE_FFN_INPUT_BLOCK == ah.ANE_FFN_INPUT_BLOCK
    assert af.DEFAULT_HADAMARD_SEED == ah.DEFAULT_HADAMARD_SEED
    assert af.hadamard_matrix is ah.hadamard_matrix
    assert af.make_hadamard_signs is ah.make_hadamard_signs
    assert af.hadamard_rotate_blocks is ah.hadamard_rotate_blocks
    assert set(ah.__all__) == {
        "ANE_FFN_INPUT_BLOCK",
        "DEFAULT_HADAMARD_SEED",
        "hadamard_matrix",
        "hadamard_rotate_blocks",
        "make_hadamard_signs",
    }


def test_ane_hadamard_clean_subprocess_zero_mlx_zero_ctypes_zero_ane_ffn() -> None:
    # Static AST audit: ane_hadamard.py itself must only import pure stdlib + numpy (zero mlx/ctypes/ane_ffn)
    src_path = Path(ah.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    direct_imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                direct_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            direct_imports.add(node.module.split(".")[0])
    assert direct_imports <= {"__future__", "functools", "math", "numpy"}

    # Clean subprocess runtime audit: importing fast_shared.ane_hadamard never pulls in mlx or ane_ffn
    code = """
import json, sys
import fast_shared.ane_hadamard as ah
h = ah.hadamard_matrix(128)
s = ah.make_hadamard_signs(256)
y = ah.hadamard_rotate_blocks(s[None, :], ah.ANE_FFN_INPUT_BLOCK, s)
print(json.dumps({
    "shape": list(y.shape),
    "mlx_loaded": any(m == "mlx" or m.startswith("mlx.") for m in sys.modules),
    "ane_ffn_loaded": "fast_shared.ane_ffn" in sys.modules,
}))
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    payload = json.loads(out)
    assert payload["shape"] == [1, 256]
    assert payload["mlx_loaded"] is False
    assert payload["ane_ffn_loaded"] is False


def test_bare_import_fast_shared_skips_ane_ffn_and_resolves_lazy_exports() -> None:
    code = """
import json, sys
import fast_shared

after_bare = {
    "ane_ffn": "fast_shared.ane_ffn" in sys.modules,
    "ane_hadamard": "fast_shared.ane_hadamard" in sys.modules,
    "mesc_pruner": "fast_shared.mesc_pruner" in sys.modules,
}

# Accessing Hadamard helper loads ane_hadamard ONLY, never ane_ffn
rot = fast_shared.hadamard_rotate_blocks
after_hadamard = {
    "ane_ffn": "fast_shared.ane_ffn" in sys.modules,
    "ane_hadamard": "fast_shared.ane_hadamard" in sys.modules,
    "mesc_pruner": "fast_shared.mesc_pruner" in sys.modules,
}

# Accessing MESC & PoTAS lazy exports resolves identically
import fast_shared.ane_hadamard as ah_mod
assert rot is ah_mod.hadamard_rotate_blocks
assert fast_shared.ANE_FFN_INPUT_BLOCK == ah_mod.ANE_FFN_INPUT_BLOCK
assert fast_shared.DEFAULT_HADAMARD_SEED == ah_mod.DEFAULT_HADAMARD_SEED
assert fast_shared.hadamard_matrix is ah_mod.hadamard_matrix
assert fast_shared.make_hadamard_signs is ah_mod.make_hadamard_signs

mesc_cls = fast_shared.MescPrunerIndex
mesc_dec = fast_shared.MescGateDecision
mesc_eval = fast_shared.evaluate_mesc_gate
mesc_should = fast_shared.should_enable_mesc_pruner
import fast_shared.mesc_pruner as mp_mod
assert mesc_cls is mp_mod.MescPrunerIndex
assert mesc_dec is mp_mod.MescGateDecision
assert mesc_eval is mp_mod.evaluate_mesc_gate
assert mesc_should is mp_mod.should_enable_mesc_pruner

potas_cfg = fast_shared.PoTASConfig
potas_cal = fast_shared.PoTASCalibrator
import fast_shared.potas as potas_mod
assert potas_cfg is potas_mod.PoTASConfig
assert potas_cal is potas_mod.PoTASCalibrator

# Accessing legacy ane_ffn symbol still resolves lazily
ane_wave = fast_shared.AneWave
import fast_shared.ane_ffn as af_mod
assert ane_wave is af_mod.AneWave

required_all = {
    "ANE_FFN_INPUT_BLOCK",
    "DEFAULT_HADAMARD_SEED",
    "hadamard_matrix",
    "hadamard_rotate_blocks",
    "make_hadamard_signs",
    "MescPrunerIndex",
    "MescGateDecision",
    "evaluate_mesc_gate",
    "should_enable_mesc_pruner",
    "PoTASConfig",
    "PoTASCalibrator",
    "AneWave",
}
missing_all = sorted(required_all - set(fast_shared.__all__))
print(json.dumps({
    "after_bare": after_bare,
    "after_hadamard": after_hadamard,
    "ane_ffn_after_legacy": "fast_shared.ane_ffn" in sys.modules,
    "missing_all": missing_all,
}))
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    payload = json.loads(out)
    assert payload["after_bare"] == {
        "ane_ffn": False,
        "ane_hadamard": False,
        "mesc_pruner": False,
    }
    assert payload["after_hadamard"] == {
        "ane_ffn": False,
        "ane_hadamard": True,
        "mesc_pruner": False,
    }
    assert payload["ane_ffn_after_legacy"] is True
    assert payload["missing_all"] == []


def test_build_ane_models_imports_from_ane_hadamard_not_ane_ffn() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script_path = repo_root / "packages" / "fast-gemma4" / "scripts" / "build_ane_models.py"
    assert script_path.is_file()
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))

    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)

    assert "fast_shared.ane_hadamard" in imported_modules
    assert "fast_shared.ane_ffn" not in imported_modules
