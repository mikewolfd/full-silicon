"""Exercise the public storage and compiler guard without a device."""

from pathlib import Path

import numpy as np
import pytest

from fast_shared import prefix_disk as disk, spill_guard
from fast_shared.gateway import _estimate_qwen4_from_config, build_parser


def test_public_cli_and_stock_budget():
    assert build_parser().parse_args(["models"]).command == "models"
    config = {
        "num_hidden_layers": 4,
        "hidden_size": 64,
        "num_experts": 8,
        "moe_intermediate_size": 256,
        "vocab_size": 512,
        "quantization": {"bits": 4, "group_size": 64},
    }
    options = dict(load_vision=False, load_mtp_eager=False, ple_mmap=False, mmap_emb=False)
    full = _estimate_qwen4_from_config(config, resident_head=True, **options)
    cold = _estimate_qwen4_from_config(config, resident_head=False, **options)
    assert full > cold > 0


def test_reject_unknown_snapshot_encoding_before_allocating(tmp_path):
    with pytest.raises(ValueError, match="snapshot_codec"):
        disk.PrefixDiskStore(tmp_path / "cache", snapshot_codec="unknown")
    assert not (tmp_path / "cache").exists()
    with pytest.raises(ValueError, match="Unsupported blob codec"):
        disk._collect_read_blobs({"__t": "mx", "o": 0, "n": 2**40, "c": "unknown"}, [])


def test_raw_snapshot_size_and_contents():
    src = np.arange(512, dtype=np.int32)
    encoder = disk._SectionEncoder()
    encoder.encode((src, b"ok"))
    assert encoder.min_encoded_bytes() == src.nbytes + 2
    views = encoder.prepare_views()
    try:
        assert [(offset, size) for offset, size, _ in views] == [(0, src.nbytes), (src.nbytes, 2)]
        assert bytes(views[0][2]) == src.tobytes()
        assert bytes(views[1][2]) == b"ok"
    finally:
        disk._release_views(views)


def test_spill_check_rejects_unmeasured_or_spilling_kernels(monkeypatch):
    specs = spill_guard.collect_repo_kernels(Path.cwd(), modules=["fast_shared.sparse_kv"])
    assert len(specs) == 3
    assert all(spec.func_name in spec.raw_msl for spec in specs)
    args = ["--module", "fast_shared.sparse_kv"]
    for spill, expected in ((0, 0), (None, 1), (4, 1)):
        def audit(specs, **kwargs):
            return [
                spill_guard.KernelAuditResult(
                    spec.key, spec.package, spec.module, spec.label, "ok", True,
                    spill, None, None, None, None, False,
                )
                for spec in specs
            ]

        monkeypatch.setattr(spill_guard, "audit_kernel_specs", audit)
        assert spill_guard.main(args) == expected

def test_recurrent_state_public_formats():
    from fast_shared.gdn_kernels import (
        dequantize_gdn_state, gdn_layer_state_mode, normalize_gdn_state_mode,
    )
    assert gdn_layer_state_mode("int8_blk32", 0) == "fp32"
    assert gdn_layer_state_mode("int8_blk32", 1) == "int8_blk32"
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_gdn_state_mode("unknown")
    with pytest.raises(ValueError, match="pair"):
        dequantize_gdn_state((None, None, None))
    with pytest.raises(ValueError, match="Incompatible"):
        disk._validate_header_codec_versions({"codec_versions": {"foreign": "v1"}}, has_snap=False)
