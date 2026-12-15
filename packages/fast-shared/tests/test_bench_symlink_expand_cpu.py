"""Pure-CPU unit tests for canonical HF Hub symlink expansion in `fast_shared.bench` (fs-e4w5 Part A)."""

from __future__ import annotations

import mmap
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import pytest

from fast_shared.bench import (
    FourBucketMemoryProbe,
    _normalize_model_prefixes,
    _path_matches_prefixes,
    evict_mapped_files,
    probe_mapped_files,
)


def test_bench_imports_without_mlx_after_symlink_expansion_cpu() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
            "from fast_shared.bench import _normalize_model_prefixes; "
            "assert _normalize_model_prefixes(None) == (); print('ok')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "ok"


def test_normalize_model_prefixes_hf_hub_symlinks_and_safety_cpu(tmp_path: Path) -> None:
    hub_root = tmp_path / "models--org--demo"
    blobs = hub_root / "blobs"
    snap = hub_root / "snapshots" / "rev1234"
    optiq = snap / "optiq"
    ext_mlpkg = tmp_path / "external_bundle.mlpackage"
    nested_weights = snap / "nested.mlpackage" / "Data" / "com.apple.CoreML" / "weights"

    for d in (blobs, optiq, ext_mlpkg / "Data", nested_weights):
        d.mkdir(parents=True)

    blob_sf1 = blobs / "sha_sf1"
    blob_sf2 = blobs / "sha_sf2"
    blob_bin = blobs / "sha_bin"
    blob_gguf = blobs / "sha_gguf"
    blob_npz = blobs / "sha_npz"
    blob_optiq = blobs / "sha_optiq"
    blob_mlw = blobs / "sha_mlw"
    blob_cfg = blobs / "sha_cfg"
    blob_unrelated = blobs / "sha_unrelated"
    for bf in (blob_sf1, blob_sf2, blob_bin, blob_gguf, blob_npz, blob_optiq, blob_mlw, blob_cfg, blob_unrelated):
        bf.write_bytes(b"data")

    # Standard HF Hub relative symlinks
    (snap / "model-00001-of-00002.safetensors").symlink_to(Path("..") / ".." / "blobs" / "sha_sf1")
    (snap / "model-00002-of-00002.safetensors").symlink_to(Path("..") / ".." / "blobs" / "sha_sf2")
    (snap / "duplicate_shard.safetensors").symlink_to(Path("..") / ".." / "blobs" / "sha_sf1")
    (snap / "pytorch_model.bin").symlink_to(Path("..") / ".." / "blobs" / "sha_bin")
    (snap / "model.gguf").symlink_to(Path("..") / ".." / "blobs" / "sha_gguf")
    (snap / "weights.npz").symlink_to(Path("..") / ".." / "blobs" / "sha_npz")
    # Depth-1 overlay and .mlpackage bundle variants
    (optiq / "layer0.safetensors").symlink_to(Path("..") / ".." / ".." / "blobs" / "sha_optiq")
    (snap / "enc.mlpackage").symlink_to(ext_mlpkg)
    (nested_weights / "weight.bin").symlink_to(Path("..") / ".." / ".." / ".." / ".." / ".." / "blobs" / "sha_mlw")
    # Internal symlink already inside snapshot dir (should not add redundant entry)
    local_real = snap / "local_real.safetensors"
    local_real.write_bytes(b"local")
    (snap / "local_alias.safetensors").symlink_to("local_real.safetensors")
    # Non-model extensions should NOT be expanded
    (snap / "config.json").symlink_to(Path("..") / ".." / "blobs" / "sha_cfg")
    (snap / "libfake.dylib").symlink_to(Path("..") / ".." / "blobs" / "sha_unrelated")
    # Chained symlink, symlinked intermediate dir, and embedded '..' after symlinked dir
    blobs_alias = hub_root / "blobs_alias"
    blobs_alias.symlink_to(blobs)
    chain_mid = snap / "chain_mid.safetensors"
    chain_mid.symlink_to(Path("..") / ".." / "blobs" / "sha_sf1")
    (snap / "chain_head.safetensors").symlink_to("chain_mid.safetensors")
    (snap / "via_alias.safetensors").symlink_to(Path("..") / ".." / "blobs_alias" / "sha_sf2")
    (snap / "via_alias_dotdot.safetensors").symlink_to(Path("..") / ".." / "blobs_alias" / ".." / "blobs" / "sha_sf2")
    # Broken symlink, symlink cycle, and directory self-cycle must never raise or hang
    (snap / "broken.safetensors").symlink_to(Path("..") / ".." / "blobs" / "missing_blob")
    (snap / "loop_a.safetensors").symlink_to("loop_b.safetensors")
    (snap / "loop_b.safetensors").symlink_to("loop_a.safetensors")
    (snap / "self_loop_dir").symlink_to(".")

    prefixes = _normalize_model_prefixes([snap])
    assert len(prefixes) == len(set(prefixes)), f"Duplicate prefixes returned: {prefixes}"

    snap_prefix = str(snap.resolve()).rstrip("/") + "/"
    assert prefixes[0] == snap_prefix

    for expected_file in (blob_sf1, blob_sf2, blob_bin, blob_gguf, blob_npz, blob_optiq, blob_mlw):
        rp = str(expected_file.resolve())
        assert rp in prefixes, f"Missing expanded blob {rp}"
        assert _path_matches_prefixes(rp, prefixes) is True

    # Symlinked .mlpackage directory bundle gets trailing slash and matches inner files
    ext_mlpkg_prefix = str(ext_mlpkg.resolve()).rstrip("/") + "/"
    assert ext_mlpkg_prefix in prefixes
    assert _path_matches_prefixes(ext_mlpkg_prefix + "Data/weight.bin", prefixes) is True

    # Local internal symlink matches via snap_prefix without duplicating exact file path
    assert str(local_real.resolve()) not in prefixes
    assert _path_matches_prefixes(str(local_real.resolve()), prefixes) is True

    # Unrelated sibling blob & non-model symlinks must NOT match
    assert _path_matches_prefixes(str(blob_unrelated.resolve()), prefixes) is False
    assert _path_matches_prefixes(str(blob_cfg.resolve()), prefixes) is False
    # Broken/loop/alias-unnormalized targets must NOT emit bogus prefixes
    assert all("missing_blob" not in p for p in prefixes)
    assert all("loop_" not in p for p in prefixes)
    assert all("blobs_alias" not in p for p in prefixes)

    # Exact file vs prefix boundary checks
    assert _path_matches_prefixes(str(blob_sf1.resolve()) + ".bak", prefixes) is False
    assert _path_matches_prefixes(str(snap.resolve()) + "_other/model.safetensors", prefixes) is False

    # Deduplication across repeated directory & explicit resolved file inputs
    dedup = _normalize_model_prefixes([snap, str(snap), snap / "model-00001-of-00002.safetensors", blob_sf1])
    assert dedup == prefixes

    # Top-level single file symlink, broken symlink (with and without trailing slash), '.', '/.', loops, non-existent
    assert _normalize_model_prefixes([snap / "model-00001-of-00002.safetensors"]) == (str(blob_sf1.resolve()),)
    assert _normalize_model_prefixes([snap / "broken.safetensors"]) == ()
    assert _normalize_model_prefixes([str(snap / "broken.safetensors") + "/"]) == ()
    dot_link = snap / "dot_self.mlpackage"
    dot_link.symlink_to(".")
    slash_dot_link = snap / "ext_dot.mlpackage"
    slash_dot_link.symlink_to(str(ext_mlpkg) + "/.")
    assert ext_mlpkg_prefix in _normalize_model_prefixes([snap])
    assert _normalize_model_prefixes([snap / "loop_a.safetensors"]) == ()
    dir_loop_a = tmp_path / "dloop_a"
    dir_loop_b = tmp_path / "dloop_b"
    dir_loop_a.symlink_to(dir_loop_b)
    dir_loop_b.symlink_to(dir_loop_a)
    assert _normalize_model_prefixes([dir_loop_a]) == ()
    assert _normalize_model_prefixes([dir_loop_a / "model.safetensors"]) == ()
    future_dir = tmp_path / "not_created_yet"
    future_prefixes = _normalize_model_prefixes([future_dir])
    assert future_prefixes == (os.path.realpath(str(future_dir)).rstrip("/") + "/",)
    assert _normalize_model_prefixes([]) == ()


def test_normalize_model_prefixes_overhead_under_1ms_cpu(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    snap = tmp_path / "snapshots" / "rev"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    for i in range(16):
        b = blobs / f"blob_{i:02d}"
        b.write_bytes(b"x")
        (snap / f"model-{i + 1:05d}-of-00016.safetensors").symlink_to(Path("..") / ".." / "blobs" / b.name)
    (snap / "config.json").write_text("{}", encoding="utf-8")

    # Warm filesystem dentry cache, then take median of 15 calls
    _normalize_model_prefixes([snap])
    samples_ms: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        res = _normalize_model_prefixes([snap])
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(res) == 17
    samples_ms.sort()
    median_ms = samples_ms[len(samples_ms) // 2]
    assert median_ms < 1.0, f"Expected _normalize_model_prefixes median < 1.0 ms, got {median_ms:.3f} ms"


def test_four_bucket_probe_attributes_hf_symlinked_blob_bytes_cpu(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    snap = tmp_path / "snapshots" / "rev_live"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)

    model_blob_size = 4 * 1024 * 1024  # 4 MiB
    other_blob_size = 2 * 1024 * 1024  # 2 MiB unrelated sibling in same blobs/ dir
    model_blob = blobs / "sha256_model_live"
    other_blob = blobs / "sha256_other_model"
    model_blob.write_bytes(b"\x5a" * model_blob_size)
    other_blob.write_bytes(b"\xa5" * other_blob_size)
    shard_link = snap / "model.safetensors"
    shard_link.symlink_to(Path("..") / ".." / "blobs" / model_blob.name)

    if platform.system() != "Darwin":
        res = probe_mapped_files([snap])
        assert res["available"] is False
        assert str(model_blob.resolve()) in res["model_directories"]
        return

    resolved_model = str(model_blob.resolve())
    resolved_other = str(other_blob.resolve())

    with open(shard_link, "rb") as fp_m, open(other_blob, "rb") as fp_o:
        mm_m = mmap.mmap(fp_m.fileno(), 0, access=mmap.ACCESS_READ)
        mm_o = mmap.mmap(fp_o.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            # Fault every page of both files into resident page tables
            _ = mm_m[::4096]
            _ = mm_o[::4096]

            mapped = probe_mapped_files([snap])
            assert mapped["available"] is True
            assert resolved_model in mapped["resident_by_path"]
            assert mapped["model_bytes"] >= model_blob_size
            # Unrelated sibling blob in blobs/ must NOT be attributed to this snapshot
            assert mapped["model_bytes"] < model_blob_size + other_blob_size
            assert mapped["shared_bytes"] >= mapped["resident_by_path"].get(resolved_other, 0)

            probe = FourBucketMemoryProbe(model_directories=[snap], daemon_reader=lambda _ns: ([], []))
            assert probe.baseline["mapped_files"]["model_bytes"] >= model_blob_size

            ev = evict_mapped_files([snap])
            assert ev["available"] is True
            assert int(ev["regions_evicted"]) >= 1
            assert int(ev["failed_regions"]) == 0
            after = probe_mapped_files([snap])
            assert after["model_bytes"] == 0
            assert after["resident_by_path"].get(resolved_other, 0) >= other_blob_size
        finally:
            mm_m.close()
            mm_o.close()
