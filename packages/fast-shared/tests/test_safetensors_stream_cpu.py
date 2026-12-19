"""Pure-CPU tests for `fast_shared.safetensors_stream` (streaming I/O, DirectHttpShardStreamer, fail-closed resume)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

from fast_shared.safetensors_stream import (
    PACK_MANIFEST_FILENAME,
    PACK_MANIFEST_SCHEMA_VERSION,
    DirectHttpShardStreamer,
    PackManifest,
    PackResumeIntegrityError,
    PackResumeMismatchError,
    PackShardRecord,
    RawTensor,
    StreamingSafetensorsWriter,
    array_to_raw_tensor,
    bf16_u16_to_f32,
    compute_file_sha256,
    f32_to_bf16_u16,
    inspect_safetensors_headers,
    load_and_validate_pack_manifest_for_resume,
    load_safetensors_dir,
    load_safetensors_file,
    np_f32_to_bf16_bytes,
    read_safetensors_header,
    read_tensor_np,
    save_pack_manifest_atomic,
    scan_checkpoint_tensors,
    scan_safetensors_file,
    write_safetensors_dir,
    write_safetensors_raw_atomic,
)


def _make_valid_safetensors_bytes(name: str, arr_f32: np.ndarray) -> bytes:
    """Build valid in-memory safetensors bytes via temporary atomic write."""
    raw = np.ascontiguousarray(arr_f32, dtype=np.dtype("<f4")).tobytes(order="C")
    hdr = {
        "__metadata__": {"format": "test"},
        name: {
            "dtype": "F32",
            "shape": list(arr_f32.shape),
            "data_offsets": [0, len(raw)],
        },
    }
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    import struct

    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + raw


class _LoopbackFileServer:
    """Local HTTP server serving in-memory files while recording request headers."""

    def __init__(self, files: dict[str, bytes], *, truncate_files: set[str] | None = None) -> None:
        self.files = dict(files)
        self.truncate_files = set(truncate_files or ())
        self.requests: list[dict[str, str]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                rel = self.path.lstrip("/")
                parent.requests.append(
                    {
                        "path": rel,
                        "user_agent": str(self.headers.get("User-Agent", "")),
                        "authorization": str(self.headers.get("Authorization", "")),
                    }
                )
                if rel not in parent.files:
                    self.send_response(404)
                    self.end_headers()
                    return
                payload = parent.files[rel]
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if rel in parent.truncate_files:
                    # Intentionally send fewer bytes than declared Content-Length.
                    self.wfile.write(payload[: max(1, len(payload) // 2)])
                    return
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackFileServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def test_bf16_roundtrip_and_raw_tensor_cpu() -> None:
    vals = np.array([0.0, -0.0, 1.0, -3.5, 1.25e-4, 65504.0, np.nan], dtype=np.float32)
    u16 = f32_to_bf16_u16(vals)
    back = bf16_u16_to_f32(u16)
    assert np.isnan(back[-1])
    np.testing.assert_allclose(back[:-1], vals[:-1], rtol=1e-2, atol=1e-6)
    assert np_f32_to_bf16_bytes(vals) == u16.astype(np.dtype("<u2")).tobytes(order="C")

    rt_bf16 = array_to_raw_tensor(vals[:-1], "BF16")
    assert rt_bf16.dtype == "BF16"
    assert rt_bf16.nbytes == 6 * 2
    np.testing.assert_allclose(rt_bf16.to_float32(), back[:-1], atol=0.0, rtol=0.0)

    rt_u32 = array_to_raw_tensor(np.arange(8, dtype=np.uint32).reshape(2, 4), "U32")
    with pytest.raises(TypeError, match="Refusing implicit cast"):
        rt_u32.to_float32()


def test_streaming_safetensors_writer_single_multishard_and_cleanup_cpu(tmp_path: Path) -> None:
    # Single shard
    out_single = tmp_path / "single"
    w1 = StreamingSafetensorsWriter(out_single, max_shard_bytes=1024 * 1024, metadata={"format": "xort"})
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    b = np.arange(8, dtype=np.uint32).reshape(2, 4)
    w1.add_raw_tensor("layer.0.a", array_to_raw_tensor(a, "F32"))
    w1.add_raw_tensor("layer.0.b", array_to_raw_tensor(b, "U32"))
    with pytest.raises(ValueError, match="Duplicate"):
        w1.add_raw_tensor("layer.0.a", array_to_raw_tensor(a, "F32"))
    with pytest.raises(ValueError, match="payload length"):
        w1.add_raw("layer.0.bad", "F32", (4, 4), b"\x00" * 4)

    shards, wmap, total_b = w1.finalize()
    assert shards == ["model.safetensors"]
    assert total_b == a.nbytes + b.nbytes
    assert wmap == {"layer.0.a": "model.safetensors", "layer.0.b": "model.safetensors"}
    locs, meta = scan_checkpoint_tensors(out_single)
    assert meta["format"] == "xort"
    np.testing.assert_array_equal(read_tensor_np(locs["layer.0.a"]).array, a)
    np.testing.assert_array_equal(read_tensor_np(locs["layer.0.b"]).array, b)

    # Multi-shard (max_shard_bytes forces 3 shards)
    out_multi = tmp_path / "multi"
    w2 = StreamingSafetensorsWriter(out_multi, max_shard_bytes=64)
    for i in range(3):
        t = array_to_raw_tensor(np.full((4, 4), float(i), dtype=np.float32), "F32")
        w2.add_raw_tensor(f"k.{i}", t)
    shards2, wmap2, total2 = w2.finalize()
    assert len(shards2) == 3
    assert total2 == 3 * 64
    assert all((out_multi / s).is_file() for s in shards2)
    reloaded, _, idx = load_safetensors_dir(out_multi)
    assert idx is not None and idx["metadata"]["total_size"] == 3 * 64
    for i in range(3):
        np.testing.assert_array_equal(reloaded[f"k.{i}"].array, np.full((4, 4), float(i), dtype=np.float32))

    # Cleanup on abort removes temporary shards
    out_abort = tmp_path / "abort"
    w3 = StreamingSafetensorsWriter(out_abort, max_shard_bytes=32)
    w3.add_raw_tensor("t0", array_to_raw_tensor(np.zeros((8,), dtype=np.float32), "F32"))
    w3.add_raw_tensor("t1", array_to_raw_tensor(np.ones((8,), dtype=np.float32), "F32"))
    assert list(out_abort.glob(".shard-*.tmp.safetensors"))
    w3.cleanup()
    assert list(out_abort.glob(".shard-*.tmp.safetensors")) == []


def test_write_safetensors_raw_atomic_and_inspect_cpu(tmp_path: Path) -> None:
    arr = np.linspace(-2.0, 2.0, 32, dtype=np.float32).reshape(4, 8)
    raw = np_f32_to_bf16_bytes(arr)
    shard_path = tmp_path / "model.safetensors"
    nbytes, sha = write_safetensors_raw_atomic(
        shard_path,
        {"w": ("BF16", (4, 8), raw)},
        metadata={"preset": "uniform-xort"},
    )
    assert shard_path.stat().st_size == nbytes
    assert compute_file_sha256(shard_path) == sha
    hdr, base = read_safetensors_header(shard_path)
    assert base > 8 and hdr["__metadata__"]["preset"] == "uniform-xort"
    inspected = inspect_safetensors_headers(tmp_path)
    assert inspected["w"]["dtype"] == "BF16"
    assert inspected["w"]["shape"] == [4, 8]
    loaded, meta = load_safetensors_file(shard_path)
    assert meta["preset"] == "uniform-xort"
    np.testing.assert_allclose(loaded["w"].to_float32(), arr, rtol=1e-2, atol=1e-2)

    # Also test write_safetensors_dir roundtrip
    out2 = tmp_path / "dir_rt"
    sfiles, tot = write_safetensors_dir(out2, loaded, max_shard_bytes=1024)
    assert sfiles == ["model.safetensors"] and tot == 64


def test_direct_http_shard_streamer_loopback_unlink_statvfs_and_zero_hf_home_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DirectHttpShardStreamer writes regular files, unlinks real bytes, never writes HF_HOME."""
    isolated_hf_home = tmp_path / "isolated_hf_home"
    monkeypatch.setenv("HF_HOME", str(isolated_hf_home))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(isolated_hf_home / "hub"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")

    # 4 MiB real safetensors payloads so filesystem block allocation & unlink are real.
    arr1 = np.arange(1024 * 1024, dtype=np.float32).reshape(1024, 1024)
    arr2 = np.full((1024, 1024), 3.25, dtype=np.float32)
    shard1_bytes = _make_valid_safetensors_bytes("layers.0.weight", arr1)
    shard2_bytes = _make_valid_safetensors_bytes("layers.1.weight", arr2)
    cfg_bytes = json.dumps({"num_hidden_layers": 2, "hidden_size": 1024}).encode("utf-8")

    files = {
        "config.json": cfg_bytes,
        "model-00001-of-00002.safetensors": shard1_bytes,
        "model-00002-of-00002.safetensors": shard2_bytes,
    }
    stream_parent = tmp_path / "ephemeral_parent"

    with _LoopbackFileServer(files) as srv:
        with DirectHttpShardStreamer(
            base_url=srv.base_url,
            token="test-hf-bearer-token",
            user_agent="fast-silicon-unit-test/1.0",
            temp_parent=stream_parent,
            chunk_bytes=256 * 1024,
        ) as streamer:
            cfg = streamer.fetch_json("config.json")
            assert cfg == {"num_hidden_layers": 2, "hidden_size": 1024}

            # Stream shard 1 -> verify regular file, real inode, statvfs, exact tensor read, then unlink!
            with streamer.stream_shard("model-00001-of-00002.safetensors") as p1:
                assert p1.parent == streamer.temp_dir
                assert p1.is_file()
                assert not p1.is_symlink()

                st = os.stat(p1)
                assert st.st_ino > 0
                assert st.st_nlink == 1
                assert st.st_size == len(shard1_bytes)
                assert st.st_blocks > 0

                vfs_during = os.statvfs(p1.parent)
                assert vfs_during.f_frsize > 0 and vfs_during.f_blocks > 0

                locs, _ = scan_safetensors_file(p1)
                got = read_tensor_np(locs["layers.0.weight"]).array
                np.testing.assert_array_equal(got[:4, :4], arr1[:4, :4])

            # After exiting context manager, the real file MUST be unlinked and directory byte usage == 0.
            assert not p1.exists()
            assert not p1.is_symlink()
            assert list(streamer.temp_dir.iterdir()) == []
            assert streamer.files_streamed == 1
            assert streamer.total_bytes_downloaded == len(shard1_bytes)
            assert streamer.total_bytes_unlinked == len(shard1_bytes)
            vfs_after = os.statvfs(streamer.temp_dir)
            assert vfs_after.f_frsize > 0
            # Verify inode is genuinely gone (no lingering hard links in temp_dir or parent).
            remaining_bytes = sum(
                f.stat().st_size for f in stream_parent.rglob("*") if f.is_file()
            )
            assert remaining_bytes == 0

            # Stream shard 2 and raise mid-processing -> finally MUST still unlink real file!
            p2_holder: list[Path] = []
            with pytest.raises(RuntimeError, match="simulated crash"):
                with streamer.stream_shard("model-00002-of-00002.safetensors") as p2:
                    p2_holder.append(p2)
                    assert p2.is_file() and not p2.is_symlink()
                    assert p2.stat().st_size == len(shard2_bytes)
                    raise RuntimeError("simulated crash")

            assert len(p2_holder) == 1
            assert not p2_holder[0].exists()
            assert list(streamer.temp_dir.iterdir()) == []
            assert streamer.total_bytes_downloaded == len(shard1_bytes) + len(shard2_bytes)
            assert streamer.total_bytes_unlinked == len(shard1_bytes) + len(shard2_bytes)

            # Verify HTTP headers carried explicit User-Agent and Bearer token.
            assert len(srv.requests) == 3
            for req in srv.requests:
                assert req["user_agent"] == "fast-silicon-unit-test/1.0"
                assert req["authorization"] == "Bearer test-hf-bearer-token"

        # Exiting streamer context removes temp_dir completely.
        assert not streamer.temp_dir.exists()

    # Zero files / zero bytes ever written to HF_HOME!
    assert not isolated_hf_home.exists()


def test_direct_http_shard_streamer_url_resolution_and_truncation_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")

    # URL resolution with repo_id and traversal rejection
    with DirectHttpShardStreamer(
        repo_id="mlx-community/gpt-oss-120b-mxfp4-bf16",
        revision="main",
        temp_parent=tmp_path / "u",
    ) as st:
        url = st.resolve_url("model-00001-of-00013.safetensors")
        assert "mlx-community/gpt-oss-120b-mxfp4-bf16" in url
        assert url.endswith("model-00001-of-00013.safetensors")
        with pytest.raises(ValueError, match="Unsafe remote filename"):
            st.resolve_url("../secret.bin")

    # Truncated download fails closed and leaves zero leftover files
    payload = b"A" * 65536
    with _LoopbackFileServer({"bad.safetensors": payload}, truncate_files={"bad.safetensors"}) as srv:
        with DirectHttpShardStreamer(base_url=srv.base_url, temp_parent=tmp_path / "t") as st:
            with pytest.raises(IOError, match="Truncated HTTP download"):
                with st.stream_shard("bad.safetensors"):
                    pass
            assert list(st.temp_dir.iterdir()) == []
            with pytest.raises(IOError, match="Truncated HTTP metadata download"):
                st.fetch_bytes("bad.safetensors")


def test_direct_http_shard_streamer_strips_auth_on_cross_host_302_redirect_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cross-host 302 redirect (e.g. HF Hub -> CDN/S3) strips Authorization on target host."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")

    cfg_bytes = json.dumps({"num_hidden_layers": 2}).encode("utf-8")
    arr = np.arange(64, dtype=np.float32).reshape(8, 8)
    shard_bytes = _make_valid_safetensors_bytes("w", arr)

    # Target CDN server (distinct host:port netloc)
    with _LoopbackFileServer({"config.json": cfg_bytes, "model.safetensors": shard_bytes}) as cdn_srv:
        origin_requests: list[dict[str, str]] = []

        class _RedirectHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                rel = self.path.lstrip("/")
                origin_requests.append(
                    {
                        "path": rel,
                        "authorization": str(self.headers.get("Authorization", "")),
                        "user_agent": str(self.headers.get("User-Agent", "")),
                    }
                )
                self.send_response(302)
                self.send_header("Location", f"{cdn_srv.base_url}/{rel}")
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        origin_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        origin_url = f"http://127.0.0.1:{origin_srv.server_address[1]}"
        t = threading.Thread(target=origin_srv.serve_forever, daemon=True)
        t.start()
        try:
            with DirectHttpShardStreamer(
                base_url=origin_url,
                token="hf-origin-secret-token",
                user_agent="fast-silicon-redirect-test/1.0",
                temp_parent=tmp_path / "redir_tmp",
            ) as st:
                assert st.fetch_json("config.json") == {"num_hidden_layers": 2}
                with st.stream_shard("model.safetensors") as sp:
                    locs, _ = scan_safetensors_file(sp)
                    np.testing.assert_array_equal(read_tensor_np(locs["w"]).array, arr)
        finally:
            origin_srv.shutdown()
            origin_srv.server_close()
            t.join(timeout=5.0)

        assert len(origin_requests) == 2
        assert len(cdn_srv.requests) == 2
        for o_req in origin_requests:
            assert o_req["authorization"] == "Bearer hf-origin-secret-token"
        for c_req in cdn_srv.requests:
            assert c_req["authorization"] == "", f"Authorization leaked across 302 redirect: {c_req!r}"


def test_pack_manifest_atomic_save_and_fail_closed_resume_cpu(tmp_path: Path) -> None:
    out_dir = tmp_path / "packed"
    out_dir.mkdir(parents=True)

    # Write layer 0 shard + aux shard atomically
    l0_raw = np.arange(16, dtype=np.float32).tobytes()
    l0_name = "layer-00000.safetensors"
    l0_size, l0_sha = write_safetensors_raw_atomic(
        out_dir / l0_name,
        {"model.layers.0.w": ("F32", (4, 4), l0_raw)},
    )
    aux_raw = np.ones(8, dtype=np.float32).tobytes()
    aux_name = "aux-nonlayer.safetensors"
    aux_size, aux_sha = write_safetensors_raw_atomic(
        out_dir / aux_name,
        {"model.norm.weight": ("F32", (8,), aux_raw)},
    )

    expected_opts = {"xort_L": 12, "n_hot": 0, "hot_format": "none", "embed_quant": "bf16"}
    manifest = PackManifest(
        schema_version=PACK_MANIFEST_SCHEMA_VERSION,
        preset="uniform-xort",
        source_repo="mlx-community/gpt-oss-120b-mxfp4-bf16",
        source_revision="main",
        config_sha256="a" * 64,
        num_layers=2,
        pack_options=expected_opts,
        completed_layers={
            0: PackShardRecord(
                shard_file=l0_name,
                byte_size=l0_size,
                sha256=l0_sha,
                tensor_keys=["model.layers.0.w"],
                tensor_payload_bytes=len(l0_raw),
            )
        },
        completed_aux={
            "non_layer": PackShardRecord(
                shard_file=aux_name,
                byte_size=aux_size,
                sha256=aux_sha,
                tensor_keys=["model.norm.weight"],
                tensor_payload_bytes=len(aux_raw),
            )
        },
    )

    # Missing manifest -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Cannot --resume"):
        load_and_validate_pack_manifest_for_resume(
            out_dir,
            expected_preset="uniform-xort",
            expected_source_repo="mlx-community/gpt-oss-120b-mxfp4-bf16",
            expected_source_revision="main",
            expected_config_sha256="a" * 64,
            expected_num_layers=2,
            expected_pack_options=expected_opts,
        )

    save_pack_manifest_atomic(out_dir, manifest)

    # Happy path resume
    loaded = load_and_validate_pack_manifest_for_resume(
        out_dir,
        expected_preset="uniform-xort",
        expected_source_repo="mlx-community/gpt-oss-120b-mxfp4-bf16",
        expected_source_revision="main",
        expected_config_sha256="a" * 64,
        expected_num_layers=2,
        expected_pack_options=expected_opts,
    )
    assert 0 in loaded.completed_layers
    assert loaded.completed_layers[0].sha256 == l0_sha
    assert "non_layer" in loaded.completed_aux

    # Mismatch checks: preset, source_repo, revision, config_sha256, num_layers, pack_options
    mismatch_kwargs = [
        {"expected_preset": "omx-xort"},
        {"expected_source_repo": "other/repo"},
        {"expected_source_revision": "rev-2"},
        {"expected_config_sha256": "b" * 64},
        {"expected_num_layers": 36},
        {"expected_pack_options": {**expected_opts, "xort_L": 14}},
    ]
    for override in mismatch_kwargs:
        kw = {
            "expected_preset": "uniform-xort",
            "expected_source_repo": "mlx-community/gpt-oss-120b-mxfp4-bf16",
            "expected_source_revision": "main",
            "expected_config_sha256": "a" * 64,
            "expected_num_layers": 2,
            "expected_pack_options": expected_opts,
            **override,
        }
        with pytest.raises(PackResumeMismatchError):
            load_and_validate_pack_manifest_for_resume(out_dir, **kw)

    # Schema version mismatch
    mp = out_dir / PACK_MANIFEST_FILENAME
    orig_manifest_text = mp.read_text(encoding="utf-8")
    bad_schema = json.loads(orig_manifest_text)
    bad_schema["schema_version"] = 999
    mp.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(PackResumeMismatchError, match="schema_version"):
        load_and_validate_pack_manifest_for_resume(
            out_dir,
            expected_preset="uniform-xort",
            expected_source_repo="mlx-community/gpt-oss-120b-mxfp4-bf16",
            expected_source_revision="main",
            expected_config_sha256="a" * 64,
            expected_num_layers=2,
            expected_pack_options=expected_opts,
        )
    mp.write_text(orig_manifest_text, encoding="utf-8")

    # Integrity failure 1: same-size 1-byte bit flip (catches SHA-256 mismatch!)
    orig_l0_bytes = (out_dir / l0_name).read_bytes()
    corrupted = bytearray(orig_l0_bytes)
    corrupted[-1] ^= 0x01
    (out_dir / l0_name).write_bytes(bytes(corrupted))
    with pytest.raises(PackResumeIntegrityError, match="SHA-256 mismatch"):
        load_and_validate_pack_manifest_for_resume(
            out_dir,
            expected_preset="uniform-xort",
            expected_source_repo="mlx-community/gpt-oss-120b-mxfp4-bf16",
            expected_source_revision="main",
            expected_config_sha256="a" * 64,
            expected_num_layers=2,
            expected_pack_options=expected_opts,
        )

    # Integrity failure 2: truncated shard (catches byte-size mismatch!)
    (out_dir / l0_name).write_bytes(orig_l0_bytes[:-4])
    with pytest.raises(PackResumeIntegrityError, match="Byte-size mismatch"):
        load_and_validate_pack_manifest_for_resume(
            out_dir,
            expected_preset="uniform-xort",
            expected_source_repo="mlx-community/gpt-oss-120b-mxfp4-bf16",
            expected_source_revision="main",
            expected_config_sha256="a" * 64,
            expected_num_layers=2,
            expected_pack_options=expected_opts,
        )

    # Integrity failure 3: deleted shard file
    (out_dir / l0_name).unlink()
    with pytest.raises(PackResumeIntegrityError, match="Missing resumed shard"):
        load_and_validate_pack_manifest_for_resume(
            out_dir,
            expected_preset="uniform-xort",
            expected_source_repo="mlx-community/gpt-oss-120b-mxfp4-bf16",
            expected_source_revision="main",
            expected_config_sha256="a" * 64,
            expected_num_layers=2,
            expected_pack_options=expected_opts,
        )


def test_safetensors_stream_import_is_mlx_free_cpu() -> None:
    """Verify bare import of `fast_shared.safetensors_stream` does not pull in `mlx`."""
    code = (
        "import sys; "
        "import fast_shared.safetensors_stream; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_fs_w336_part_b_ndarray_wire_dtype_guard_big_endian_and_dash_s_cpu(
    tmp_path: Path,
) -> None:
    """`fs-w336` Part B: `_ndarray_wire_array` fails closed on mismatched dtypes while keeping raw uint8, big-endian, & MLX-free `-S`."""
    import site
    from fast_shared.safetensors_stream import _ndarray_wire_array

    f32 = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
    i32 = np.array([1, -2, 3, -4], dtype=np.int32)
    u16 = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype=np.uint16)
    f16 = np.array([1.5, -2.5, 0.25, 4.0], dtype=np.float16)
    i8 = np.array([0, 1, 1, 0], dtype=np.int8)
    structured = np.array([(1.0,), (2.0,)], dtype=np.dtype([("x", "<f4")]))

    # 1) Incompatible NumPy dtype kind/itemsize rejected with ValueError across BOTH writers!
    bad_cases: list[tuple[str, tuple[int, ...], np.ndarray]] = [
        ("F16", (4,), f32),
        ("I32", (4,), f32),
        ("U32", (4,), f32),
        ("F8_E4M3", (4,), f32),
        ("F8_E5M2", (4,), f32),
        ("BF16", (4,), f32),
        ("BOOL", (4,), f32),
        ("U32", (4,), i32),
        ("F32", (4,), i32),
        ("I16", (4,), i32),
        ("F16", (4,), u16),
        ("I16", (4,), u16),
        ("BF16", (4,), f16),
        ("F32", (4,), f16),
        ("BOOL", (4,), i8),
        ("U8", (4,), i8),
        ("F8_E4M3", (4,), i8),
        ("F32", (2,), structured),
    ]
    for idx, (wire_dt, shape, bad_arr) in enumerate(bad_cases):
        with pytest.raises(ValueError):
            _ndarray_wire_array(bad_arr, wire_dt)
        with pytest.raises(ValueError):
            write_safetensors_raw_atomic(
                tmp_path / f"bad_atomic_{idx}.safetensors",
                {"w": (wire_dt, shape, bad_arr)},
            )
        w = StreamingSafetensorsWriter(tmp_path / f"bad_stream_{idx}")
        with pytest.raises(ValueError):
            w.add_raw("w", wire_dt, shape, bad_arr)

    # 2) Valid big-endian same-kind normalization (>f2 -> <f2, >u2 -> BF16/U16, >f4 -> <f4, >i4 -> <i4, >f8 -> <f8),
    #    including non-contiguous slices, round-trips byte-exact in BOTH writers!
    be_f16 = np.array([1.5, -2.5, 0.25, 4.0], dtype=np.dtype(">f2"))[::-1]
    be_bf16 = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype=np.dtype(">u2"))[::-1]
    be_i32 = np.array([-7, 42, 0, 123456], dtype=np.dtype(">i4"))
    be_f64 = np.array([1.25, -3.5], dtype=np.dtype(">f8"))
    f8_u8 = np.array([0x38, 0x40, 0x48, 0x50], dtype=np.uint8)
    raw_u8_f16 = np.ascontiguousarray(f16, dtype=np.dtype("<f2")).view(np.uint8)
    raw_u8_strided = np.arange(16, dtype=np.uint8)[::2]  # 8 B -> 2x F32
    bool_arr = np.array([True, False, True, False], dtype=np.bool_)

    # Native little-endian C-contiguous array stays zero-copy (exact same object).
    le_f16 = np.ascontiguousarray(f16, dtype=np.dtype("<f2"))
    assert _ndarray_wire_array(le_f16, "F16") is le_f16

    valid_entries = {
        "be_f16": ("F16", (4,), be_f16),
        "be_bf16": ("BF16", (4,), be_bf16),
        "be_i32": ("I32", (4,), be_i32),
        "be_f64": ("F64", (2,), be_f64),
        "f8_e4m3": ("F8_E4M3", (4,), f8_u8),
        "f8_e5m2": ("F8_E5M2", (4,), f8_u8),
        "raw_u8_f16": ("F16", (4,), raw_u8_f16),
        "raw_u8_strided_f32": ("F32", (2,), raw_u8_strided),
        "flag_bool": ("BOOL", (4,), bool_arr),
    }

    p_atomic = tmp_path / "valid_atomic.safetensors"
    write_safetensors_raw_atomic(p_atomic, valid_entries)
    w_valid = StreamingSafetensorsWriter(tmp_path / "valid_stream")
    for k, (dt, sh, arr) in valid_entries.items():
        w_valid.add_raw(k, dt, sh, arr)
    shards, _, _ = w_valid.finalize()
    assert shards == ["model.safetensors"]
    assert (tmp_path / "valid_stream" / "model.safetensors").read_bytes() == p_atomic.read_bytes()

    locs, _ = scan_safetensors_file(p_atomic)
    np.testing.assert_array_equal(read_tensor_np(locs["be_f16"]).array, be_f16.astype("<f2"))
    np.testing.assert_array_equal(read_tensor_np(locs["be_bf16"]).array, be_bf16.astype("<u2"))
    np.testing.assert_array_equal(read_tensor_np(locs["be_i32"]).array, be_i32.astype("<i4"))
    np.testing.assert_array_equal(read_tensor_np(locs["be_f64"]).array, be_f64.astype("<f8"))
    np.testing.assert_array_equal(read_tensor_np(locs["f8_e4m3"]).array, f8_u8)
    np.testing.assert_array_equal(read_tensor_np(locs["f8_e5m2"]).array, f8_u8)
    np.testing.assert_array_equal(read_tensor_np(locs["raw_u8_f16"]).array, le_f16)
    assert read_tensor_np(locs["raw_u8_strided_f32"]).array.tobytes() == np.ascontiguousarray(raw_u8_strided).tobytes()
    np.testing.assert_array_equal(read_tensor_np(locs["flag_bool"]).array, bool_arr)

    # Wrong-length raw uint8 view still rejected on payload length!
    with pytest.raises(ValueError, match="payload length"):
        write_safetensors_raw_atomic(
            tmp_path / "bad_u8_len.safetensors",
            {"w": ("F32", (4,), np.zeros((4,), dtype=np.uint8))},
        )

    # 3) Bare `python -S` import & ndarray wire guard stay 100% MLX-free!
    src_dir = Path(__file__).resolve().parents[1] / "src"
    path_entries = [str(src_dir), *site.getsitepackages()]
    code_dash_s = (
        "import sys, pathlib\n"
        f"sys.path[:0] = {path_entries!r}\n"
        "import numpy as np\n"
        "import fast_shared.safetensors_stream as ss\n"
        "assert not any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules)\n"
        "try:\n"
        "    ss._ndarray_wire_array(np.array([1.5, 2.5], dtype=np.float32), 'F16')\n"
        "    raise SystemExit('expected ValueError')\n"
        "except ValueError:\n"
        "    pass\n"
        "be = np.array([1.5, -2.5], dtype='>f2')\n"
        "out = ss._ndarray_wire_array(be, 'F16')\n"
        "assert out.dtype == np.dtype('<f2') and np.array_equal(out, be.astype('<f2'))\n"
        "assert not any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code_dash_s],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
