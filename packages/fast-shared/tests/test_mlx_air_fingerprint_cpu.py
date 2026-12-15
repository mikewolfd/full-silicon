"""Pure-CPU tests for zero-MLX MLX/Metal binary & AIR fingerprinting (`fs-hciq`)."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import os
import platform
import struct
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from fast_shared.hw_check import (
    _EMPTY_SHA256,
    _decode_record_sha256,
    fingerprint_mlx_from_records,
    fingerprint_mlx_runtime_no_mlx,
)


def _make_thin_macho64(uid: uuid.UUID, *, total_size: int = 128) -> bytes:
    """Build a minimal valid 64-bit little-endian Mach-O header with a single LC_UUID command."""
    # mach_header_64 (32 B): magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, 1, 24, 0, 0)
    # uuid_command (24 B): cmd=LC_UUID (0x1B), cmdsize=24, uuid[16]
    lc = struct.pack("<II", 0x1B, 24) + uid.bytes
    body = hdr + lc
    return body + b"\x00" * max(0, total_size - len(body))


def _make_fat_macho(slices: list[tuple[int, bytes]]) -> bytes:
    """Build a minimal big-endian FAT Mach-O embedding `(offset, payload)` slices."""
    n = len(slices)
    end = max(off + len(data) for off, data in slices)
    buf = bytearray(end)
    struct.pack_into(">II", buf, 0, 0xCAFEBABE, n)
    for idx, (off, data) in enumerate(slices):
        struct.pack_into(">IIIII", buf, 8 + idx * 20, 0x0100000C + idx, 0, off, len(data), 14)
        buf[off : off + len(data)] = data
    return bytes(buf)


def _make_mtlb(func_list: bytes, public_meta: bytes, private_meta: bytes, bitcode: bytes) -> bytes:
    """Build a minimal MTLB binary matching Apple's 88-byte header offset/size table."""
    hdr = bytearray(88)
    hdr[0:4] = b"MTLB"
    struct.pack_into("<HHI", hdr, 4, 2, 0, 1)
    fl_off = 88
    pub_off = fl_off + len(func_list)
    priv_off = pub_off + len(public_meta)
    bc_off = priv_off + len(private_meta)
    total = bc_off + len(bitcode)
    struct.pack_into("<Q", hdr, 0x10, total)
    struct.pack_into("<QQ", hdr, 0x18, fl_off, len(func_list))
    struct.pack_into("<QQ", hdr, 0x28, pub_off, len(public_meta))
    struct.pack_into("<QQ", hdr, 0x38, priv_off, len(private_meta))
    struct.pack_into("<QQ", hdr, 0x48, bc_off, len(bitcode))
    return bytes(hdr) + func_list + public_meta + private_meta + bitcode


def _b64_record_hash(data: bytes) -> SimpleNamespace:
    digest = hashlib.sha256(data).digest()
    val = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return SimpleNamespace(mode="sha256", value=val)


def _write_preserve_mtime(path: Path, data: bytes) -> None:
    st = os.stat(path)
    path.write_bytes(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def test_decode_record_sha256_formats() -> None:
    raw = b"fast-silicon-record-hash"
    hex_digest = hashlib.sha256(raw).hexdigest()
    fh = _b64_record_hash(raw)
    assert _decode_record_sha256(fh) == hex_digest
    assert _decode_record_sha256(f"sha256={fh.value}") == hex_digest
    assert _decode_record_sha256(hex_digest.upper()) == hex_digest
    assert _decode_record_sha256(None) is None
    assert _decode_record_sha256(SimpleNamespace(mode="md5", value="abc")) is None


def test_unavailable_on_non_darwin_and_missing_distributions(monkeypatch: pytest.MonkeyPatch) -> None:
    linux_fp = fingerprint_mlx_from_records({}, system="Linux")
    assert linux_fp["status"] == "unavailable"
    assert linux_fp["digest_sha256"] is None
    assert linux_fp["macos_build"] is None
    assert linux_fp["packages"] == {}
    assert linux_fp["binaries"] == {}
    assert linux_fp["headers_digest_sha256"] is None
    assert "elapsed_ms" not in linux_fp

    empty_darwin = fingerprint_mlx_from_records({}, system="Darwin", macos_version="26.6", macos_build="25G5057c")
    assert empty_darwin["status"] == "unavailable"
    assert empty_darwin["digest_sha256"] is None
    assert empty_darwin["macos_build"] is None

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    via_runtime = fingerprint_mlx_runtime_no_mlx(include_timing=True)
    assert via_runtime["status"] == "unavailable"
    assert isinstance(via_runtime["elapsed_ms"], float)

    with pytest.raises(ValueError, match="Unsupported fingerprint mode"):
        fingerprint_mlx_runtime_no_mlx(mode="invalid")


def test_distinguishes_mlx_versions_and_macos_builds(tmp_path: Path) -> None:
    uid = uuid.UUID("11111111-2222-3333-4444-555555555555")
    so_path = tmp_path / "mlx" / "core.cpython-313-darwin.so"
    lib_path = tmp_path / "mlx" / "lib" / "libmlx.dylib"
    hdr_path = tmp_path / "mlx" / "include" / "mlx.h"
    so_path.parent.mkdir(parents=True)
    lib_path.parent.mkdir(parents=True)
    hdr_path.parent.mkdir(parents=True)
    so_bytes = _make_thin_macho64(uid)
    lib_bytes = _make_thin_macho64(uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"))
    hdr_bytes = b"#pragma once\nint mlx_ok(void);\n"
    so_path.write_bytes(so_bytes)
    lib_path.write_bytes(lib_bytes)
    hdr_path.write_bytes(hdr_bytes)

    def make_map(ver: str) -> dict[str, object]:
        return {
            "mlx": {
                "version": ver,
                "root": tmp_path,
                "files": [{"path": "mlx/core.cpython-313-darwin.so", "hash": _b64_record_hash(so_bytes)}],
            },
            "mlx-metal": {
                "version": ver,
                "root": tmp_path,
                "files": [
                    {"path": "mlx/lib/libmlx.dylib", "hash": _b64_record_hash(lib_bytes)},
                    {"path": "mlx/include/mlx.h", "hash": _b64_record_hash(hdr_bytes)},
                ],
            },
        }

    fp_a = fingerprint_mlx_from_records(make_map("0.32.4"), macos_version="26.5", macos_build="25F100")
    fp_b = fingerprint_mlx_from_records(make_map("0.32.5"), macos_version="26.5", macos_build="25F100")
    fp_c = fingerprint_mlx_from_records(make_map("0.32.4"), macos_version="26.5", macos_build="25F101")
    fp_a2 = fingerprint_mlx_from_records(make_map("0.32.4"), macos_version="26.5", macos_build="25F100")

    assert fp_a["status"] == "ok"
    assert fp_a == fp_a2
    assert "elapsed_ms" not in fp_a
    assert fp_a["digest_sha256"] != fp_b["digest_sha256"]
    assert fp_a["digest_sha256"] != fp_c["digest_sha256"]
    assert fp_b["digest_sha256"] != fp_c["digest_sha256"]
    assert str(tmp_path) not in json.dumps(fp_a)


def test_macho_thin_and_fat_lc_uuid_and_slice_mutations(tmp_path: Path) -> None:
    u1 = uuid.UUID("01020304-0506-0708-090a-0b0c0d0e0f10")
    u2 = uuid.UUID("f1f2f3f4-f5f6-f7f8-f9fa-fbfcfdfeff00")
    u2_mut = uuid.UUID("f1f2f3f4-f5f6-f7f8-f9fa-fbfcfdfeff01")

    thin = tmp_path / "mlx" / "lib" / "libthin.dylib"
    fat = tmp_path / "mlx" / "lib" / "libfat.dylib"
    thin.parent.mkdir(parents=True)
    thin.write_bytes(_make_thin_macho64(u1))
    # Place slice 2 beyond 64 KiB (0x18000) to verify fat-slice reading beyond head.
    fat.write_bytes(_make_fat_macho([(0x4000, _make_thin_macho64(u1)), (0x18000, _make_thin_macho64(u2))]))

    dmap = {
        "mlx-metal": {
            "version": "0.32.4",
            "root": tmp_path,
            "files": [
                {"path": "mlx/lib/libthin.dylib"},
                {"path": "mlx/lib/libfat.dylib"},
            ],
        }
    }
    fp1 = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G5057c")
    assert fp1["binaries"]["mlx/lib/libthin.dylib"]["lc_uuid"] == str(u1)
    assert fp1["binaries"]["mlx/lib/libfat.dylib"]["lc_uuids"] == sorted([str(u1), str(u2)])

    # Mutate slice 2 LC_UUID while preserving exact size and mtime_ns.
    _write_preserve_mtime(fat, _make_fat_macho([(0x4000, _make_thin_macho64(u1)), (0x18000, _make_thin_macho64(u2_mut))]))
    fp2 = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G5057c")
    assert fp2["binaries"]["mlx/lib/libfat.dylib"]["lc_uuids"] == sorted([str(u1), str(u2_mut)])
    assert fp2["digest_sha256"] != fp1["digest_sha256"]


def test_mtlb_fast_catches_metadata_and_full_catches_bitcode(tmp_path: Path) -> None:
    mlib = tmp_path / "mlx" / "lib" / "mlx.metallib"
    mlib.parent.mkdir(parents=True)
    fl = bytearray(b"NAME_kernel_a\x00MDSZ\x00\x00\x00\x10" * 16)
    pub = bytearray(b"PUBMETA_v1" * 8)
    priv = bytearray(b"PRIVMETA_v1" * 8)
    bc = bytearray(b"AIR_BITCODE_PAYLOAD" * 64)
    raw0 = _make_mtlb(bytes(fl), bytes(pub), bytes(priv), bytes(bc))
    mlib.write_bytes(raw0)

    dmap = {
        "mlx-metal": {
            "version": "0.32.4",
            "root": tmp_path,
            "files": [{"path": "mlx/lib/mlx.metallib", "hash": _b64_record_hash(raw0)}],
        }
    }
    fast0 = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G")
    full0 = fingerprint_mlx_from_records(dmap, mode="full", macos_version="26.6", macos_build="25G")
    assert fast0["binaries"]["mlx/lib/mlx.metallib"]["mtlb_magic"] is True
    assert fast0["binaries"]["mlx/lib/mlx.metallib"]["mtlb_file_size"] == len(raw0)
    assert full0["binaries"]["mlx/lib/mlx.metallib"]["full_sha256"] == hashlib.sha256(raw0).hexdigest()

    # Flip 1 byte inside MTLB function-list table while preserving mtime_ns and stale RECORD.
    fl_mut = bytearray(fl)
    fl_mut[5] ^= 0x01
    raw_fl = _make_mtlb(bytes(fl_mut), bytes(pub), bytes(priv), bytes(bc))
    _write_preserve_mtime(mlib, raw_fl)
    fast_fl = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G")
    assert fast_fl["digest_sha256"] != fast0["digest_sha256"]

    # Restore func_list and flip 1 byte in trailing bitcode while preserving mtime_ns and stale RECORD.
    bc_mut = bytearray(bc)
    bc_mut[-3] ^= 0x80
    raw_bc = _make_mtlb(bytes(fl), bytes(pub), bytes(priv), bytes(bc_mut))
    _write_preserve_mtime(mlib, raw_bc)
    fast_bc = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G")
    full_bc = fingerprint_mlx_from_records(dmap, mode="full", macos_version="26.6", macos_build="25G")
    assert fast_bc["binaries"]["mlx/lib/mlx.metallib"]["mtlb_metadata_sha256"] == fast0["binaries"]["mlx/lib/mlx.metallib"]["mtlb_metadata_sha256"]
    assert full_bc["digest_sha256"] != full0["digest_sha256"]


def test_editable_header_hashing_empty_missing_and_path_sanitization(tmp_path: Path) -> None:
    hdr = tmp_path / "mlx" / "include" / "ops.hpp"
    empty_bin = tmp_path / "mlx" / "lib" / "empty.so"
    hdr.parent.mkdir(parents=True)
    empty_bin.parent.mkdir(parents=True)
    hdr.write_bytes(b"// v1\n")
    empty_bin.write_bytes(b"")

    abs_fake = str(tmp_path / "secret_dir" / "ext.h")
    Path(abs_fake).parent.mkdir(parents=True)
    Path(abs_fake).write_bytes(b"// ext\n")

    dmap = {
        "mlx-metal": {
            "version": "0.32.4",
            "root": tmp_path,
            "files": [
                {"path": "mlx/include/ops.hpp"},  # no RECORD hash (editable install)
                {"path": "mlx/lib/empty.so"},
                {"path": "mlx/lib/missing.dylib"},
                {"path": abs_fake, "abs_path": abs_fake},
                {"path": "../escape.hpp", "abs_path": abs_fake},
            ],
        }
    }
    fp1 = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G")
    assert fp1["binaries"]["mlx/lib/empty.so"]["sha256"] == _EMPTY_SHA256
    assert fp1["binaries"]["mlx/lib/missing.dylib"]["missing"] is True
    assert fp1["header_count"] == 3
    serialized = json.dumps(fp1)
    assert "secret_dir" not in serialized
    assert str(tmp_path) not in serialized

    # Mutating editable header (no RECORD hash) with preserved mtime_ns still changes digest.
    _write_preserve_mtime(hdr, b"// v2\n")
    fp2 = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G")
    assert fp2["headers_digest_sha256"] != fp1["headers_digest_sha256"]
    assert fp2["digest_sha256"] != fp1["digest_sha256"]


def test_live_runtime_zero_mlx_fresh_subprocess_and_strict_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    if platform.system() != "Darwin":
        pytest.skip("live MLX/Metal distribution test requires Darwin")
    try:
        importlib.metadata.distribution("mlx")
        importlib.metadata.distribution("mlx-metal")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("mlx / mlx-metal not installed in test environment")

    # 1. Fresh subprocess confirms zero mlx import AND fast execution.
    code = (
        "import json, sys; "
        "from fast_shared.hw_check import fingerprint_mlx_runtime_no_mlx; "
        "fp1 = fingerprint_mlx_runtime_no_mlx(mode='fast', include_timing=True); "
        "fp2 = fingerprint_mlx_runtime_no_mlx(mode='fast', include_timing=True); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert fp1['digest_sha256'] == fp2['digest_sha256']; "
        "print(json.dumps({'e1': fp1['elapsed_ms'], 'e2': fp2['elapsed_ms'], 'pkgs': fp1['packages'], "
        "'bins': sorted(fp1['binaries'].keys()), 'hdrs': fp1['header_count'], "
        "'mtlb': fp1['binaries']['mlx/lib/mlx.metallib']['mtlb_magic'], "
        "'uuid': fp1['binaries']['mlx/lib/libmlx.dylib']['lc_uuid']}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert set(info["pkgs"].keys()) == {"mlx", "mlx-metal"}
    assert "mlx/lib/mlx.metallib" in info["bins"]
    assert "mlx/lib/libmlx.dylib" in info["bins"]
    assert "mlx/lib/libjaccl.dylib" in info["bins"]
    assert any(b.startswith("mlx/core") and b.endswith(".so") for b in info["bins"])
    assert info["hdrs"] > 0
    assert info["mtlb"] is True
    assert info["uuid"] is not None
    # Warm call must stay comfortably under the 50 ms fs-hciq KILL gate.
    assert min(info["e1"], info["e2"]) < 50.0, f"fingerprint exceeded 50 ms budget: {info}"

    # 2. Works with sys.modules['mlx'] = None and sys.modules['mlx.core'] = None.
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    fp_det_1 = fingerprint_mlx_runtime_no_mlx(mode="fast", include_timing=False)
    fp_det_2 = fingerprint_mlx_runtime_no_mlx(mode="fast", include_timing=False)
    assert fp_det_1 == fp_det_2
    assert "elapsed_ms" not in fp_det_1
    assert str(Path.home()) not in json.dumps(fp_det_1)

    # 3. strict.host_metadata() embeds deterministic, PII-free mlx_runtime_fingerprint.
    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        monkeypatch.syspath_prepend(scripts_dir)
    from bench_lib import strict

    h1 = strict.host_metadata()
    h2 = strict.host_metadata()
    assert h1 == h2
    assert "mlx_runtime_fingerprint" in h1
    assert "elapsed_ms" not in h1["mlx_runtime_fingerprint"]
    assert h1["mlx_runtime_fingerprint"] == fp_det_1
    assert str(Path.home()) not in json.dumps(h1["mlx_runtime_fingerprint"])


def test_decode_record_sha256_strict_and_md5_rejected() -> None:
    assert _decode_record_sha256("md5=d41d8cd98f00b204e9800998ecf8427e") is None
    assert _decode_record_sha256("sha512=" + "a" * 86) is None
    assert _decode_record_sha256("sha256=") is None
    assert _decode_record_sha256("not_a_valid_digest") is None
    assert _decode_record_sha256("sha256=short") is None
    assert _decode_record_sha256("sha256=" + "A" * 42 + "==") is None
    assert _decode_record_sha256("sha256=" + "!" * 43) is None
    # Valid 43-char urlsafe base64 (with and without single '=' padding) still decodes.
    raw = b"strict-b64-check"
    b64 = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode("ascii")
    assert _decode_record_sha256(b64) == hashlib.sha256(raw).hexdigest()
    assert _decode_record_sha256(b64.rstrip("=")) == hashlib.sha256(raw).hexdigest()
    assert _decode_record_sha256(f"sha256={b64}") == hashlib.sha256(raw).hexdigest()


def test_md5_record_hash_does_not_disable_editable_header_hashing(tmp_path: Path) -> None:
    hdr = tmp_path / "mlx" / "include" / "a.h"
    hdr.parent.mkdir(parents=True)
    hdr.write_bytes(b"// v1\n")
    dmap = {
        "mlx-metal": {
            "version": "0.32.4",
            "root": tmp_path,
            "files": [{"path": "mlx/include/a.h", "hash": "md5=d41d8cd98f00b204e9800998ecf8427e"}],
        }
    }
    fp1 = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G")
    _write_preserve_mtime(hdr, b"// v2\n")
    fp2 = fingerprint_mlx_from_records(dmap, mode="fast", macos_version="26.6", macos_build="25G")
    assert fp1["headers_digest_sha256"] != fp2["headers_digest_sha256"]


def test_sanitize_relpath_tilde_drive_scheme_dot_and_normalized_glob(tmp_path: Path) -> None:
    from fast_shared.hw_check import _sanitize_record_relpath

    for raw in ("~", "~/secret/a.h", "C:\\secret\\b.h", "file:///etc/c.h", "foo/..", "..", ".", "///", "a/b/../.."):
        out = _sanitize_record_relpath(raw)
        assert out.startswith("external/"), f"{raw!r} -> {out!r}"
        assert "secret" not in out and "etc" not in out
    assert _sanitize_record_relpath("foo/..").endswith("/entry")
    assert _sanitize_record_relpath("///").endswith("/entry")
    assert _sanitize_record_relpath(".").endswith("/entry")

    # header_globs matches against normalized relpath (leading './' stripped).
    hdr = tmp_path / "mlx" / "include" / "norm.hpp"
    hdr.parent.mkdir(parents=True)
    hdr.write_bytes(b"#pragma once\n")
    dmap = {
        "mlx-metal": {
            "version": "0.32.4",
            "root": tmp_path,
            "files": [{"path": "./mlx/include/norm.hpp"}],
        }
    }
    fp = fingerprint_mlx_from_records(dmap, header_globs=("mlx/include/*.hpp",), macos_version="26.6", macos_build="25G")
    assert fp["header_count"] == 1


def test_unhandled_io_corrupt_record_nul_dir_chmod_mmap_shrink_and_plist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_shared.hw_check as hc

    # 1. Invalid UTF-8 RECORD file & corrupt METADATA via real PathDistribution-like object.
    dist_bad_utf8 = tmp_path / "mlx_bad-0.1.dist-info"
    dist_bad_utf8.mkdir()
    (dist_bad_utf8 / "METADATA").write_bytes(b"\xff\xfeName: bad\n")
    (dist_bad_utf8 / "RECORD").write_bytes(b"mlx/lib/\xff\xfe.dylib,sha256=abc,1\n")
    pd_bad = importlib.metadata.PathDistribution(dist_bad_utf8)
    fp_utf8 = fingerprint_mlx_from_records({"mlx-bad": pd_bad}, macos_version="26.6", macos_build="25G")
    assert fp_utf8["status"] == "ok"
    assert fp_utf8["binaries"] == {}

    # 2. RECORD with NUL byte path, CRLF comma-less line, and valid file.
    dist_nul = tmp_path / "mlx_nul-0.2.dist-info"
    dist_nul.mkdir()
    (dist_nul / "METADATA").write_text("Name: mlx-nul\nVersion: 0.2.0\n", encoding="utf-8")
    good_hdr = tmp_path / "mlx" / "good.h"
    good_hdr.parent.mkdir(parents=True, exist_ok=True)
    good_hdr.write_bytes(b"// ok\n")
    (dist_nul / "RECORD").write_bytes(
        b"mlx/bad\x00.dylib,sha256=aaa,10\r\n"
        b"mlx/good.h\r\n"
        b"\"mlx/quoted,bad\x00.h\",,1\r\n"
    )
    pd_nul = importlib.metadata.PathDistribution(dist_nul)
    fp_nul = fingerprint_mlx_from_records({"mlx-nul": pd_nul}, macos_version="26.6", macos_build="25G")
    assert fp_nul["header_count"] == 1
    assert fp_nul["binaries"] == {}

    # 3. Directory named .dylib, 0000-mode .metallib, and directory named .h.
    dir_dylib = tmp_path / "mlx" / "lib" / "dir.dylib"
    dir_dylib.mkdir(parents=True, exist_ok=True)
    dir_hdr = tmp_path / "mlx" / "include" / "dir.h"
    dir_hdr.mkdir(parents=True, exist_ok=True)
    locked_mlib = tmp_path / "mlx" / "lib" / "locked.metallib"
    locked_mlib.write_bytes(b"MTLB" + b"\x00" * 100)
    os.chmod(locked_mlib, 0o000)
    try:
        dmap_fs = {
            "mlx-metal": {
                "version": "0.32.4",
                "root": tmp_path,
                "files": [
                    {"path": "mlx/lib/dir.dylib"},
                    {"path": "mlx/lib/locked.metallib"},
                    {"path": "mlx/include/dir.h"},
                    {"path": "mlx/lib/nul\x00.so"},
                ],
            }
        }
        fp_fs = fingerprint_mlx_from_records(dmap_fs, mode="fast", macos_version="26.6", macos_build="25G")
        assert fp_fs["binaries"]["mlx/lib/dir.dylib"]["unreadable"] is True
        if os.geteuid() != 0:
            assert fp_fs["binaries"]["mlx/lib/locked.metallib"]["unreadable"] is True
        assert "mlx/lib/nul\x00.so" not in fp_fs["binaries"]
        assert fp_fs["header_count"] == 1
    finally:
        os.chmod(locked_mlib, 0o644)

    # 4. File shrinks between stat and mmap (both truncate-to-0 and ValueError from mmap.mmap).
    shrink_mlib = tmp_path / "mlx" / "lib" / "shrink.metallib"
    shrink_mlib.write_bytes(_make_mtlb(b"A" * 32, b"B" * 16, b"C" * 16, b"D" * 32))
    shrink_hdr = tmp_path / "mlx" / "include" / "shrink.h"
    shrink_hdr.write_bytes(b"// hdr\n")
    dmap_sh = {
        "mlx-metal": {
            "version": "0.32.4",
            "root": tmp_path,
            "files": [{"path": "mlx/lib/shrink.metallib"}, {"path": "mlx/include/shrink.h"}],
        }
    }
    real_mmap = hc.mmap.mmap

    def _raising_mmap(*args, **kwargs):
        raise ValueError("mmap length is greater than file size")

    monkeypatch.setattr(hc.mmap, "mmap", _raising_mmap)
    fp_sh_err = fingerprint_mlx_from_records(dmap_sh, mode="fast", macos_version="26.6", macos_build="25G")
    assert fp_sh_err["binaries"]["mlx/lib/shrink.metallib"]["unreadable"] is True
    assert fp_sh_err["header_count"] == 1
    monkeypatch.setattr(hc.mmap, "mmap", real_mmap)

    # Simulate stale stat reporting 512 bytes after file was truncated to 0.
    shrink_mlib.write_bytes(b"")
    details_zero = hc._inspect_metallib_binary(str(shrink_mlib), 512, full=False)
    assert details_zero["sha256"] == _EMPTY_SHA256
    assert hc._sha256_file_mmap(str(shrink_mlib), 512) == _EMPTY_SHA256

    # 5. Corrupt SystemVersion.plist + failing platform.mac_ver() falls back without raising.
    corrupt_plist = tmp_path / "corrupt.plist"
    corrupt_plist.write_bytes(b"not a plist")
    real_open = open

    def _fake_open(path, *args, **kwargs):
        if str(path) == "/System/Library/CoreServices/SystemVersion.plist":
            return real_open(corrupt_plist, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _fake_open)
    monkeypatch.setattr(hc.platform, "mac_ver", lambda: (_ for _ in ()).throw(hc.plistlib.InvalidFileException()))
    monkeypatch.setattr(hc, "_run_cmd", lambda _argv: "")
    assert hc._read_macos_version_and_build_fast() == (None, None)
