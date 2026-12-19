"""fs-wtyz: detached closed-set archive seals, admission, release pointers and public projection.

Pure CPU. Archives are real directories on disk; faults are real files (extra, missing, tampered,
symlinked, FIFO), real seal/pointer edits, and real interrupts at every C-call boundary of the
member-hashing path.
"""

from __future__ import annotations

import dataclasses
import errno
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fast_search import archive_seal as asl
from fast_search.archive_seal import (
    AdmissionCache,
    ArchiveInputError,
    ArchiveIntegrityError,
    PublicProjectionError,
)
from fast_search.range_bundle import RangeBundleReader, pack_range_bundle
from fast_search.seekable_text import SeekableTextStore, pack_seekable_text_split, pack_seekable_text_store

DIGEST = "sha256:" + "ab" * 32
OTHER = "sha256:" + "cd" * 32


def _make_archive(parent: Path, name: str = "docs", payload: bytes = b"") -> Path:
    root = parent / name
    (root / "sub").mkdir(parents=True)
    (root / "a.bin").write_bytes(payload or os.urandom(3 << 20))  # spans several hash chunks
    (root / "sub" / "b.txt").write_text("hello archive\n")
    (root / "c.json").write_text('{"k": 1}\n')
    return root


def _open_fds() -> set[int]:
    root = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
    out = set()
    for name in os.listdir(root):
        try:
            os.fstat(int(name))
        except OSError:
            continue
        out.add(int(name))
    return out


# --- seal + admission ------------------------------------------------------------------------------


def test_seal_is_detached_and_admits_unchanged_archive(tmp_path: Path) -> None:
    root = _make_archive(tmp_path)
    sealed = asl.seal_archive(root, release_seq=1, input_digests={"corpus.jsonl": DIGEST})
    seal_path = tmp_path / "docs-seal.json"
    assert sealed.seal_path == seal_path and seal_path.is_file()
    assert not any(p.name.endswith("-seal.json") for p in root.rglob("*"))  # never inside the archive
    assert set(sealed.files) == {"a.bin", "sub/b.txt", "c.json"}
    assert sealed.files["a.bin"] == (asl.sha256_file(root / "a.bin")[0], 3 << 20)

    admitted = asl.admit_archive(root, expected_input_digests={"corpus.jsonl": DIGEST}, min_release_seq=1)
    assert (admitted.pack_id, admitted.release_seq, admitted.release_id) == (sealed.pack_id, 1, "docs-r000001")
    assert dict(admitted.files) == dict(sealed.files) and not admitted.fast_path
    assert json.loads(seal_path.read_text())["packId"] == sealed.pack_id


@pytest.mark.parametrize("fault", ["extra", "extra_hidden", "missing", "tampered_same_size", "resized", "empty_dir_file"])
def test_closed_set_rejects_extra_missing_and_tampered_files(tmp_path: Path, fault: str) -> None:
    root = _make_archive(tmp_path)
    asl.seal_archive(root, release_seq=1)
    if fault == "extra":
        (root / "sub" / "new.txt").write_text("x")
    elif fault == "extra_hidden":
        (root / ".range_manifest.tmp").write_text("left over")
    elif fault == "missing":
        (root / "c.json").unlink()
    elif fault == "tampered_same_size":
        data = bytearray((root / "a.bin").read_bytes())
        data[(3 << 20) - 1] ^= 0xFF
        (root / "a.bin").write_bytes(bytes(data))
    elif fault == "resized":
        with (root / "c.json").open("ab") as fp:
            fp.write(b" ")
    else:
        (root / "newdir").mkdir()
        (root / "newdir" / "x").write_bytes(b"")
    with pytest.raises(ArchiveIntegrityError):
        asl.admit_archive(root)


@pytest.mark.parametrize("where", ["file", "dir", "root", "seal", "member_target_inside"])
def test_symlinks_are_never_followed(tmp_path: Path, where: str) -> None:
    root = _make_archive(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    if where == "root":
        asl.seal_archive(root, release_seq=1)
        link = tmp_path / "linked"
        link.symlink_to(root, target_is_directory=True)
        (tmp_path / "linked-seal.json").write_bytes((tmp_path / "docs-seal.json").read_bytes())
        with pytest.raises(ArchiveIntegrityError, match="symlink"):
            asl.admit_archive(link)
        return
    if where == "seal":
        asl.seal_archive(root, release_seq=1)
        real = tmp_path / "real-seal.json"
        (tmp_path / "docs-seal.json").rename(real)
        (tmp_path / "docs-seal.json").symlink_to(real)
        with pytest.raises(ArchiveIntegrityError, match="symlink"):
            asl.admit_archive(root)
        return
    if where == "file":
        (root / "link.txt").symlink_to(outside)
    elif where == "dir":
        (root / "linkdir").symlink_to(tmp_path, target_is_directory=True)
    else:
        (root / "alias.json").symlink_to(root / "c.json")
    with pytest.raises(ArchiveIntegrityError, match="symlink"):
        asl.seal_archive(root, release_seq=1)  # refused when sealing ...
    (root / {"file": "link.txt", "dir": "linkdir", "member_target_inside": "alias.json"}[where]).unlink()
    asl.seal_archive(root, release_seq=1)
    (root / "late.txt").symlink_to(outside)
    with pytest.raises(ArchiveIntegrityError, match="symlink"):
        asl.admit_archive(root)  # ... and when admitting


def test_non_regular_files_are_refused(tmp_path: Path) -> None:
    root = _make_archive(tmp_path)
    os.mkfifo(root / "pipe")
    with pytest.raises(ArchiveIntegrityError, match="non-regular"):
        asl.seal_archive(root, release_seq=1)


def test_open_regular_file_rejects_a_swap_between_listing_and_open(tmp_path: Path) -> None:
    root = _make_archive(tmp_path)
    listed = os.lstat(root / "c.json")
    (root / "c.tmp").write_text('{"k": 2}\n')
    os.replace(root / "c.tmp", root / "c.json")  # a different inode under the listed name
    with pytest.raises(ArchiveIntegrityError, match="changed while being opened"):
        asl.sha256_file(root / "c.json", listed)


def test_upstream_input_digest_mismatch_is_stale(tmp_path: Path) -> None:
    root = _make_archive(tmp_path)
    asl.seal_archive(root, release_seq=1, input_digests={"corpus.jsonl": DIGEST, "model": OTHER})
    asl.admit_archive(root, expected_input_digests={"model": OTHER})  # subset pin is fine
    with pytest.raises(ArchiveIntegrityError, match="different upstream inputs"):
        asl.admit_archive(root, expected_input_digests={"corpus.jsonl": OTHER})
    with pytest.raises(ArchiveIntegrityError, match="different upstream inputs"):
        asl.admit_archive(root, expected_input_digests={"never-pinned": DIGEST})
    with pytest.raises(ArchiveInputError):
        asl.admit_archive(root, expected_input_digests={"corpus.jsonl": "sha256:XYZ"})  # caller's typo
    with pytest.raises(ArchiveInputError):
        asl.seal_archive(root, release_seq=2, input_digests={"corpus.jsonl": "md5:abc"})


def test_edited_seal_is_rejected(tmp_path: Path) -> None:
    root = _make_archive(tmp_path)
    asl.seal_archive(root, release_seq=1)
    seal_path = tmp_path / "docs-seal.json"
    seal = json.loads(seal_path.read_text())
    seal["files"]["c.json"]["sha256"] = "0" * 64  # hand edit without updating packId
    seal_path.write_text(json.dumps(seal))
    with pytest.raises(ArchiveIntegrityError, match="packId"):
        asl.admit_archive(root)
    seal_path.write_text("{not json")
    with pytest.raises(ArchiveIntegrityError, match="JSON"):
        asl.admit_archive(root)
    seal_path.unlink()
    with pytest.raises(ArchiveIntegrityError, match="missing"):
        asl.admit_archive(root)


@pytest.mark.parametrize("edit", ["inputs_missing", "inputs_null", "inputs_list", "schema_version_true"])
def test_structurally_invalid_seal_is_an_integrity_error(tmp_path: Path, edit: str) -> None:
    """Edits that keep packId valid (empty inputs hash like a missing key) must still be refused cleanly."""
    root = _make_archive(tmp_path)
    asl.seal_archive(root, release_seq=1)
    seal_path = tmp_path / "docs-seal.json"
    seal = json.loads(seal_path.read_text())
    if edit == "inputs_missing":
        del seal["inputDigests"]
    elif edit == "inputs_null":
        seal["inputDigests"] = None
    elif edit == "inputs_list":
        seal["inputDigests"] = []
    else:
        seal["schemaVersion"] = True
    seal_path.write_text(json.dumps(seal))
    with pytest.raises(ArchiveIntegrityError):
        asl.admit_archive(root)
    with pytest.raises(ArchiveIntegrityError):
        asl.admit_archive(root, expected_input_digests={"corpus": DIGEST})


def test_release_rollbacks_are_rejected(tmp_path: Path) -> None:
    r1 = _make_archive(tmp_path, asl.release_dir_name("docs", 1))
    r2 = _make_archive(tmp_path, asl.release_dir_name("docs", 2))
    asl.seal_archive(r1, release_seq=1, archive="docs")
    asl.seal_archive(r2, release_seq=2, archive="docs")
    with pytest.raises(ArchiveInputError, match="must exceed"):
        asl.seal_archive(r2, release_seq=2, archive="docs")  # re-sealing must move forward
    with pytest.raises(ArchiveIntegrityError, match="rollback"):
        asl.admit_archive(r1, min_release_seq=2)
    cache = AdmissionCache()
    asl.admit_archive(r2, cache=cache)
    with pytest.raises(ArchiveIntegrityError, match="rollback"):
        asl.admit_archive(r1, cache=cache)  # older release of the same archive after a newer one
    other = _make_archive(tmp_path, "other")
    asl.seal_archive(other, release_seq=1)
    asl.admit_archive(other, cache=cache)  # high-water marks are per archive
    with pytest.raises(ArchiveInputError):
        asl.seal_archive(r2, release_seq=True)  # type: ignore[arg-type]


def test_repeat_open_fast_path_skips_hashing_until_anything_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _make_archive(tmp_path)
    asl.seal_archive(root, release_seq=1)
    hashed: list[str] = []
    real = asl.sha256_file
    monkeypatch.setattr(asl, "sha256_file", lambda p, expect=None: hashed.append(Path(p).name) or real(p, expect))
    cache = AdmissionCache()

    first = asl.admit_archive(root, cache=cache)
    assert not first.fast_path and len(hashed) == 3
    hashed.clear()
    again = asl.admit_archive(root, cache=cache)
    assert again.fast_path and hashed == [] and again.pack_id == first.pack_id
    assert not asl.admit_archive(root).fast_path  # no cache, no fast path

    # Same-size tamper with the mtime put back: ctime still moves, so the fast path must not hide it.
    target = root / "a.bin"
    st = target.stat()
    data = bytearray(target.read_bytes())
    data[0] ^= 0xFF
    target.write_bytes(bytes(data))
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
    hashed.clear()
    with pytest.raises(ArchiveIntegrityError, match="SHA-256"):
        asl.admit_archive(root, cache=cache)
    assert "a.bin" in hashed


def test_parallel_hashing_matches_serial(tmp_path: Path) -> None:
    root = _make_archive(tmp_path)
    for i in range(12):
        (root / "sub" / f"f{i}.bin").write_bytes(os.urandom(70_000 + i))
    serial = asl.seal_archive(root, release_seq=1)
    parallel = asl.admit_archive(root, max_workers=4)
    assert dict(parallel.files) == dict(serial.files) and parallel.pack_id == serial.pack_id


# --- versioned releases + pointer ------------------------------------------------------------------


def test_release_pointer_swap_is_atomic_monotonic_and_admitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pointer = tmp_path / "docs.current.json"
    releases = []
    for seq in (1, 2):
        root = _make_archive(tmp_path, asl.release_dir_name("docs", seq))
        releases.append(asl.seal_archive(root, release_seq=seq, archive="docs"))
    asl.swap_release_pointer(pointer, releases[0])
    assert asl.admit_current_release(pointer).release_seq == 1
    asl.swap_release_pointer(pointer, releases[1])
    cache = AdmissionCache()
    current = asl.admit_current_release(pointer, cache=cache)
    assert (current.root.name, current.release_seq) == ("docs-r000002", 2)
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]  # temp files never linger

    with pytest.raises(ArchiveInputError, match="rollback"):
        asl.swap_release_pointer(pointer, releases[0])
    elsewhere = _make_archive(tmp_path / "nested", asl.release_dir_name("docs", 3))
    with pytest.raises(ArchiveInputError, match="pointer's directory"):
        asl.swap_release_pointer(pointer, asl.seal_archive(elsewhere, release_seq=3, archive="docs"))

    body = json.loads(pointer.read_text())
    body["release"] = "docs-r000001"  # pointer edited to an older release with a newer seq claim
    pointer.write_text(json.dumps(body))
    with pytest.raises(ArchiveIntegrityError):
        asl.admit_current_release(pointer)
    body["release"] = "../escape"
    pointer.write_text(json.dumps(body))
    with pytest.raises(ArchiveIntegrityError, match="malformed"):
        asl.read_release_pointer(pointer)

    pointer.write_text(json.dumps({**body, "release": "docs-r000002"}))
    r3 = _make_archive(tmp_path, asl.release_dir_name("docs", 3))
    adm3 = asl.seal_archive(r3, release_seq=3, archive="docs")
    monkeypatch.setattr(asl.os.path, "ismount", lambda p: Path(p) == pointer)
    with pytest.raises(ArchiveInputError, match="bind-mounted"):
        asl.swap_release_pointer(pointer, adm3)
    monkeypatch.undo()
    asl.swap_release_pointer(pointer, adm3)
    assert asl.read_release_pointer(pointer).release_dir == r3


def test_rejected_pointer_does_not_poison_the_admission_cache(tmp_path: Path) -> None:
    r1 = asl.seal_archive(_make_archive(tmp_path, "docs-r000001"), release_seq=1, archive="docs")
    asl.seal_archive(_make_archive(tmp_path, "docs-r000002"), release_seq=2, archive="docs")  # staged, not live
    good = tmp_path / "docs.current.json"
    asl.swap_release_pointer(good, r1)
    bad = tmp_path / "bad.current.json"  # names the staged release but carries r1's identity
    bad.write_text(json.dumps({**json.loads(good.read_text()), "release": "docs-r000002"}))
    cache = AdmissionCache()
    with pytest.raises(ArchiveIntegrityError, match="does not match pointer"):
        asl.admit_current_release(bad, cache=cache)
    assert asl.admit_current_release(good, cache=cache).release_seq == 1  # live release still admits
    body = json.loads(good.read_text())
    body["schemaVersion"] = True
    good.write_text(json.dumps(body))
    with pytest.raises(ArchiveIntegrityError, match="schema"):
        asl.read_release_pointer(good)


def test_pointer_swap_refuses_bind_mounts_seen_only_by_mountinfo_or_ebusy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pointer = tmp_path / "docs.current.json"
    r1 = asl.seal_archive(_make_archive(tmp_path, "docs-r000001"), release_seq=1, archive="docs")
    asl.swap_release_pointer(pointer, r1)
    r2 = asl.seal_archive(_make_archive(tmp_path, "docs-r000002"), release_seq=2, archive="docs")
    escaped = str(pointer).replace(" ", "\\040")
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(f"36 35 98:0 /srv/ptr {escaped} rw,noatime master:1 - ext4 /dev/root rw\n")
    monkeypatch.setattr(asl, "_MOUNTINFO", str(mountinfo))  # same-device file bind mount: ismount() says no
    with pytest.raises(ArchiveInputError, match="bind-mounted"):
        asl.swap_release_pointer(pointer, r2)
    monkeypatch.setattr(asl, "_MOUNTINFO", str(tmp_path / "absent"))

    def busy(src: object, dst: object) -> None:
        raise OSError(errno.EBUSY, "Device or resource busy")

    monkeypatch.setattr(asl.os, "replace", busy)
    with pytest.raises(ArchiveInputError, match="bind-mounted"):
        asl.swap_release_pointer(pointer, r2)
    monkeypatch.undo()
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert asl.read_release_pointer(pointer).release_seq == 1


# --- error class separation ------------------------------------------------------------------------


def test_input_and_integrity_errors_are_distinct_classes() -> None:
    assert issubclass(ArchiveInputError, ValueError) and not issubclass(ArchiveInputError, RuntimeError)
    assert issubclass(ArchiveIntegrityError, RuntimeError) and not issubclass(ArchiveIntegrityError, ValueError)
    assert issubclass(PublicProjectionError, ArchiveInputError)
    with pytest.raises(ArchiveInputError):
        asl.release_dir_name("a/b", 1)
    with pytest.raises(ArchiveInputError):
        asl.release_dir_name("docs", 0)


# --- fail-closed public projection -----------------------------------------------------------------


def test_pii_detector_flags_contact_columns_only() -> None:
    names = [
        "title", "body", "hotel", "streetAddress", "home_phone", "EMAIL", "e_mail", "SSN", "ssn_last4",
        "telephoneNo", "IPAddress", "mobile", "zip", "attributes", "mailbox_size",
    ]
    assert asl.find_pii_columns(names) == [
        "streetAddress", "home_phone", "EMAIL", "e_mail", "SSN", "ssn_last4", "telephoneNo", "IPAddress", "mobile",
    ]
    plural_or_unsplit = [
        "emails", "user_emails", "addresses", "mailing_addresses", "phones", "user_phones", "streets", "ssns",
        "mobiles", "addrs", "emailaddress", "phonenumber", "streetaddress", "homephone", "socialsecuritynumber",
    ]
    assert asl.find_pii_columns(plural_or_unsplit) == plural_or_unsplit
    assert asl.find_pii_columns(["classname", "sessions", "status", "hotels", "attribute_set", "mailbox"]) == []


def _records() -> list[dict[str, Any]]:
    return [
        {"title": f"Doc {i}", "body": f"public body {i}", "email": f"user{i}@example.org", "phone": "555-0100"}
        for i in range(160)
    ]


def test_projection_is_default_deny_and_fails_closed() -> None:
    recs = _records()
    texts, cols = asl.render_public_texts(recs, allowed_public_columns=["title", "body"])
    assert cols == ("title", "body") and texts[3] == "Doc 3\npublic body 3"
    assert not any("@" in t or "555" in t for t in texts)  # non-allowlisted columns never appear
    with pytest.raises(PublicProjectionError, match="explicit"):
        asl.render_public_texts(recs, allowed_public_columns=None)
    with pytest.raises(PublicProjectionError, match="PII"):
        asl.render_public_texts(recs, allowed_public_columns=["title", "email"])
    with pytest.raises(PublicProjectionError, match="absent"):
        asl.render_public_texts(recs, allowed_public_columns=["title", "tilte"])
    with pytest.raises(PublicProjectionError):
        asl.render_public_texts(recs, allowed_public_columns="title")  # a bare string is not a list
    enclave, _ = asl.render_public_texts(recs, allowed_public_columns=["title", "email"], private_enclave=True)
    assert enclave[0] == "Doc 0\nuser0@example.org"
    with pytest.raises(ArchiveInputError, match="only apply"):
        asl.coerce_public_texts(["plain"], allowed_public_columns=["title"])
    with pytest.raises(ArchiveInputError, match="mix"):
        asl.coerce_public_texts(["plain", {"title": "x"}], allowed_public_columns=["title"])
    assert asl.coerce_public_texts(["plain"]) == (["plain"], None)


def test_text_store_builder_refuses_pii_before_writing(tmp_path: Path) -> None:
    out = tmp_path / "t.fstx"
    with pytest.raises(PublicProjectionError, match="PII"):
        pack_seekable_text_store(_records(), out, allowed_public_columns=["title", "phone"])
    with pytest.raises(PublicProjectionError, match="explicit"):
        pack_seekable_text_store(_records(), out)
    assert not out.exists()
    pack_seekable_text_store(_records(), out, allowed_public_columns=["body", "title"])
    with SeekableTextStore.open(out) as store:
        assert store.get_doc(7) == "public body 7\nDoc 7"
        assert not any("@" in store.get_doc(i) for i in range(160))


def test_split_text_builder_projects_records_and_refuses_pii(tmp_path: Path) -> None:
    meta, frames = tmp_path / "t.meta.bin", tmp_path / "t.frames.bin"
    with pytest.raises(PublicProjectionError, match="PII"):
        pack_seekable_text_split(_records(), meta, frames, allowed_public_columns=["title", "email"])
    assert not meta.exists() and not frames.exists()
    pack_seekable_text_split(_records(), meta, frames, allowed_public_columns=["title"])
    with SeekableTextStore.open(meta, frames_path=frames) as store:
        assert store.get_doc(9) == "Doc 9"
        assert not any("@" in store.get_doc(i) or "body" in store.get_doc(i) for i in range(160))


# --- sealed Range bundle end to end ----------------------------------------------------------------


def _bundle(tmp_path: Path, **kw: Any) -> tuple[Path, np.ndarray]:
    rng = np.random.default_rng(7)
    vecs = rng.standard_normal((160, 128)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    root = tmp_path / asl.release_dir_name("bundle", 1)
    pack_range_bundle(vecs, _records(), root, nlist=4, codec="osq_2b", kmeans_iters=4, max_workers=1, **kw)
    return root, vecs


def test_range_bundle_records_projection_and_sealed_open(tmp_path: Path) -> None:
    with pytest.raises(PublicProjectionError, match="PII"):
        _bundle(tmp_path, allowed_public_columns=["title", "email"])
    root, vecs = _bundle(tmp_path, allowed_public_columns=["title", "body"])
    manifest = json.loads((root / "range_manifest.json").read_text())
    assert manifest["publicProjection"] == {"columns": ["title", "body"], "privateEnclave": False}

    adm = asl.seal_archive(root, release_seq=1, archive="bundle")
    with RangeBundleReader(root, admission=asl.admit_archive(root)) as reader:
        ids, _, _ = reader.search_dense(vecs[5], top_k=3)
        assert int(ids[0]) == 5
        assert reader.text is not None and "@" not in reader.text.get_doc(5)
        with pytest.raises(ArchiveInputError):
            reader.search_dense(vecs[5], top_k=0)
        with pytest.raises(ValueError):  # still a ValueError for existing callers
            reader.search_dense(vecs[5][:7], top_k=3)

        for call in (
            lambda: reader.search_dense(vecs[5], top_k=True),
            lambda: reader.select_probes(vecs[5], nprobe=True),
            lambda: reader.select_probes(vecs[5], max_nprobe=True),
            lambda: reader.search_hybrid(vecs[5], "public body", top_k=False),
        ):
            with pytest.raises(ArchiveInputError):  # bool ints are the caller's fault (400), not a pack fault
                call()

    clusters = manifest["assets"]["ivfClusters"]["url"]
    sealed = asl.admit_archive(root)
    forged = dataclasses.replace(sealed, files={**sealed.files, clusters: ("0" * 64, sealed.files[clusters][1])})
    with pytest.raises(ArchiveIntegrityError, match="disagrees with the archive seal"):
        RangeBundleReader(root, admission=forged)
    dropped = dataclasses.replace(sealed, files={k: v for k, v in sealed.files.items() if k != clusters})
    with pytest.raises(ArchiveIntegrityError, match="not part of the sealed archive"):
        RangeBundleReader(root, admission=dropped)

    other = _make_archive(tmp_path, "unrelated")
    with pytest.raises(ArchiveInputError, match="does not belong"):
        RangeBundleReader(root, admission=asl.seal_archive(other, release_seq=1))
    manifest_path = root / "range_manifest.json"
    original = manifest_path.read_bytes()
    manifest_path.unlink()
    with pytest.raises(ArchiveIntegrityError):
        RangeBundleReader(root, admission=sealed)  # missing manifest under a seal is a pack fault
    with pytest.raises(ValueError):
        RangeBundleReader(root)  # unsealed opens keep their ValueError contract
    (tmp_path / "manifest.real").write_bytes(original)
    manifest_path.symlink_to(tmp_path / "manifest.real")
    with pytest.raises(ArchiveIntegrityError):
        RangeBundleReader(root, admission=sealed)
    manifest_path.unlink()
    manifest_path.write_bytes(original)
    manifest["searchDefaults"]["maxNprobe"] = 99  # manifest changed after admission
    (root / "range_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ArchiveIntegrityError, match="changed since"):
        RangeBundleReader(root, admission=adm)
    with pytest.raises(ArchiveIntegrityError):
        asl.admit_archive(root)


# --- descriptor ownership and purity ---------------------------------------------------------------


class _InterruptAtCall:
    """``sys.setprofile`` hook raising ``KeyboardInterrupt`` before/after the n-th C call (n=-1 counts)."""

    def __init__(self, event: str, n: int = -1) -> None:
        self.event, self.n, self.seen, self.fired = event, n, 0, False

    def __call__(self, frame: Any, event: str, arg: Any) -> None:
        if self.fired or event != self.event or frame.f_globals.get("__name__") == __name__:
            return  # only C calls made by the code under test, not by this harness
        if self.seen == self.n:
            self.fired = True
            sys.setprofile(None)
            raise KeyboardInterrupt(f"injected at {event} {getattr(arg, '__qualname__', arg)}")
        self.seen += 1


def _run(hook: _InterruptAtCall, fn: Any) -> None:
    sys.setprofile(hook)
    try:
        fn()
    except KeyboardInterrupt:
        if not hook.fired:
            raise
    finally:
        sys.setprofile(None)


@pytest.mark.parametrize("event", ["c_call", "c_return"])
def test_interrupt_at_every_c_call_of_member_hashing_leaks_no_descriptor(tmp_path: Path, event: str) -> None:
    root = _make_archive(tmp_path, payload=b"z" * 4096)
    target, listed = root / "a.bin", os.lstat(root / "a.bin")
    asl.sha256_file(target, listed)  # warm up: the first call makes extra one-off C calls
    counter = _InterruptAtCall(event)
    _run(counter, lambda: asl.sha256_file(target, listed))
    assert counter.seen >= 4, "expected open/fstat/digest/close boundaries"
    before = _open_fds()
    for n in range(counter.seen):
        hook = _InterruptAtCall(event, n)
        _run(hook, lambda: asl.sha256_file(target, listed))
        assert hook.fired
        gc.collect()
        assert not (_open_fds() - before), f"{event} interrupt at C call {n} leaked a descriptor"


def test_failed_admissions_leak_no_descriptors(tmp_path: Path) -> None:
    root = _make_archive(tmp_path)
    asl.seal_archive(root, release_seq=1)
    (root / "c.json").write_text('{"k": 9}\n')
    before = _open_fds()
    for _ in range(20):
        with pytest.raises(ArchiveIntegrityError):
            asl.admit_archive(root, max_workers=4)
    gc.collect()
    assert not (_open_fds() - before)


def test_archive_seal_is_pure_stdlib() -> None:
    code = (
        "import sys, fast_search.archive_seal; "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('numpy', 'mlx'));"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("payload", ['{"schemaVersion": "1"}\n', "[]\n"])
def test_sealed_malformed_manifest_raises_integrity_error(tmp_path: Path, payload: str) -> None:
    bundle = tmp_path / "bad_bundle"
    bundle.mkdir()
    (bundle / "range_manifest.json").write_text(payload, encoding="utf-8")
    asl.seal_archive(bundle, release_seq=1)
    admission = asl.admit_archive(bundle)
    with pytest.raises(ArchiveIntegrityError):
        RangeBundleReader(bundle, admission=admission)


def test_seekable_text_store_composes_frame_checksums_and_public_columns(tmp_path: Path) -> None:
    from fast_search.seekable_text import SeekableTextStore, pack_seekable_text_store

    records = [
        {"title": "Alpha", "body": "First doc", "ssn": "000-00-0000"},
        {"title": "Beta", "body": "Second doc", "ssn": "111-11-1111"},
    ]
    out = tmp_path / "text_checked.fstx"
    pack_seekable_text_store(
        records,
        out,
        frame_checksums=True,
        allowed_public_columns=["title", "body"],
    )
    with SeekableTextStore.open(out) as store:
        assert len(store) == 2
        assert "Alpha" in store[0] and "000-00-0000" not in store[0]
        assert "Beta" in store[1] and "111-11-1111" not in store[1]
