"""Pure-CPU verification of per-model worker templates across all built-in models."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_worker.models import compute_code_fingerprint
from fast_shared import (
    batch_cache as bc,
    batch_identity,
    batch_placement as placement,
    batch_resident,
    batch_templates as bt,
    batch_worker,
    worker_bridge,
)
from fast_shared.gateway import BUILTIN_MODEL_CATALOG


def _probe_receipt(node: str, data: bytes) -> dict:
    return dict(
        job_id="probe",
        node_id=node,
        state="succeeded",
        attempt=1,
        fencing_token=1,
        exit_code=0,
        extra={"artifact_sha256": {"chunk_out.json": hashlib.sha256(data).hexdigest()}},
    )


def test_every_builtin_gateway_model_has_exact_worker_template():
    catalog_by_id = {spec.model_id: spec for spec in BUILTIN_MODEL_CATALOG}
    assert set(bt.WORKER_TEMPLATES_BY_ID) == set(catalog_by_id)
    assert len(bt.BUILTIN_WORKER_TEMPLATES) == len(BUILTIN_MODEL_CATALOG)

    for model_id, spec in catalog_by_id.items():
        tmpl = spec.worker_template()
        assert tmpl is not None
        assert tmpl == bt.template_for_model(model_id)
        assert tmpl == bt.template_for_factory(spec.factory)
        assert tmpl.model_id == spec.model_id
        assert tmpl.factory == spec.factory
        assert tmpl.package == spec.package
        assert tmpl.profile == spec.batch_profile
        assert tmpl.options == spec.factory_kwargs
        assert tmpl.supports_protected_placement is True
        assert tmpl.supports_resident is True
        if spec.kind == "embedding":
            assert tmpl.allowed_kinds == ("embeddings",)
            assert tmpl.supports_prefix_cache is False
        else:
            assert tmpl.allowed_kinds == ("chat", "completions")

    assert bt.template_for_model("unknown-custom") is None
    assert bt.template_for_factory("custom_pkg.engine:CustomEngine") is None


def test_runtime_digest_scoping_and_gemma_default_parity(monkeypatch):
    assert placement.runtime_digest() == placement.runtime_digest("gemma4")
    assert placement.runtime_digest() == placement.runtime_digest(bt.DEFAULT_TEMPLATE)

    base = {t.model_id: placement.runtime_digest(t) for t in bt.BUILTIN_WORKER_TEMPLATES}
    assert len(set(base.values())) == len(bt.BUILTIN_WORKER_TEMPLATES)

    # Model-scoped env vars affect only that template's runtime digest.
    monkeypatch.setenv("FAST_QWEN3_TEST_TOGGLE", "on")
    assert placement.runtime_digest("qwen3") != base["qwen3"]
    assert placement.runtime_digest("gemma4") == base["gemma4"]
    assert placement.runtime_digest("bge-small") == base["bge-small"]
    monkeypatch.delenv("FAST_QWEN3_TEST_TOGGLE")

    # Shared inference policy affects every template, while local GPU lock env affects none.
    monkeypatch.setenv("FAST_SILICON_GPU_LOCK_HELD_PATH", "/tmp/local-only")
    for t in bt.BUILTIN_WORKER_TEMPLATES:
        assert placement.runtime_digest(t) == base[t.model_id]
    monkeypatch.setenv("FAST_SILICON_SHARED_KNOB", "1")
    for t in bt.BUILTIN_WORKER_TEMPLATES:
        assert placement.runtime_digest(t) != base[t.model_id]


@pytest.mark.parametrize("tmpl", bt.BUILTIN_WORKER_TEMPLATES, ids=lambda t: t.model_id)
def test_protected_preflight_supports_every_builtin_template(tmp_path, tmpl):
    node = "approved"
    url = "https://coordinator.invalid"
    executor = worker_bridge.FastWorkerBatchExecutor(
        mode="fast-worker",
        approved_node=node,
        trust_coordinator=True,
        coordinator_url=url,
        token_file="token",
    )
    code = compute_code_fingerprint()
    client = Mock(base_url=url, protected_transport=True)
    client.health.return_value = dict(authenticated=True, protected_placement=1, code_fingerprint=code)
    caps = SimpleNamespace(protected_placement=1, code_fingerprint=code)
    client.list_nodes.return_value = [SimpleNamespace(node_id=node, status="online", caps=caps)]

    state: dict = {}
    recovery = batch_worker.WorkerRecovery(
        lambda: state, Mock(), threading.Event(), int(time.time()) + 60,
        batch_worker.destination_digest(executor),
    )
    target = worker_bridge.BatchChunkTarget(tmpl.factory, tmpl.options, profile=tmpl.profile)
    kind = tmpl.allowed_kinds[0]
    payload = dict(
        kind=kind,
        model_name=tmpl.model_id,
        factory=tmpl.factory,
        factory_kwargs=tmpl.options,
        _model_stamp="local-stamp",
        _model_sha256="weights-" + tmpl.model_id,
        _placement=dict(node=node, runtime="runtime-" + tmpl.model_id),
    )

    seen_cmds: list[list[str]] = []

    def submit(spec):
        seen_cmds.append(list(spec.cmd))
        assert spec.cmd[-1].startswith("--challenge=")
        if tmpl.model_id == "gemma4":
            assert not any(a.startswith("--template=") for a in spec.cmd)
        else:
            assert f"--template={tmpl.model_id}" in spec.cmd
        challenge = spec.cmd[-1].split("=", 1)[1]
        proof = dict(
            job="probe",
            node=node,
            fence=1,
            challenge=challenge,
            model="weights-" + tmpl.model_id,
            runtime="runtime-" + tmpl.model_id,
        )
        data = json.dumps(proof).encode()
        client.download_artifact.return_value = data
        job = SimpleNamespace(
            job_id="probe",
            spec=spec,
            state="succeeded",
            attempts=1,
            exit_code=0,
            node_id=node,
            fencing_token=1,
            artifact_ids=[],
            receipt=_probe_receipt(node, data),
        )
        client.get_job.return_value = job
        return job

    client.submit_job.side_effect = submit
    client.upload_bundle.side_effect = lambda data, sha256: {"bundle_id": hashlib.sha256(data).hexdigest()}

    spec = batch_worker._prepare(
        executor, recovery, state, client, True, "b", tmpl.model_id, target, payload, tmp_path, threading.Event(),
    )
    assert len(seen_cmds) == 1
    assert spec.protected_node_id == node
    client.upload_bundle.assert_called_once()

    # Wrong request kind must fail closed before probing or uploading.
    bad_kind = "embeddings" if kind != "embeddings" else "chat"
    with pytest.raises(ValueError, match="approved model templates"):
        placement.preflight(client, node, target, {**payload, "kind": bad_kind}, recovery, threading.Event())


def test_probe_child_and_placement_for_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("fast_worker.protected.verify_lease", lambda node: ("job-1", node, 1))
    monkeypatch.setattr(placement, "runtime_digest", lambda tmpl=None: f"rt:{bt.resolve_template(tmpl).model_id}")
    monkeypatch.setattr(placement, "model_proof", lambda factory, opts: (f"mp:{factory}", "stamp"))

    placement.probe_child("m5", "abc123", template_id="bge-small")
    proof = json.loads((tmp_path / placement.OUTPUT).read_text())
    assert proof == dict(
        job="job-1",
        node="m5",
        fence=1,
        challenge="abc123",
        runtime="rt:bge-small",
        model="mp:fast_bge_small.engine:FastBgeSmall",
    )

    with pytest.raises(ValueError, match="Unsupported"):
        placement.probe_child("m5", "abc123", template_id="unknown-model")

    # Multi-model journal placement resolves each factory without exposing raw names.
    f_gemma = bt.template_for_model("gemma4").factory
    f_qwen3 = bt.template_for_model("qwen3").factory
    multi = {
        "node": "m5",
        "runtimes": {
            batch_identity.digest(f_gemma): "rt-gemma",
            batch_identity.digest(f_qwen3): "rt-qwen3",
        },
    }
    assert placement.placement_for_target(multi, f_gemma) == {"node": "m5", "runtime": "rt-gemma"}
    assert placement.placement_for_target(multi, f_qwen3) == {"node": "m5", "runtime": "rt-qwen3"}
    assert placement.placement_for_target(multi, "other:Engine") == {"node": "m5", "runtime": ""}
    assert placement.placement_for_target({"node": "m5", "runtime": "single"}, f_gemma) == {
        "node": "m5",
        "runtime": "single",
    }


@pytest.mark.parametrize("tmpl", bt.BUILTIN_WORKER_TEMPLATES, ids=lambda t: t.model_id)
def test_resident_opt_in_emits_key_for_every_builtin_template(tmp_path, tmpl):
    executor = worker_bridge.FastWorkerBatchExecutor(resident=True)
    target = worker_bridge.BatchChunkTarget(tmpl.factory, tmpl.options, profile=tmpl.profile)
    cmd = executor._chunk_spec(
        "batch",
        tmpl.model_id,
        target,
        {"node_id": "local"},
        None,
        tmp_path / "in",
        tmp_path / "out",
        verified=True,
        resident_stamp="stamp-1",
    ).cmd
    assert cmd[-1].startswith("--resident-key=")

    # Custom/unvetted factory must stay excluded.
    unvetted = executor._chunk_spec(
        "batch",
        "custom",
        worker_bridge.BatchChunkTarget("custom_pkg.engine:Custom", {}, profile="gpu"),
        {"node_id": "local"},
        None,
        tmp_path / "in",
        tmp_path / "out",
        verified=True,
        resident_stamp="stamp-1",
    ).cmd
    assert not any(a.startswith("--resident-key=") for a in unvetted)


def _zero_prefix_stats() -> dict[str, int]:
    return dict(
        bytes_held=0,
        snapshot_count=0,
        node_count=0,
        seen_first_chunks=0,
        header_bytes_held=0,
        header_entries=0,
    )


def _make_fake_engine(tmpl: bt.WorkerTemplate):
    tok_model = Mock()
    stats = _zero_prefix_stats()

    if tmpl.reset_kind == "gemma4":
        return SimpleNamespace(
            prefix_disk_store=None,
            clear_prefix_cache=Mock(),
            clear_session_drafters=Mock(),
            _grammar_cache={"g": 1},
            prefix_tree_stats=lambda: stats,
            _session_drafters={},
            _ephemeral_suffix_drafter=None,
            _ane_workers={},
            _ane_rings={},
            _b1_slot_cache_buf=None,
            model=SimpleNamespace(remapper=SimpleNamespace(_fallback_cache={"k": 1})),
            tokenizer=SimpleNamespace(backend=SimpleNamespace(model=tok_model)),
        ), stats, tok_model

    if tmpl.reset_kind == "qwen3":
        return SimpleNamespace(
            prefix_disk_store=None,
            clear_prefix_cache=Mock(),
            clear_session_drafters=Mock(),
            _grammar_cache={"g": 1},
            _prefix_cache={"p": 1},
            last_spec_stats={"accepted": 2},
            prefix_tree=SimpleNamespace(stats=lambda: stats),
            _session_drafters={},
            _ephemeral_suffix_drafter=None,
            tokenizer=SimpleNamespace(backend_tokenizer=SimpleNamespace(model=tok_model)),
        ), stats, tok_model

    if tmpl.reset_kind == "qwen4":
        rolling = SimpleNamespace(_active_pass=None)
        return SimpleNamespace(
            prefix_disk_store=None,
            clear_prefix_cache=Mock(),
            clear_session_drafters=Mock(),
            _rolling_cache={(1, "gpu"): rolling},
            prefix_tree_stats=lambda: stats,
            _session_drafters={},
            _ephemeral_suffix_drafter=None,
            last_mtp_stats={"draft": 4},
            tokenizer=SimpleNamespace(_encoding=Mock()),
        ), stats, None

    if tmpl.reset_kind == "gpt_oss":
        return SimpleNamespace(
            prefix_disk_store=None,
            clear_prefix_cache=Mock(),
            _grammar_cache={"g": 1},
            _prefix_cache={"p": 1},
            prefix_tree_stats=lambda: stats,
            tokenizer=SimpleNamespace(backend=SimpleNamespace(model=tok_model)),
        ), stats, tok_model

    if tmpl.reset_kind == "bge_small":
        buf = Mock()
        return SimpleNamespace(
            last_stats={"gpu_docs": 2},
            _q_buf=buf,
            tokenizer=SimpleNamespace(
                _tok=SimpleNamespace(model=SimpleNamespace()),  # WordPiece has no _resize_cache
                _trunc_cache={512: Mock()},
                _prefix_frame_cache={"query: ": ([1], [2])},
            ),
        ), stats, None

    if tmpl.reset_kind == "embeddinggemma2":
        arange_sentinel = Mock()
        scratch = SimpleNamespace(
            h_all=Mock(),
            ids_flat=Mock(),
            out_embs=Mock(),
            arange_s=arange_sentinel,
        )
        return SimpleNamespace(
            last_stats={"ane_docs": 4},
            _query_scratch=scratch,
            _ane_scratch=None,
            _ane_scratch_b=None,
            _cpu_scratch=None,
            tokenizer=SimpleNamespace(
                _tok=SimpleNamespace(model=tok_model),
                _trunc_cache={256: Mock()},
                _prefix_frame_cache={"task: ": ([1], [2])},
            ),
        ), stats, tok_model

    if tmpl.reset_kind == "pplx":
        local = threading.local()
        local.stats = {"gpu_docs": 3}
        return SimpleNamespace(
            _latest_stats={"gpu_docs": 3},
            _local_stats=local,
            tokenizer=SimpleNamespace(_tokenizer=SimpleNamespace(model=tok_model)),
        ), stats, tok_model

    raise AssertionError(f"Unhandled reset_kind: {tmpl.reset_kind}")


@pytest.mark.parametrize("tmpl", bt.BUILTIN_WORKER_TEMPLATES, ids=lambda t: t.model_id)
def test_resident_acquire_and_reset_for_every_builtin_template(monkeypatch, tmpl):
    engine, stats, tok_model = _make_fake_engine(tmpl)
    monkeypatch.setattr(batch_identity, "load_engine", Mock(return_value=engine))

    model = batch_resident.Model()
    assert model.acquire(None, {}, "stamp-1", template=tmpl) is engine
    if tok_model is not None:
        tok_model._resize_cache.assert_called_once_with(0)
        tok_model._clear_cache.assert_called_once()

    # Reuse with same template & stamp succeeds; switching model fails closed.
    assert model.acquire(None, {}, "stamp-1", template=tmpl) is engine
    other = next(t for t in bt.BUILTIN_WORKER_TEMPLATES if t.model_id != tmpl.model_id)
    with pytest.raises(ValueError, match="changed"):
        model.acquire(None, {}, "stamp-1", template=other)

    # Clean reset clears all mutable caches and preserves constant arange_s on EmbeddingGemma-2.
    batch_resident.reset(engine, template=tmpl)
    if tmpl.reset_kind == "bge_small":
        engine._q_buf.fill.assert_called_once_with(0)
        assert not engine.tokenizer._trunc_cache and not engine.tokenizer._prefix_frame_cache
    elif tmpl.reset_kind == "embeddinggemma2":
        engine._query_scratch.h_all.fill.assert_called_once_with(0)
        engine._query_scratch.ids_flat.fill.assert_called_once_with(0)
        engine._query_scratch.out_embs.fill.assert_called_once_with(0)
        engine._query_scratch.arange_s.fill.assert_not_called()
        assert not engine.tokenizer._trunc_cache and not engine.tokenizer._prefix_frame_cache
    elif tmpl.reset_kind == "pplx":
        assert not engine._latest_stats and engine._local_stats.stats is None
    elif tmpl.reset_kind == "qwen3":
        assert not engine._prefix_cache and not engine._grammar_cache and engine.last_spec_stats is None
    elif tmpl.reset_kind == "qwen4":
        assert not engine._rolling_cache and engine.last_mtp_stats is None
    elif tmpl.reset_kind == "gpt_oss":
        assert not engine._grammar_cache and not engine._prefix_cache

    # Fail-closed leak detection per model family.
    if tmpl.reset_kind in ("gemma4", "qwen3", "qwen4", "gpt_oss"):
        stats["bytes_held"] = 128
        with pytest.raises(RuntimeError, match="retained"):
            batch_resident.reset(engine, template=tmpl)
        stats["bytes_held"] = 0
        engine.prefix_disk_store = object()
        with pytest.raises(ValueError, match="disk"):
            batch_resident.reset(engine, template=tmpl)
        engine.prefix_disk_store = None
        if tmpl.reset_kind == "qwen4":
            engine._rolling_cache[(1, "gpu")] = SimpleNamespace(_active_pass=object())
            with pytest.raises(RuntimeError, match="active rolling pass"):
                batch_resident.reset(engine, template=tmpl)
    elif tmpl.reset_kind in ("bge_small", "embeddinggemma2"):
        # Simulate a non-clearing dict leak (custom dict whose clear() fails to empty it).
        class StickyDict(dict):
            def clear(self):
                pass

        engine.tokenizer._prefix_frame_cache = StickyDict(leaked=1)
        with pytest.raises(RuntimeError, match="retained"):
            batch_resident.reset(engine, template=tmpl)
    elif tmpl.reset_kind == "pplx":
        class StickyDict(dict):
            def clear(self):
                pass

        engine._latest_stats = StickyDict(leaked=1)
        with pytest.raises(RuntimeError, match="retained"):
            batch_resident.reset(engine, template=tmpl)


def test_prefix_cache_capability_gating_and_env_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "_runtime_files", lambda tmpl=None: {})
    scope = hashlib.sha256(b"token-for-template-prefix-cache-tests").hexdigest()
    cache = bc.BatchCache(tmp_path, scope, budget_mb=64)

    def make_payload(tmpl: bt.WorkerTemplate):
        return dict(
            factory=tmpl.factory,
            kind=tmpl.allowed_kinds[0],
            prompts=["hello"],
            model_name=tmpl.model_id,
            factory_kwargs=tmpl.options,
            gen_kwargs={"mode": "gpu"},
            _model_sha256="0" * 64,
            _model_stamp="a" * 64,
            _batch_cache=cache.ticket(cache.generation(), int(time.time()) + 3600),
        )

    for tmpl in bt.BUILTIN_WORKER_TEMPLATES:
        payload = make_payload(tmpl)
        with bc.open_cache(payload, tmp_path) as overrides:
            if tmpl.supports_prefix_cache:
                assert overrides["prefix_disk_pin_sessions"] is True
                assert overrides["prefix_disk_budget_mb"] == 64
            else:
                assert overrides == {}

    # Runtime drift inside qwen3 env prefix raises for qwen3 only, not gemma4.
    qwen3 = bt.template_for_model("qwen3")
    gemma4 = bt.template_for_model("gemma4")
    with pytest.raises(RuntimeError, match="Runtime changed"):
        with bc.open_cache(make_payload(qwen3), tmp_path):
            monkeypatch.setenv("FAST_QWEN3_DRIFT", "1")
    monkeypatch.delenv("FAST_QWEN3_DRIFT")
    with bc.open_cache(make_payload(gemma4), tmp_path) as overrides:
        assert overrides
        monkeypatch.setenv("FAST_QWEN3_DRIFT", "1")


@pytest.mark.parametrize("model_id", ["qwen3", "bge-small"])
def test_execute_batch_chunk_file_protected_non_gemma_templates(tmp_path, monkeypatch, model_id):
    tmpl = bt.template_for_model(model_id)
    assert tmpl is not None
    src = tmp_path / "in.json"
    dst = tmp_path / "out.json"
    rt = f"rt-{model_id}"
    payload = dict(
        kind=tmpl.allowed_kinds[0],
        model_name=tmpl.model_id,
        factory=tmpl.factory,
        factory_kwargs=tmpl.options,
        _model_stamp="stamp-1",
        _model_sha256="sha-1",
        _worker={},
        _placement=dict(node="m5", runtime=rt),
    )
    src.write_text(json.dumps(payload))

    monkeypatch.setattr("fast_worker.protected.verify_lease", lambda node: ("job-1", node, 1))
    monkeypatch.setattr(placement, "runtime_digest", lambda t=None: f"rt-{bt.resolve_template(t).model_id}")
    monkeypatch.setattr(batch_identity, "model_proof", lambda spec, kw: ("sha-1", "stamp-1"))
    monkeypatch.setattr(batch_identity, "verify_factory", lambda *a, **kw: "stamp-1")
    monkeypatch.setattr(batch_identity, "load_engine", lambda *a, **kw: SimpleNamespace(close=Mock()))
    monkeypatch.setattr(worker_bridge, "child_identity", lambda *a: {"deadline": None})
    monkeypatch.setattr(worker_bridge, "split_chunks", lambda x: [x])
    monkeypatch.setattr(worker_bridge, "_import_factory", Mock())
    monkeypatch.setattr(worker_bridge, "_execute_chunk", Mock(return_value={"kind": tmpl.allowed_kinds[0], "ok": True}))

    rc = worker_bridge.execute_batch_chunk_file(src, dst, verified=True, protected_node="m5")
    assert rc == 0 and json.loads(dst.read_text())["ok"] is True

    # Wrong model_name or wrong kind must fail closed before opening the model.
    src.write_text(json.dumps({**payload, "model_name": "gemma4"}))
    with pytest.raises(ValueError, match="Unverified installed runner"):
        worker_bridge.execute_batch_chunk_file(src, dst, verified=True, protected_node="m5")

    bad_kind = "embeddings" if tmpl.allowed_kinds[0] != "embeddings" else "chat"
    src.write_text(json.dumps({**payload, "kind": bad_kind}))
    with pytest.raises(ValueError, match="Unverified installed runner"):
        worker_bridge.execute_batch_chunk_file(src, dst, verified=True, protected_node="m5")

    # Runtime drift during generation prevents publishing the output file.
    dst.unlink()
    src.write_text(json.dumps(payload))
    calls = {"n": 0}

    def drifting_rt(t=None):
        calls["n"] += 1
        return rt if calls["n"] == 1 else "drifted"

    monkeypatch.setattr(placement, "runtime_digest", drifting_rt)
    with pytest.raises(ValueError, match="Runner changed"):
        worker_bridge.execute_batch_chunk_file(src, dst, verified=True, protected_node="m5")
    assert not dst.exists()


def test_batch_manager_admit_placement_and_cache_eviction_across_models(tmp_path, monkeypatch):
    from fast_shared.batch_api import BatchManager

    token = tmp_path / "cache.token"
    token.touch(mode=0o600)
    token.write_text("b" * 64)
    auth = {"Authorization": "Bearer " + "b" * 64}

    targets = {
        t.model_id: worker_bridge.BatchChunkTarget(t.factory, t.options, profile=t.profile)
        for t in bt.BUILTIN_WORKER_TEMPLATES
    }
    cache_exec = worker_bridge.FastWorkerBatchExecutor(mode="fast-worker", cache_token_file=str(token))
    mgr = BatchManager(
        storage_dir=tmp_path / "cache-store",
        model_batch_targets=targets,
        fast_worker_executor=cache_exec,
    )
    try:
        for tmpl in bt.BUILTIN_WORKER_TEMPLATES:
            assert mgr.evict_batch_cache(tmpl.model_id, auth) is tmpl.supports_prefix_cache
    finally:
        mgr.close()

    # Approved placement admission pins single-model, multi-model, and embedding runtimes without raw names.
    monkeypatch.setattr(placement, "runtime_digest", lambda t=None: f"rt:{bt.resolve_template(t).model_id}")
    approved_exec = worker_bridge.FastWorkerBatchExecutor(
        mode="fast-worker",
        approved_node="m5",
        trust_coordinator=True,
        coordinator_url="https://coordinator.invalid",
        token_file=str(token),
    )
    chat_engines = {t.model_id: SimpleNamespace() for t in bt.BUILTIN_WORKER_TEMPLATES if "chat" in t.allowed_kinds}
    emb_engines = {t.model_id: SimpleNamespace() for t in bt.BUILTIN_WORKER_TEMPLATES if "embeddings" in t.allowed_kinds}
    mgr2 = BatchManager(
        storage_dir=tmp_path / "place-store",
        chat_engines=chat_engines,
        embedding_engines=emb_engines,
        model_batch_targets=targets,
        fast_worker_executor=approved_exec,
    )
    try:
        recorded: list[dict] = []
        monkeypatch.setattr(mgr2.journal, "create_batch", lambda *a, **kw: recorded.append(kw["options"]))
        now = int(time.time())

        # Single-model qwen3 batch -> compact single-runtime schema.
        mgr2._admit(
            SimpleNamespace(batch_id="b1", endpoint="/v1/chat/completions", metadata={}),
            now,
            [{"custom_id": "1", "body": {"model": "qwen3"}}],
            "file-1",
            {},
            {},
            {},
        )
        assert recorded[-1]["placement"] == {"node": "m5", "runtime": "rt:qwen3"}

        # Multi-model batch (gemma4 + qwen3) -> hashed factory keys, no raw model names in journal.
        mgr2._admit(
            SimpleNamespace(batch_id="b2", endpoint="/v1/chat/completions", metadata={}),
            now,
            [
                {"custom_id": "1", "body": {"model": "gemma4"}},
                {"custom_id": "2", "body": {"model": "qwen3"}},
            ],
            "file-2",
            {},
            {},
            {},
        )
        multi = recorded[-1]["placement"]
        assert all("gemma4" not in k and "qwen3" not in k and len(k) == 64 for k in multi["runtimes"])
        assert placement.placement_for_target(multi, bt.template_for_model("gemma4").factory) == {
            "node": "m5", "runtime": "rt:gemma4",
        }
        assert placement.placement_for_target(multi, bt.template_for_model("qwen3").factory) == {
            "node": "m5", "runtime": "rt:qwen3",
        }

        # Embeddings batch (bge-small) -> pins bge-small runtime digest.
        mgr2._admit(
            SimpleNamespace(batch_id="b3", endpoint="/v1/embeddings", metadata={}),
            now,
            [{"custom_id": "1", "body": {"model": "bge-small"}}],
            "file-3",
            {},
            {},
            {},
        )
        assert recorded[-1]["placement"] == {"node": "m5", "runtime": "rt:bge-small"}
    finally:
        mgr2.close()

