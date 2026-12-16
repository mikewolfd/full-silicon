"""Bounded worker groups using the real JSON runner and deterministic engines."""

import argparse
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_shared import batch_group, worker_bridge
from fast_shared.batch_group import can_group
from fast_shared.worker_bridge import FastWorkerBatchExecutor, execute_batch_chunk_file


@pytest.fixture
def runner(tmp_path, monkeypatch):
    source, output = tmp_path / "input.json", tmp_path / "output.json"
    engine = Mock()
    factory = Mock(return_value=engine)
    monkeypatch.setattr(worker_bridge, "_import_factory", lambda spec: factory)

    def run(kind="chat", sizes=None, **payload):
        if sizes is not None:
            payload["chunk_sizes"] = sizes
        source.write_text(json.dumps(dict(payload, kind=kind, factory="example:engine")))
        assert execute_batch_chunk_file(source, output, grouped=sizes is not None) == 0
        return json.loads(output.read_bytes())

    return SimpleNamespace(**locals())


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("count", [1, 2, 4])
def test_warm_group_preserves_width_order_and_cache_scope(runner, width, count):
    r = runner
    prompts = [str(i) for i in range(width * count)]

    def generate(rows, **kwargs):
        assert kwargs == {"max_tokens": 8, "use_cache": False}
        return SimpleNamespace(items=[SimpleNamespace(text=p) for p in rows],
                               stats={"cached_tokens": int(rows[0]), "prefix_written_tokens": 2})

    r.engine.generate_batch.side_effect = generate
    result = r.run("completions", [width] * count if count > 1 else None, prompts=prompts,
                   gen_kwargs={"max_tokens": 8, "use_cache": False})
    assert [it["text"] for it in result["items"]] == prompts
    assert [len(call.args[0]) for call in r.engine.generate_batch.call_args_list] == [width] * count
    if count == 1:
        assert "chunk_stats" not in result and result["stats"]["cached_tokens"] == 0
    else:
        assert result["stats"] == {}
        assert [item["cached_tokens"] for item in result["chunk_stats"]] == list(range(0, len(prompts), width))
        for i, item in enumerate(result["items"]):
            assert item["cache_read_input_tokens"] == (i if width == 1 else None)
            assert item["cache_creation_input_tokens"] == (2 if width == 1 else None)
    r.factory.assert_called_once_with()
    r.engine.close.assert_called_once_with()


def test_group_preserves_item_counters_and_injects_tools_once(runner):
    r = runner

    def generate(rows):
        assert rows[0][0]["content"].count("Available tools") == 1
        return SimpleNamespace(items=[SimpleNamespace(text="ok", cached_tokens=0)], stats={"cached_tokens": 10})

    r.engine.generate_batch.side_effect = generate
    result = r.run(sizes=[1, 1], prompts=[[{"role": "user", "content": "Hello"}]] * 2,
                   gen_kwargs={"tools": [{"name": "example"}]})
    assert [item["cache_read_input_tokens"] for item in result["items"]] == [0, 0]


def test_embedding_group_reindexes_vectors_and_retains_usage(runner):
    r = runner

    def embed(req, **kwargs):
        assert req["encoding_format"] == "base64"
        values = req["input"]
        return 200, {"model": "test", "data": [{"index": i, "embedding": v} for i, v in enumerate(values)],
                     "usage": {"prompt_tokens": len(values), "total_tokens": len(values)}}

    r.engine.embed_request.side_effect = embed
    values = ["abc", "def", "ghi"]
    result = r.run("embeddings", [2, 1], embed_req={"input": values, "encoding_format": "base64"})
    assert [row["embedding"] for row in result["payload"]["data"]] == values
    assert [row["index"] for row in result["payload"]["data"]] == [0, 1, 2]
    assert result["payload"]["usage"] == {"prompt_tokens": 3, "total_tokens": 3}
    assert [entry["prompt_tokens"] for entry in result["chunk_usage"]] == [2, 1]
    r.factory.assert_called_once_with()
    r.engine.close.assert_called_once_with()


@pytest.mark.parametrize("sizes", [[], [2], [0, 2], [True, 1], [1.0, 1], [1, 2], [1] * 5, "11"])
def test_invalid_sizes_are_rejected_before_loading(runner, sizes):
    with pytest.raises(ValueError, match="Invalid or oversized"):
        runner.run(sizes=sizes, prompts=["a", "b"])
    runner.factory.assert_not_called()
    assert not runner.output.exists()


def test_group_limits_cover_bytes_decode_tokens_and_peak_width():
    rows = ["a", "b"]
    assert not can_group("chat", rows, [1, 1], {"max_tokens": 32768, "reasoning_budget": 1})
    assert not can_group("chat", rows, [1, 1], {"max_tokens": -1})
    assert not can_group("chat", ["a"] * 34, [33, 1], {})
    assert not can_group("embeddings", ["a"] * 1026, [1025, 1], {})
    assert not can_group("chat", ["é" * 524288, "b"], [1, 1], {})
    assert not can_group("completions", rows, [1, 1], {"tools": ["a" * 524288]})
    assert can_group("embeddings", ["a"] * 4096, [1024] * 4, {})


@pytest.mark.parametrize("scenario", ["late_error", "shape", "deadline", "output_limit"])
def test_unfinished_group_has_no_artifact(runner, monkeypatch, scenario):
    r = runner
    clock = SimpleNamespace(time=lambda: 1)
    monkeypatch.setattr(batch_group, "time", clock)
    monkeypatch.setattr(worker_bridge, "time", clock)
    monkeypatch.setattr(worker_bridge, "child_identity", lambda *args: {"deadline": 10})

    def generate(rows):
        if scenario == "deadline":
            clock.time = lambda: 10
        elif scenario == "output_limit":
            monkeypatch.setattr(batch_group, "_MAX_RESULT_BYTES", 8)
        elif rows == ["b"]:
            if scenario == "late_error":
                raise RuntimeError("second invocation failed")
            return SimpleNamespace(items=[])
        return SimpleNamespace(items=[SimpleNamespace(text="ok")])

    r.engine.generate_batch.side_effect = generate
    with pytest.raises({"late_error": RuntimeError, "deadline": TimeoutError}.get(scenario, ValueError)):
        r.run(sizes=[1, 1], prompts=["a", "b"])
    assert r.engine.generate_batch.call_count == (1 if scenario in ("deadline", "output_limit") else 2)
    r.engine.close.assert_called_once_with()
    assert not r.output.exists()


def test_group_cannot_be_uploaded_to_unknown_remote():
    with pytest.raises(RuntimeError, match="local worker"):
        FastWorkerBatchExecutor._build_chunk_bundle_bytes({"chunk_sizes": [1, 1]})


def test_expiry_during_last_call_removes_temporary_output(runner, monkeypatch):
    r = runner
    clock = SimpleNamespace(time=lambda: 1)
    monkeypatch.setattr(batch_group, "time", clock)
    monkeypatch.setattr(worker_bridge, "time", clock)
    monkeypatch.setattr(worker_bridge, "child_identity", lambda *args: {"deadline": 10})

    def generate(rows):
        if rows == ["b"]:
            clock.time = lambda: 10
        return SimpleNamespace(items=[SimpleNamespace(text="ok")])

    r.engine.generate_batch.side_effect = generate
    with pytest.raises(TimeoutError):
        r.run(sizes=[1, 1], prompts=["a", "b"])
    r.engine.close.assert_called_once_with()
    assert list(r.tmp_path.iterdir()) == [r.source]


def test_embedding_rejection_does_not_publish_prior_vectors(runner):
    r = runner
    error = {"error": {"message": "invalid dimensions"}}
    r.engine.embed_request.side_effect = [
        (200, {"data": [{"embedding": "a"}], "usage": {"prompt_tokens": 1, "total_tokens": 1}}),
        (400, error),
    ]
    result = r.run("embeddings", [1, 1, 1], embed_req={"input": ["a", "b", "c"]})
    assert result == {"kind": "embeddings", "status": 400, "payload": error}
    assert r.engine.embed_request.call_count == 2
    r.engine.close.assert_called_once_with()


@pytest.mark.parametrize("key", ["fim_suffix", "system_prompt", "tools"])
def test_count_shared_fields_per_prompt(key):
    rows = ["a", "b"]
    assert can_group("completions", rows, [1, 1], {key: "x" * (500 * 1024)})
    assert not can_group("completions", rows, [1, 1], {key: "x" * (600 * 1024)})


@pytest.mark.parametrize("flag", ["--run-batch-chunk", "--run-batch-group"])
def test_runner_rejects_mode_mismatch_before_model_load(runner, flag):
    payload = {"kind": "chat", "prompts": ["a", "b"]}
    if flag == "--run-batch-chunk":
        payload["chunk_sizes"] = [1, 1]
    runner.source.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="mode does not match"):
        worker_bridge.main([flag, "--input", str(runner.source), "--output", str(runner.output)])
    runner.factory.assert_not_called()
    assert not runner.output.exists()


def test_group_command_rejected_by_legacy_cli_and_split_by_new_cli(runner, monkeypatch):
    client = Mock(base_url="http://localhost")
    executor = FastWorkerBatchExecutor(client_override=client)
    monkeypatch.setattr(executor, "_pin_local_node", lambda *_: True)
    runner.engine.generate_batch.side_effect = lambda rows: SimpleNamespace(
        items=[SimpleNamespace(text=p) for p in rows]
    )

    def submit(spec):
        args = spec.cmd[3:]
        # Reproduce the legacy child parser. It must fail before reading the inputs.
        legacy = argparse.ArgumentParser()
        legacy.add_argument("--run-batch-chunk", action="store_true", required=True)
        legacy.add_argument("--input", required=True)
        legacy.add_argument("--output", required=True)
        with pytest.raises(SystemExit) as exc:
            legacy.parse_args(args)
        assert exc.value.code == 2
        assert worker_bridge.main(args) == 0
        return SimpleNamespace(job_id="test")

    client.submit_job.side_effect = submit
    client.get_job.return_value = SimpleNamespace(state="succeeded")
    result = executor.run_chunk(
        batch_id="b", model_id="m", target=worker_bridge.BatchChunkTarget("example:engine", {}, profile="cpu"),
        chunk_payload={"kind": "completions", "factory": "example:engine", "prompts": ["a", "b"], "chunk_sizes": [1, 1]},
        work_dir=runner.tmp_path, cancel_event=threading.Event(),
    )
    assert [item["text"] for item in result["items"]] == ["a", "b"]
    assert [call.args[0] for call in runner.engine.generate_batch.call_args_list] == [["a"], ["b"]]
    runner.factory.assert_called_once_with()
    runner.engine.close.assert_called_once_with()
