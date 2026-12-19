"""Cross-job private prefix disk restores through the live CLI and private worker lab."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import secrets

import pytest

from fast_shared.hw_check import host_phys_memory_gib
from fast_worker.placement import list_pgid_pids
import test_batch_resident_hw as live

pytestmark = live.pytestmark

# Same long code prefix and known answer as benchmark_batch_groups.cache_probe.
_CODE = "".join(f"VALUE_{i} = {i}\n" for i in range(320))
_PROMPT = f"Python code:\n{_CODE}\nprint(6 * 7)\nWhat does this print? Answer only the number."
_BASE = [{"role": "user", "content": _PROMPT}]

_MODEL_CHAT_OPTIONS: dict[str, dict[bool, dict[str, object]]] = {
    "gemma4": {False: {}, True: {}},
    "qwen3": {
        False: {"enable_thinking": False},
        True: {"thinking": {"type": "disabled"}},
    },
    "gpt-oss": {
        False: {"reasoning_effort": "skip"},
        True: {"output_config": {"effort": "skip"}},
    },
    "qwen4": {
        False: {"enable_thinking": False},
        True: {"thinking": {"type": "disabled"}},
    },
}


_MODEL_MIN_HOST_GIB: dict[str, float] = {
    "gemma4": 0.0,
    "qwen3": 0.0,
    "gpt-oss": 20.0,
    "qwen4": 32.0,
}


def _submit(c, body, messages, headers, upload_headers):
    if messages:
        row = {"custom_id": "row-0", "params": body}
        batch = c.json("POST", "/v1/messages/batches", {"requests": [row]}, headers=headers)
        return batch["id"], batch["id"]

    endpoint = "/v1/chat/completions"
    row = {"custom_id": "row-0", "method": "POST", "url": endpoint, "body": body}
    source = {"purpose": "batch", "filename": "input.jsonl", "content": json.dumps(row) + "\n"}
    fid = c.json("POST", "/v1/files", source, headers=headers if upload_headers is None else upload_headers)["id"]
    batch = c.json("POST", "/v1/batches", {
        "input_file_id": fid, "endpoint": endpoint, "completion_window": "24h",
    }, headers=headers)
    return batch["id"], fid


@contextmanager
def _cache_lab(tmp_path, monkeypatch, model: str):
    min_gib = _MODEL_MIN_HOST_GIB.get(model, 0.0)
    if min_gib > 0.0 and host_phys_memory_gib() < min_gib:
        pytest.skip(f"{model} requires >= {min_gib:.0f} GiB unified memory")
    # Capture the real worker's result before gateway cleanup, as in the benchmark.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from benchmark_batch_resident import observe

    token = secrets.token_hex(32)
    path = tmp_path / "cache-token"
    path.touch(mode=0o600)
    path.write_text(token, encoding="ascii")
    auth = {"Authorization": f"Bearer {token}"}

    with live.local_agent(tmp_path) as lab, observe(lab) as (pids, outputs):
        def start():
            return live.gateway(tmp_path, lab, models=model, resident=False, width=1,
                                extra=("--batch-cache-token-file", str(path)))

        def run(c, *, hit=False, turns=_BASE, expected="42", messages=False, headers=auth,
                upload_headers=None, **options):
            before = len(pids)
            model_opts = _MODEL_CHAT_OPTIONS[model][bool(messages)]
            body = {**live.CHAT, "model": model, "messages": turns, **model_opts, **options}
            bid, source = _submit(c, body, messages, headers, upload_headers)
            row, = live.results(c, bid, messages)
            job, = live.jobs(lab, bid, model=model)
            assert job.state == "succeeded" and job.attempts == 1
            assert "resident" not in job.receipt["extra"]
            assert len(set(pids)) == len(pids) == before + 1
            assert not list_pgid_pids(pids[-1])
            result = outputs.pop(job.job_id)
            assert result["_worker"]["lease_token"] == job.fencing_token > 0
            item, = result["items"]
            stats = result["stats"]
            assert stats["docs"] == 1
            if messages:
                reply = row["result"]["message"]
                text = reply["content"][0]["text"]
                usage = reply["usage"]
                cached = usage["cache_read_input_tokens"]
                total = usage["input_tokens"] + usage["cache_creation_input_tokens"] + cached
            else:
                reply = row["response"]["body"]
                text = reply["choices"][0]["message"]["content"]
                usage = reply["usage"]
                cached = usage["prompt_tokens_details"]["cached_tokens"]
                total = usage["prompt_tokens"]
            assert text.strip() == item["text"].strip() == expected and item["token_ids"]
            assert total == item["prompt_tokens"] > 2048
            bypass = headers != auth or upload_headers == {} or options.get("store") is False
            assert ("prefix_disk_restored_tokens" in stats) == (not bypass)
            assert cached == stats["prefix_reused_tokens"] == stats.get("prefix_disk_restored_tokens", 0)
            disk_hits = stats.get("prefix_disk", {}).get("disk_hits", 0)
            if hit:
                assert 2048 <= cached <= total and disk_hits > 0
            else:
                assert cached == disk_hits == 0
            return item["token_ids"], source

        yield start, run, auth


@pytest.mark.parametrize("model", ["gemma4", "qwen3", "gpt-oss", "qwen4"])
def test_disk_prefix_survives_restart_and_recomputes_changed_input(tmp_path, monkeypatch, model):
    with _cache_lab(tmp_path, monkeypatch, model) as (start, run, auth):
        with start() as c:
            cold, _ = run(c)
        with start() as c:
            repeated, _ = run(c, hit=True)
            assert repeated == cold
            edited = [{"role": "user", "content": _PROMPT.replace("6 * 7", "5 * 7")}]
            continuation = [*_BASE, {"role": "assistant", "content": "42"},
                            {"role": "user", "content": "What does print(8 * 8) print? Answer only the number."}]
            for turns, expected in ((edited, "35"), (continuation, "64")):
                reference, _ = run(c, turns=turns, expected=expected, store=False)
                restored, _ = run(c, turns=turns, expected=expected, hit=True)
                assert restored == reference
            run(c, turns=[{"role": "user", "content": _PROMPT.replace("VALUE_0", "FIRST")}])
            c.json("POST", "/v1/cache/evict", {"model": model, "clear_disk": True}, headers=auth)
            evicted, _ = run(c)
            assert evicted == cold


@pytest.mark.parametrize("model", ["gemma4", "qwen3", "gpt-oss", "qwen4"])
@pytest.mark.parametrize("messages", [False, True], ids=["openai", "messages"])
def test_disk_prefix_requires_opt_in_and_forgets_deleted_sources(tmp_path, monkeypatch, model, messages):
    with _cache_lab(tmp_path, monkeypatch, model) as (start, run, auth):
        with start() as c:
            # Bypasses before the primer must not populate the cache.
            blocked = {"Cache-Control": "no-store", **auth}
            run(c, messages=messages, headers=blocked)
            if not messages:
                run(c, upload_headers={})
            cold, source = run(c, messages=messages)
            # The same prompt must stay private once a valid entry exists.
            run(c, messages=messages, headers={}, upload_headers=auth)
            run(c, messages=messages, headers={"Authorization": f"Bearer {secrets.token_hex(32)}"})
            run(c, messages=messages, headers=blocked)
            warm, _ = run(c, messages=messages, hit=True)
            assert warm == cold
            route = live.MESSAGES if messages else "/v1/files/{id}"
            c.json("DELETE", route, id=source, headers=auth)
            after, _ = run(c, messages=messages)
            assert after == cold
