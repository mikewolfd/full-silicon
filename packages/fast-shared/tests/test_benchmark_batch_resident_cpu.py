"""Exercise the resident benchmark's evidence checks without opening Gemma."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_batch_resident

    return benchmark_batch_resident


def test_requires_balanced_identical_correct_trials(bench):
    trials = [dict(mode=mode, rows=4, correct=4, output_sha256="out", jobs=[dict(model_stamp="model")],
                   peak_bytes=7_000_000_000, correct_per_s=speed, cold_s=1)
              for mode, speed in zip(bench.ORDER, [1, 2, 3, 2])]
    comparison = bench.compare(trials)
    assert comparison["parity"] and comparison["gain"] == pytest.approx(2/3)
    assert comparison["fitting_gb"] == [[16, 24, 36, 48]] * 2
    assert comparison["paired_correct_per_s"]["n_paired"] == 2
    assert comparison["interactive_p95_s"] == [None, None]
    for index, trial in enumerate(trials):
        trial["jobs"][0]["interactive_s"] = 0.1 * index
    assert bench.compare(trials)["interactive_p95_s"] == pytest.approx([0.3, 0.2])
    with pytest.raises(ValueError):
        bench.compare(trials[:-1])
    with pytest.raises(ValueError):
        bench.compare(trials[::-1][1:] + trials[:1])
    for change in [dict(output_sha256="other"), dict(correct=3), dict(jobs=[dict(model_stamp="other")])]:
        result = bench.compare([*trials[:-1], {**trials[-1], **change}])
        assert not result["parity"] and result["gain"] is None


def test_capture_before_cleanup_and_verify_claim(bench, tmp_path):
    path = tmp_path / "output"
    result = dict(stats=dict(docs=1, prefix_reused_tokens=0),
                  items=[dict(text="42", prompt_tokens=3, completion_tokens=1, token_ids=[42], finish_reason="stop")],
                  _worker=dict(job_id="j", lease_token=1, verified_model_stamp="model"))
    path.write_text(json.dumps(result))
    resident = dict(pid=1234, reused=True, load_sec=0, generation_sec=0.5)
    receipt = dict(exit_code=0, attempt=1, node_id="lab", job_id="j", fencing_token=1,
                   peak_phys_footprint_mib=1000, swap_delta_mib=0, queue_wait_sec=0, duration_sec=1,
                   legacy_lock_path=str(tmp_path / "gpu.lock"), extra={"resident": resident})
    spec = SimpleNamespace(sync_mode="none", bundle_id=None, require=dict(node_id="lab"))
    job = SimpleNamespace(cmd=["--output", str(path)], state="succeeded", receipt=receipt, attempts=1,
                          lease_expires_at=None, node_id="lab", job_id="j", fencing_token=1, spec=spec)
    executor = SimpleNamespace(launch=lambda: SimpleNamespace(pid=1234))
    store = SimpleNamespace(get_job=lambda jid: job, complete_job=lambda jid, **kwargs: path.unlink())
    lab = SimpleNamespace(agent=SimpleNamespace(_executor=executor), store=store, node_id="lab", state=tmp_path)
    with bench.observe(lab) as (pids, outputs):
        executor.launch()
        store.complete_job("j", state="succeeded")
    assert not path.exists() and outputs["j"] == result
    details = {"cached_tokens": 0}
    rows = [dict(response=dict(body=dict(choices=[dict(message=dict(content="42"))],
                                         usage=dict(prompt_tokens_details=details, prompt_tokens=3,
                                                    completion_tokens=1, total_tokens=4))))]
    args = (lab, job, outputs["j"], rows, [(None, "42")], pids, True, 1)
    metrics, answers = bench.check_job(*args)
    assert metrics["pid"] == 1234 and answers == [("42", [42], "stop", True)]
    assert str(tmp_path) not in json.dumps(metrics)
    for source, key, value in [(outputs["j"]["items"][0], "prompt_tokens", 1), (details, "cached_tokens", 1), (resident, "pid", 7777),
                               (resident, "load_sec", 1), (receipt, "fencing_token", 2)]:
        original = source[key]
        source[key] = value
        with pytest.raises(AssertionError):
            bench.check_job(*args)
        source[key] = original
