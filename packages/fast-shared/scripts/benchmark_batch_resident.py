"""Compare four successive live Gemma batches under one fast-worker bench reservation.

Each ABBA arm starts an isolated scheduler and CLI. A launches one worker per
batch and B reuses the same verified model. No shared scheduler is modified.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

from fast_shared.bench import check_uma_headroom, is_gpu_lock_inherited, read_process_rusage_v6
from fast_shared.outcome_eval.metrics import compute_paired_se
from fast_worker.models import JobSpec
from fast_worker.placement import list_pgid_pids
import benchmark_batch_groups as groups

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[1] / "tests"))
import test_batch_resident_hw as live  # noqa: E402

ORDER = ["fresh", "resident", "resident", "fresh"]


@contextmanager
def observe(lab):
    """Read real executor PIDs and the result file before the gateway removes it."""
    pids, outputs = [], {}
    launch = lab.agent._executor.launch
    complete = lab.store.complete_job

    def started(*args, **kwargs):
        handle = launch(*args, **kwargs)
        pids.append(handle.pid)
        return handle

    def finished(job_id, *args, **kwargs):
        if kwargs.get("state") == "succeeded":
            cmd = lab.store.get_job(job_id).cmd
            outputs[job_id] = json.loads(Path(cmd[cmd.index("--output") + 1]).read_bytes())
        return complete(job_id, *args, **kwargs)

    with patch.object(lab.agent._executor, "launch", started), patch.object(lab.store, "complete_job", finished):
        yield pids, outputs


def check_job(lab, job, result, rows, chunk, pids, resident, index):
    receipt = job.receipt
    assert job.state == "succeeded" and job.attempts == receipt["attempt"] == 1
    assert receipt["exit_code"] == 0 and job.lease_expires_at is None
    assert job.spec.sync_mode == "none" and not job.spec.bundle_id
    assert receipt["node_id"] == job.spec.require["node_id"] == lab.node_id
    assert receipt["job_id"] == job.job_id == result["_worker"]["job_id"]
    assert receipt["fencing_token"] == job.fencing_token == result["_worker"]["lease_token"] > 0
    assert receipt["peak_phys_footprint_mib"] > 0 and receipt["swap_delta_mib"] is not None
    assert len(pids) == len(set(pids)) == (1 if resident else index + 1)
    info = {}
    if resident:
        info = live.resident_info(lab, job)
        assert info["pid"] == pids[-1] and info["reused"] == (index > 0)
        assert info["generation_sec"] > 0
        assert info["load_sec"] == 0 if index else info["load_sec"] > 0
    else:
        assert "resident" not in receipt["extra"] and not list_pgid_pids(pids[-1])
    stats = result["stats"]
    assert stats["docs"] == len(chunk) and stats["prefix_reused_tokens"] == 0
    answers = []
    for row, item, (_, expected) in zip(rows, result["items"], chunk, strict=True):
        text = live._answer(row, False)
        assert text == item["text"].strip() and item["token_ids"]
        answers.append((item["text"], item["token_ids"], item["finish_reason"], text == expected))
    metrics = {k: receipt[k] for k in ("job_id", "fencing_token", "queue_wait_sec", "duration_sec",
                                       "peak_phys_footprint_mib", "swap_delta_mib")}
    metrics.update({k: stats.get(k) for k in ("docs", "waves", "mode_used", "rolling", "prefill_sec",
                                              "decode_sec", "completion_tokens", "prefix_reused_tokens")})
    return dict(metrics, pid=pids[-1], load_sec=info.get("load_sec"), generation_sec=info.get("generation_sec"),
                model_stamp=result["_worker"]["verified_model_stamp"]), answers


def handoff(lab, last_pid):
    # Verify that a competing express claim can take the same private GPU lock.
    spec = JobSpec.from_profile("express", [sys.executable, "-c", "pass"], sync_mode="none",
                                require={"node_id": lab.node_id})
    start = perf_counter()
    job = live.scheduled._terminal(lab.worker, lab.worker.submit_job(spec).job_id)
    assert job.state == "succeeded" and Path(job.receipt["legacy_lock_path"]) == lab.state / "gpu.lock"
    assert not list_pgid_pids(last_pid)
    return dict(queue_s=job.receipt["queue_wait_sec"], through_completion_s=perf_counter() - start)


def trial(width, chunks, mode, probe):
    resident = mode == "resident"
    available = check_uma_headroom(6.0, label="Gemma resident worker")
    if available is None:
        raise RuntimeError("Missing available memory measurement")
    before = groups._swap_mib()
    jobs, answers = [], []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        started = perf_counter()
        with live.local_agent(root) as lab, live.gateway(root, lab, width=width, resident=resident) as c:
            startup = perf_counter() - started
            with observe(lab) as (pids, outputs):
                for index, chunk in enumerate(chunks):
                    bodies = [dict(live.CHAT, messages=prompt) for prompt, _ in chunk]
                    start = perf_counter()
                    bid = live.submit(c, False, bodies)
                    rows = live.results(c, bid, False)
                    latency = perf_counter() - start
                    job, = live.jobs(lab, bid)
                    record, batch = check_job(lab, job, outputs.pop(job.job_id), rows, chunk, pids, resident, index)
                    jobs.append(dict(record, latency_s=latency))
                    answers.extend(batch)
            assert not outputs and len({j["job_id"] for j in jobs}) == len(chunks)
            assert len({j["model_stamp"] for j in jobs}) == 1
            gateway_peak = read_process_rusage_v6(c.pid)["lifetime_max_phys_footprint_bytes"]
            assert gateway_peak > 0
            competing = handoff(lab, pids[-1]) if probe else None
            closing = perf_counter()
        teardown = perf_counter() - closing
        assert not any(list_pgid_pids(pid) for pid in pids)
    worker_peak = max(j["peak_phys_footprint_mib"] for j in jobs) * (1 << 20)
    peak = int(groups._peak_bytes() + gateway_peak + worker_peak)
    swap = groups._swap_mib() - before
    elapsed = sum(j["latency_s"] for j in jobs)
    correct = sum(row[-1] for row in answers)
    return dict(mode=mode, jobs=jobs, loads=len(pids), startup_s=startup, teardown_s=teardown,
                cold_s=jobs[0]["latency_s"], followup_s=statistics.median(j["latency_s"] for j in jobs[1:]),
                elapsed_s=elapsed, correct_per_s=correct / elapsed,
                lifecycle_correct_per_s=correct / (startup + elapsed + teardown), handoff=competing,
                available_gib=available, peak_bytes=peak, swap_delta_mib=swap,
                rows=len(answers), correct=correct, output_sha256=groups._digest(answers))


def compare(trials):
    if not trials or [t["mode"] for t in trials] != ORDER * (len(trials) // 4):
        raise ValueError("Need complete ABBA blocks")
    a, b = ([t for t in trials if t["mode"] == arm] for arm in ORDER[:2])
    rates = [[t["correct_per_s"] for t in arm] for arm in (a, b)]
    gain = statistics.mean(rates[1]) / statistics.mean(rates[0]) - 1 if any(rates[0]) else None
    peaks = [max(t["peak_bytes"] for t in arm) for arm in (a, b)]
    fits = [[gb for gb in groups.BUCKETS if peak <= gb * 780_000_000] for peak in peaks]
    parity = all(t["correct"] == t["rows"] > 0 and t["output_sha256"] == a[0]["output_sha256"]
                 and t["jobs"][0]["model_stamp"] == a[0]["jobs"][0]["model_stamp"] for t in trials)
    return dict(parity=parity, gain=gain if parity else None, paired_correct_per_s=compute_paired_se(*rates),
                peak_bytes=peaks, fitting_gb=fits, median_cold_s=[statistics.median(t["cold_s"] for t in arm)
                                                              for arm in (a, b)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=int, choices=groups.WIDTHS, default=groups.WIDTHS)
    parser.add_argument("--workloads", nargs="+", choices=("uniform", "mixed"), default=["uniform", "mixed"])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--handoff", action="store_true", help="Measure a separate express-job handoff after each arm")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or not __debug__ or not os.getenv("FAST_WORKER_JOB_ID") or not is_gpu_lock_inherited():
        parser.error("Use a fast-worker bench reservation, assertions enabled, and at least one ABBA block")
    from fast_gemma4.paths import resolve_paths

    paths = resolve_paths()
    model = paths.resolve_model_dir(local_files_only=True)
    env = groups.manifest(model, paths.resolve_tokenizer_json(model))
    env.update(harness_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
               generation={k: live.CHAT[k] for k in ("temperature", "max_tokens", "model")})
    limit = env["host_bytes"] * 78 // 100
    if env["safe_wired_limit_bytes"] is not None:
        limit = min(limit, env["safe_wired_limit_bytes"])
    report = dict(environment=env, memory_limit_bytes=limit, cases=[], complete=False, valid=False,
                  scope="Four independent OpenAI batches. Rates use upload through results, excluding proof reads. "
                        "Lifecycle adds startup and shutdown. Optional express job measures lock handoff only.",
                  width="Requested chunk width. Job docs are observed engine inputs. Active decode width unavailable.",
                  memory="Estimate sums driver and CLI lifetime peaks and largest sampled worker process group. "
                         "Comparison arrays use fresh then resident. Fitting buckets use 78% of decimal GB.")

    def save():
        stage = args.out.with_name(args.out.name + ".partial")
        stage.write_text(json.dumps(report, allow_nan=False))
        stage.replace(args.out)

    save()
    for width in args.widths:
        for workload in args.workloads:
            chunks = groups.workload(width, mixed=workload == "mixed")
            case = dict(width=width, workload=workload, inputs_sha256=groups._digest(chunks), trials=[])
            report["cases"].append(case)
            for mode in ORDER * args.rounds:
                arm = trial(width, chunks, mode, args.handoff)
                case["trials"].append(arm)
                save()
                if arm["peak_bytes"] > limit or max(arm["swap_delta_mib"], *(j["swap_delta_mib"]
                                                                           for j in arm["jobs"])) > 0:
                    raise SystemExit("Memory limit exceeded or swap grew")
            case["comparison"] = compare(case["trials"])
            save()
            print(json.dumps(dict(width=width, workload=workload, **case["comparison"])), flush=True)
            if not case["comparison"]["parity"]:
                raise SystemExit("Accuracy, exact output or model identity mismatch")
    report["complete"] = report["valid"] = True
    save()


if __name__ == "__main__":
    main()
