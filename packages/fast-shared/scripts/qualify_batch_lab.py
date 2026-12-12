"""Check a synthetic grouped Gemma workload on two independent fast-worker nodes.

Run outside a reservation. Only bundled package sources and the fixed test vector
travel. No gateway traffic, tokens, weights, or user files enter the bundle.
This tests the execution substrate. It cannot certify durable remote recovery.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).relative_to(ROOT)
PACKAGES = ("fast-shared", "fast-gemma4", "fast-worker")
ARTIFACT = "batch-proof.json"
REPEATS = 4


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint():
    paths = [ROOT / SCRIPT]
    for pkg in PACKAGES:
        paths.extend(sorted((ROOT / "packages" / pkg / "src").rglob("*.py")))
    return digest(json.dumps([(str(p.relative_to(ROOT)), digest(p.read_bytes())) for p in paths]).encode())


def verify(condition, message):
    if not condition:
        raise RuntimeError(message)


def identity():
    import fast_gemma4
    from fast_gemma4.paths import resolve_paths
    import fast_shared.worker_bridge as bridge
    import fast_worker

    for module in (fast_gemma4, bridge, fast_worker):
        verify(Path(module.__file__).resolve().is_relative_to(ROOT), "wrong import source")
    paths = resolve_paths()
    model = paths.resolve_model_dir(local_files_only=True)
    files = [model / "config.json", paths.resolve_tokenizer_json(model)]
    files.extend(sorted(model.glob("*.safetensors")))
    verify(len(files) > 2, "weights unavailable")
    files.extend(p for p in (model / "tokenizer_config.json", model / "chat_template.jinja") if p.is_file())
    assets = {}
    for p in files:
        with p.open("rb") as f:
            assets[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(code=fingerprint(), assets=assets, python=platform.python_version(),
                platform=platform.machine(), mlx=metadata.version("mlx"), metal=metadata.version("mlx-metal"), tokenizer=metadata.version("tokenizers"),
                fenced=bool(os.getenv("FAST_WORKER_FENCING_TOKEN")), runner=hasattr(bridge, "split_chunks"))


def execute():
    from fast_shared.worker_bridge import execute_batch_chunk_file

    # The worker resolves the checkpoint in its own filesystem.
    code = "".join(f"VALUE_{i} = {i}\n" for i in range(320))
    prompt = f"Python code:\n{code}\nprint(6 * 7)\nWhat does this print? Answer only the number."
    payload = dict(kind="chat", factory="fast_gemma4.engine:FastGemma4Engine",
                   factory_kwargs=dict(warmup=False, local_files_only=True),
                   gen_kwargs=dict(temperature=0, max_tokens=16, enable_thinking=False, mode="gpu"),
                   prompts=[[dict(role="user", content=prompt)] for _ in range(4)],
                   chunk_sizes=[1, 1, 1, 1])
    with tempfile.TemporaryDirectory() as temp:
        source, result = Path(temp) / "input.json", Path(temp) / "output.json"
        source.write_text(json.dumps(payload))
        start = time.time()
        answers, cached = [], []
        # Sustain real model work long enough to account for agent polling delays.
        for _ in range(REPEATS):
            result.unlink(missing_ok=True)
            execute_batch_chunk_file(source, result, grouped=True)
            output = json.loads(result.read_bytes())
            verify(len(output["chunk_stats"]) == len(output["items"]) == 4, "wrong grouped output")
            answers.extend(row["text"].strip() for row in output["items"])
            cached.extend(row["cache_read_input_tokens"] for row in output["items"])
        end = time.time()
    verify(answers == ["42"] * (4 * REPEATS), "wrong grouped output")
    return dict(start=start, end=end, answers=answers, cached=cached)


def child(expected_node, expected_identity):
    from fast_shared.bench import check_uma_headroom

    node = digest(os.environ["FAST_WORKER_NODE_ID"].encode())
    verify(node == expected_node, "node mismatch")
    env = identity()
    proof = dict(node=node, job_id=os.environ["FAST_WORKER_JOB_ID"], runtime=env)
    if expected_identity:
        verify(digest(json.dumps(env, sort_keys=True).encode()) == expected_identity, "runtime drift")
        verify(check_uma_headroom(6.0) is not None, "memory headroom unknown")
        proof["execution"] = execute()
    Path(ARTIFACT).write_text(json.dumps(proof))


def validate_runtime(runtime, code):
    for env in runtime:
        verify(env["code"] == code and env["runner"] and env["platform"] == "arm64", "incompatible runner")
    for key in ("assets", "mlx", "metal", "tokenizer"):
        verify(runtime[0][key] == runtime[1][key], f"mismatched {key}")


def validate_pair(proofs):
    verify(len(proofs) == 2 and len({p["node"] for p in proofs}) == len({p["job_id"] for p in proofs}) == 2,
           "two nodes required")
    starts, ends = [], []
    for p in proofs:
        receipt, execution = p["receipt"], p["execution"]
        verify(receipt["swap_delta_mib"] is not None and receipt["swap_delta_mib"] <= 0,
               "swap growth or missing measurement")
        verify(execution["answers"] == ["42"] * (4 * REPEATS), "wrong result")
        verify(receipt["started_at"] <= execution["start"] < execution["end"] <= receipt["finished_at"],
               "invalid execution interval")
        # Agent clocks may disagree. A lease on the coordinator encloses the
        # agent receipt. Use the latest possible start and earliest possible
        # end across all clock offsets consistent with those two intervals.
        verify(p["finished_at"] - p["started_at"] >= receipt["finished_at"] - receipt["started_at"],
               "invalid lease interval")
        starts.append(p["finished_at"] - (receipt["finished_at"] - execution["start"]))
        ends.append(p["started_at"] + (execution["end"] - receipt["started_at"]))
    seconds = min(ends) - max(starts)
    verify(seconds > 0, "no overlapping execution")
    return seconds


def cleanup(client, jobs, terminal, timeout=30):
    pending = set(jobs)
    deadline = time.monotonic() + timeout
    while pending:
        for jid in list(pending):
            try:
                state = client.get_job(jid).state
                if state in terminal:
                    if state != "lease_lost":
                        pending.remove(jid)
                else:
                    client.cancel_job(jid, reason="batch_qualification_cleanup")
            except Exception:
                # One unavailable job must not prevent cancellation of its peer.
                continue
        if time.monotonic() >= deadline:
            break
        if pending:
            time.sleep(0.5)
    return sorted(pending)


def run_pair(client, nodes, bundle, tag, report, out, runtime=None):
    from fast_worker.client import read_daemon_info, resolve_state_dir
    from fast_worker.models import JobSpec, TERMINAL_JOB_STATES
    from fast_worker.sync import syncer_for_mode

    info = read_daemon_info(resolve_state_dir()) or {}
    local = info.get("node_id") if info.get("instance_id") == client.health().get("instance_id") else None
    jobs = {}
    proofs = []
    try:
        for index, node in enumerate(nodes):
            hashed = digest(node.encode())
            cmd = [sys.executable if node == local else ".venv/bin/python", str(SCRIPT), "--child", hashed]
            if runtime:
                cmd.extend(["--expected", digest(json.dumps(runtime[index], sort_keys=True).encode())])
            spec = JobSpec.from_profile(
                "gpu" if runtime else "cpu", cmd, require={"node_id": node}, mem_gb=6 if runtime else 1,
                label=tag + ("-model" if runtime else "-probe"), tags=[tag], retries=0, preemptible=False,
                retry_on_lease_loss=False, rerun_on_contention=0, sync_mode="bundle", bundle_id=bundle,
                artifacts=[ARTIFACT], artifact_sync_mode="http", timeout_sec=180, est_sec=30,
            )
            try:
                job = client.submit_job(spec)
            except Exception:
                # A lost response can hide an accepted submission. Recover by
                # this run's unique tag and phase, never by a common label.
                report["uncertain_submission"] = spec.label
                matches = client.list_jobs(tag=tag, include_terminal=True)
                for match in matches:
                    if match.spec.label == spec.label and tag in match.spec.tags and match.job_id not in jobs:
                        jobs[match.job_id] = node
                        report["submitted"].append(match.job_id)
                        report.pop("uncertain_submission", None)
                raise
            jobs[job.job_id] = node
            report["submitted"].append(job.job_id)
            out.write_text(json.dumps(report, indent=2) + "\n")
            print(spec.label, job.job_id, flush=True)
        until = time.monotonic() + 420
        for jid, node in jobs.items():
            while (j := client.get_job(jid)).state not in TERMINAL_JOB_STATES:
                verify(time.monotonic() < until, "worker timeout")
                time.sleep(0.25)
            verify(j.state == "succeeded" and j.node_id == node and j.attempts == 1, f"{jid} ended {j.state}")
            r = j.receipt
            verify(r and r["job_id"] == jid and r["node_id"] == node and r["attempt"] == 1
                   and r["exit_code"] == 0 and r["fencing_token"] == j.fencing_token, "receipt mismatch")
            with tempfile.TemporaryDirectory() as work:
                syncer_for_mode("bundle").download_artifacts(j, Path(work), client)
                proof = json.loads((Path(work) / ARTIFACT).read_bytes())
            verify(proof["node"] == digest(node.encode()) and proof["job_id"] == jid, "artifact mismatch")
            proof.update(started_at=j.started_at, finished_at=j.finished_at)
            proof["receipt"] = {k: r[k] for k in ("attempt", "started_at", "finished_at", "queue_wait_sec",
                                                   "peak_phys_footprint_mib", "swap_delta_mib", "exit_code")}
            proofs.append(proof)
        return proofs
    finally:
        uncertain = cleanup(client, jobs, TERMINAL_JOB_STATES)
        report["unconfirmed"].extend(uncertain)
        if uncertain and sys.exc_info()[0] is None:
            raise RuntimeError("worker teardown unconfirmed")


def qualify(out, chips):
    from fast_worker.client import connect_or_autostart
    from fast_worker.sync import pack_bundle

    client = connect_or_autostart(auto_start=False)
    verify(client and client.health().get("authenticated"), "authenticated coordinator required")
    available = client.list_nodes()
    nodes = []
    for chip in chips:
        candidates = [n.node_id for n in available if n.status == "online" and n.caps.chip_family == chip]
        verify(len(candidates) == 1, f"expected one available {chip}")
        nodes.append(candidates[0])
    verify(len(set(nodes)) == 2, "select two different chips")
    archive, sha = pack_bundle(ROOT, include_globs=[str(SCRIPT), *(f"packages/{pkg}/src/*.py" for pkg in PACKAGES)])
    bundle = client.upload_bundle(archive, sha256=sha)["bundle_id"]
    verify(bundle == sha, "bundle mismatch")
    report = dict(chips=chips, bundle=sha, submitted=[], unconfirmed=[], durable_portable_qualified=False, status="incomplete")
    try:
        tag = "batch-lab-" + uuid.uuid4().hex[:12]
        report["tag"] = tag
        out.write_text(json.dumps(report, indent=2) + "\n")
        report["preflight"] = run_pair(client, nodes, bundle, tag, report, out)
        runtime = [p["runtime"] for p in report["preflight"]]
        validate_runtime(runtime, fingerprint())
        report["runs"] = run_pair(client, nodes, bundle, tag, report, out, runtime)
        report["overlap_seconds"] = validate_pair(report["runs"])
        report["status"] = "synthetic_pair_passed"
        print(report["status"], report["overlap_seconds"])
    finally:
        out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child")
    parser.add_argument("--expected")
    parser.add_argument("--chips", nargs=2, default=["M4 Pro", "M5"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.child:
        child(args.child, args.expected)
    elif args.out:
        qualify(args.out, args.chips)
    else:
        parser.error("--out required")
