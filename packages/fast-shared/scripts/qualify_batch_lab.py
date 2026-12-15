"""Check a synthetic grouped Gemma workload on two independent fast-worker nodes.

Use --plan to inspect the installed local runner and scheduler without loading a
model, submitting jobs or uploading files. This always refuses protected placement.

Use --out alone outside a reservation with a verified local macOS daemon. Only bundled
package sources and the fixed test vector travel. No gateway traffic, tokens, weights, or user files enter the bundle.
This tests the execution substrate. It cannot certify durable remote recovery.
"""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
import hashlib
import http.client
import io
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlencode
import uuid

from fast_shared.batch_placement import _owns_peer

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).relative_to(ROOT)
PACKAGES = ("fast-shared", "fast-gemma4", "fast-worker")
ARTIFACT = "batch-proof.json"
REPEATS = 4
FACTORY = "fast_gemma4.engine:FastGemma4Engine"
OPTIONS = dict(warmup=False, local_files_only=True)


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


def installed_runner():
    """Run the installed module, without letting the checkout shadow it."""
    deadline = time.monotonic() + 3.5

    def run(*args):
        result = subprocess.run([sys.executable, "-I", *args], cwd=ROOT,
                                timeout=max(0.0, deadline - time.monotonic()),
                                check=True, capture_output=True, text=True)
        return result.stdout

    flags = run("-m", "fast_shared.worker_bridge", "--help").split()
    for option in ("--run-batch-chunk", "--run-batch-group", "--verify-batch-model"):
        verify(option in flags, "missing installed batch runner option")

    # A help banner alone cannot distinguish a stale installation. Identify
    # the executable sources and query the journal schema with zero rows.
    raw = run("-c", """
import json, sys
from types import SimpleNamespace
from fast_shared import batch_identity, batch_recovery, worker_bridge
from fast_worker import models

manager = SimpleNamespace(chat_batch_chunk_size=1, embed_batch_texts=1,
                          fast_worker_executor=None, batch_chunks_per_job=1)
identity = batch_recovery.execution_identity(manager, [])
print(json.dumps(dict(origins=[m.__file__ for m in (worker_bridge, batch_identity, batch_recovery, models)],
                      identity=identity, worker=models.compute_code_fingerprint(),
                      mlx_loaded="mlx" in sys.modules or "mlx.core" in sys.modules)))
""")
    proof = json.loads(raw)
    shared = ROOT / "packages/fast-shared/src/fast_shared"
    sources = [shared / name for name in ("worker_bridge.py", "batch_identity.py", "batch_recovery.py")]
    sources.append(ROOT / "packages/fast-worker/src/fast_worker/models.py")
    verify([Path(p).resolve() for p in proof["origins"]] == sources, "wrong installed runner source")
    verify(not proof["mlx_loaded"], "runner preflight loaded MLX")
    identity = proof["identity"]
    verify(identity["schema"] == 2 and identity.get("model_sha256") == {}, "unsupported model identity")
    return dict(worker=proof["worker"], schema=identity["schema"], python=platform.python_version(),
                sources={p.name: digest(p.read_bytes()) for p in sources})


def _local_get(connection, route):
    connection.request("GET", route)
    with connection.getresponse() as response:
        verify(response.status == 200, "local coordinator request refused")
        return json.loads(response.read(1 << 20))



@contextmanager
def _local_client(timeout=15):
    """Prove the peer before sending a credential and the instance before use."""
    from fast_worker.client import HttpCoordinatorClient, load_token, read_daemon_info, resolve_state_dir
    from fast_worker.protocol import ROUTE_HEALTHZ, bundle_path

    state = resolve_state_dir()
    for path, kind in ((state, stat.S_ISDIR), (state / "daemon.json", stat.S_ISREG)):
        meta = path.lstat()
        verify(kind(meta.st_mode) and meta.st_uid == os.geteuid() and not meta.st_mode & 0o077,
               "private local coordinator state required")
    info = read_daemon_info(state) or {}
    pid = info.get("pid")
    verify(type(pid) is int and pid > 1, "local coordinator pid required")
    port = info.get("port")
    verify(type(port) is int and 0 < port < 65536 and info.get("url") == f"http://127.0.0.1:{port}"
           and all(isinstance(info.get(key), str) and info[key].strip()
                   for key in ("instance_id", "node_id", "token_path")), "local coordinator required")

    # The coordinator closes each response. Disable implicit reconnect so
    # that every new socket must pass the OS ownership check before use.
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)) as connection:
        connection.connect()
        connection.auto_open = False
        health = _local_get(connection, ROUTE_HEALTHZ)
        verify(health.get("service") == "fast-worker" and health.get("ok") is True,
               "unexpected local service")
        verify(health.get("instance_id", info["instance_id"]) == info["instance_id"],
               "local coordinator identity mismatch")

        def trusted():
            if connection.sock is None:
                connection.connect()
            if not _owns_peer(connection.sock, pid):
                connection.close()
                return False
            return True

        if not trusted():
            yield None, info, health
            return
        token, _ = load_token(token_file=info["token_path"])
        verify(token, "local token unavailable")

        class _DisabledOpener:
            def open(self, *args, **kwargs):
                raise RuntimeError("unguarded local coordinator request refused")

        class LocalClient(HttpCoordinatorClient):
            @staticmethod
            def _build_opener(is_loopback):
                return _DisabledOpener()

            def _send_raw(self, method, path, *, query=None, body=None, headers=None, timeout_sec=None):
                verify(trusted(), "unverified local coordinator peer")
                connection.sock.settimeout(timeout_sec or timeout)
                if query:
                    path += "?" + urlencode(query)
                headers = {**(headers or {}), "Authorization": f"Bearer {self._token}"}
                try:
                    connection.request(method, path, body=body, headers=headers)
                    with connection.getresponse() as response:
                        return response.status, response.headers, response.read()
                except BaseException:
                    connection.close()
                    raise

            # Keep the worker's request encoding and record parsing.
            def _request_raw(self, method, path, *, query=None, body=None, headers=None, timeout_sec=None):
                status, _, payload = self._send_raw(
                    method, path, query=query, body=body, headers=headers, timeout_sec=timeout_sec
                )
                verify(200 <= status < 300, "local coordinator request refused")
                return status, payload

            def _head_bundle(self, bundle_id):
                status, resp_headers, _ = self._send_raw("HEAD", bundle_path(bundle_id))
                if status in (404, 405, 501):
                    return None
                verify(200 <= status < 300, "local coordinator request refused")
                if status != 200:
                    return None
                raw_cl = resp_headers.get("Content-Length")
                if raw_cl is not None:
                    try:
                        val = int(str(raw_cl).strip(), 10)
                        if val >= 0:
                            return val
                    except ValueError:
                        pass
                return -1

        client = LocalClient(info["url"], token, timeout_sec=timeout)
        authenticated = client.health()
        verify(authenticated.get("authenticated") is True and authenticated.get("pid") == pid
               and authenticated.get("instance_id") == info["instance_id"],
               "authenticated local coordinator required")
        yield client, info, authenticated


def plan():
    runner = installed_runner()
    # Matching startup fingerprints cannot guarantee immutable placement.
    reasons = ["mutable_node_requirement", "unverified_lease_watchdog", "remote_installation_unverified"]
    report = dict(status="protected_placement_refused", durable_portable_qualified=False,
                  reasons=reasons, installed=runner, coordinator=None, nodes=[])
    with _local_client(timeout=0.5) as (client, info, health):
        if client is None:
            reasons.append("coordinator_identity_unverified")
            return report
        records = client.list_nodes()
    nodes = [dict(local=n.node_id == info["node_id"], chip=n.caps.chip_family,
                  agent=n.caps.code_fingerprint, online=n.status == "online") for n in records]
    verify(any(node["local"] and node["online"] for node in nodes), "local node unavailable")
    if health.get("protected_placement") == 1 and runner.get("worker") and health.get("code_fingerprint") == runner["worker"]:
        reasons.remove("mutable_node_requirement")
        if records and all(n.caps.protected_placement == 1 and n.caps.code_fingerprint == runner["worker"]
                           for n in records):
            reasons.remove("unverified_lease_watchdog")
    report.update(coordinator=health.get("code_fingerprint"), nodes=nodes)
    return report


def identity():
    import fast_gemma4
    from fast_shared.batch_identity import model_proof
    import fast_shared.worker_bridge as bridge
    import fast_worker

    for module in (fast_gemma4, bridge, fast_worker):
        verify(Path(module.__file__).resolve().is_relative_to(ROOT), "wrong import source")
    # Compare content across nodes. A file version stamp is local to one
    # worker and is used only to verify that the inputs stay stable at load.
    content, stamp = model_proof(FACTORY, OPTIONS)
    runtime = dict(code=fingerprint(), assets={"model_sha256": content},
                   python=platform.python_version(), platform=platform.machine(),
                   mlx=metadata.version("mlx"), metal=metadata.version("mlx-metal"),
                   tokenizer=metadata.version("tokenizers"),
                   fenced=bool(os.getenv("FAST_WORKER_FENCING_TOKEN")), runner=hasattr(bridge, "split_chunks"))
    return runtime, stamp


def execute(stamp):
    from fast_shared.worker_bridge import execute_batch_chunk_file

    # The worker resolves the checkpoint in its own filesystem.
    code = "".join(f"VALUE_{i} = {i}\n" for i in range(320))
    prompt = f"Python code:\n{code}\nprint(6 * 7)\nWhat does this print? Answer only the number."
    payload = dict(kind="chat", factory=FACTORY, factory_kwargs=OPTIONS, _model_stamp=stamp,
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
    node = digest(os.environ["FAST_WORKER_NODE_ID"].encode())
    verify(node == expected_node, "node mismatch")
    fence = os.environ.get("FAST_WORKER_FENCING_TOKEN")
    first = os.environ.get("FAST_WORKER_FIRST_ATTEMPT")
    if fence is not None or first is not None:
        verify(fence and fence.isdecimal() and int(fence) > 0 and first == "1", "invalid worker claim")
    env, stamp = identity()
    proof = dict(node=node, job_id=os.environ["FAST_WORKER_JOB_ID"], runtime=env,
                 lease_token=int(fence) if fence else None)
    if expected_identity:
        from fast_shared.bench import check_uma_headroom

        verify(digest(json.dumps(env, sort_keys=True).encode()) == expected_identity, "runtime drift")
        verify(check_uma_headroom(6.0) is not None, "memory headroom unknown")
        proof["execution"] = execute(stamp)
    Path(ARTIFACT).write_text(json.dumps(proof))


def validate_artifact(proof, job, node, runtime):
    verify(proof["node"] == digest(node.encode()) and proof["job_id"] == job.job_id, "artifact mismatch")
    verify(job.spec.require.get("node_id") == node, "placement changed")
    env = proof["runtime"]
    if runtime is not None:
        verify(json.dumps(env, sort_keys=True) == json.dumps(runtime, sort_keys=True),
               "execution runtime differs from preflight")
    # Legacy synthetic probes may have no fence. They never qualify remote
    # placement. A reported fence must match the completed job and receipt.
    token = proof["lease_token"]
    if env.get("fenced") is True:
        verify(type(token) is int and token > 0 and token == job.fencing_token, "lease mismatch")
    else:
        verify(env.get("fenced") is False and token is None, "inconsistent fence")


def validate_runtime(runtime, code):
    verify(len(runtime) == 2, "two runtimes required")
    for env in runtime:
        verify(env["code"] == code and env["runner"] is True and env["platform"] == "arm64", "incompatible runner")
        assets = env.get("assets")
        value = assets.get("model_sha256") if isinstance(assets, dict) else None
        verify(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
               "invalid model identity")
    for key in ("assets", "mlx", "metal", "tokenizer", "python"):
        verify(runtime[0].get(key) and runtime[0][key] == runtime[1].get(key), f"mismatched {key}")


def _finite(*values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def verified_receipt(job, jid, node):
    r = job.receipt
    verify(job.job_id == jid and job.node_id == node and job.state == "succeeded"
           and type(job.attempts) is int and job.attempts == 1
           and type(job.exit_code) is int and job.exit_code == 0
           and type(job.fencing_token) is int and job.fencing_token > 0,
           "invalid completed job")
    verify(isinstance(r, dict) and r.get("job_id") == jid and r.get("node_id") == node
           and r.get("state") == job.state
           and type(r.get("attempt")) is int and r["attempt"] == job.attempts
           and type(r.get("fencing_token")) is int and r["fencing_token"] == job.fencing_token
           and type(r.get("exit_code")) is int and r["exit_code"] == job.exit_code,
           "receipt mismatch")
    verify(_finite(job.started_at, job.finished_at, r.get("started_at"), r.get("finished_at"),
                   r.get("queue_wait_sec"), r.get("swap_delta_mib"))
           and job.started_at < job.finished_at and r["started_at"] < r["finished_at"]
           and r["queue_wait_sec"] >= 0 and r["swap_delta_mib"] <= 0, "invalid timing or swap evidence")
    keep = ("job_id", "state", "attempt", "fencing_token", "started_at", "finished_at", "queue_wait_sec",
            "peak_phys_footprint_mib", "swap_delta_mib", "exit_code")
    return dict(node=digest(node.encode()), **{k: r[k] for k in keep})


def validate_pair(proofs):
    verify(len(proofs) == 2 and len({p["node"] for p in proofs}) == len({p["job_id"] for p in proofs}) == 2,
           "two nodes required")
    starts, ends = [], []
    for p in proofs:
        receipt, execution = p["receipt"], p["execution"]
        verify(_finite(receipt["swap_delta_mib"], receipt["started_at"], receipt["finished_at"],
                       p["started_at"], p["finished_at"], execution["start"], execution["end"])
               and receipt["swap_delta_mib"] <= 0, "invalid timing or swap evidence")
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
            receipt = verified_receipt(j, jid, node)
            with tempfile.TemporaryDirectory() as work:
                syncer_for_mode("bundle").download_artifacts(j, Path(work), client)
                proof = json.loads((Path(work) / ARTIFACT).read_bytes())
            validate_artifact(proof, j, node, runtime[len(proofs)] if runtime else None)
            proof.update(started_at=j.started_at, finished_at=j.finished_at, receipt=receipt,
                         state=j.state, attempts=j.attempts, fencing_token=j.fencing_token, exit_code=j.exit_code)
            proofs.append(proof)
        return proofs
    finally:
        uncertain = cleanup(client, jobs, TERMINAL_JOB_STATES)
        report["unconfirmed"].extend(uncertain)
        if uncertain and sys.exc_info()[0] is None:
            raise RuntimeError("worker teardown unconfirmed")


def checked_bundle():
    """Compare the actual archive to committed Python blobs before any upload."""
    from fast_worker.sync import pack_bundle

    roots = [f"packages/{pkg}/src" for pkg in PACKAGES]
    listing = subprocess.check_output(["git", "ls-tree", "-rz", "HEAD", "--", str(SCRIPT), *roots], cwd=ROOT)
    expected = {}
    for entry in listing.split(b"\0"):
        if entry.endswith(b".py"):
            meta, path = entry.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            verify(mode in ("100644", "100755") and kind == "blob", "unsupported tracked source")
            expected[os.fsdecode(path)] = oid
    verify(str(SCRIPT) in expected and all(any(p.startswith(r + "/") for p in expected) for r in roots),
           "missing tracked package source")
    archive, sha = pack_bundle(ROOT, include_globs=[str(SCRIPT), *(f"{root}/*.py" for root in roots)])
    verify(digest(archive) == sha, "invalid archive digest")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            oid = expected.pop(member.name, None)
            verify(member.isfile() and oid, "unexpected bundle member")
            blob = hashlib.new("sha1" if len(oid) == 40 else "sha256", usedforsecurity=False)
            blob.update(f"blob {member.size}\0".encode())
            blob.update(tar.extractfile(member).read())
            verify(blob.hexdigest() == oid, "bundle differs from committed source")
    verify(not expected, "missing bundle member")
    return archive, sha


def qualify(out, chips):
    with _local_client() as (client, _, _):
        verify(client is not None, "local coordinator identity unverified")
        _qualify(client, out, chips)


def _qualify(client, out, chips):
    available = client.list_nodes()
    nodes = []
    for chip in chips:
        candidates = [n.node_id for n in available if n.status == "online" and n.caps.chip_family == chip]
        verify(len(candidates) == 1, f"expected one available {chip}")
        nodes.append(candidates[0])
    verify(len(set(nodes)) == 2, "select two different chips")
    archive, sha = checked_bundle()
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--child")
    mode.add_argument("--plan", action="store_true", help="read-only local preflight with no uploads or jobs")
    parser.add_argument("--expected")
    parser.add_argument("--chips", nargs=2, default=["M4 Pro", "M5"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.plan:
        report = json.dumps(plan(), indent=2) + "\n"
        if args.out:
            args.out.write_text(report)
        else:
            print(report, end="")
    elif args.child:
        child(args.child, args.expected)
    elif args.out:
        qualify(args.out, args.chips)
    else:
        parser.error("--out required")
