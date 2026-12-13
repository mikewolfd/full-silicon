"""Opt-in dispatch to a fixed, trusted installed model runner."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
import time
import urllib.request
import uuid
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

from .batch_identity import _file_hash, _version, digest, model_proof
from .batch_templates import (
    DEFAULT_TEMPLATE,
    WorkerTemplate,
    native_runtime_paths,
    resolve_template,
    template_for_factory,
    template_for_model,
)

GEMMA = DEFAULT_TEMPLATE.factory
OPTIONS = DEFAULT_TEMPLATE.options
RUNNER = ["python", "-I", "-m", "fast_shared.worker_bridge"]
OUTPUT = "chunk_out.json"
_HOST_LOCAL_ENV_SUFFIXES = ("_HOME", "_MODEL_DIR", "_PLE_PATH", "_VISION_DIR", "_OPENINFINITY_DIR")


def _owns_peer(sock, pid):
    """Require the server half of this exact established TCP connection."""
    if sys.platform != "darwin":
        return False
    server, client = sock.getpeername(), sock.getsockname()
    expected = f"n{server[0]}:{server[1]}->{client[0]}:{client[1]}"
    try:
        rows = subprocess.check_output(
            ["/usr/sbin/lsof", "-nP", "-a", "-p", str(pid), "-u", str(os.geteuid()),
             "-iTCP", "-sTCP:ESTABLISHED", "-Fpn"],
            timeout=0.5, text=True, stderr=subprocess.DEVNULL,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        return False
    return [row for row in rows if row.startswith("p")] == [f"p{pid}"] and expected in rows


def validate_origin(url):
    endpoint = urlsplit(url)
    if (not endpoint.hostname or endpoint.username is not None or endpoint.path.strip("/")
            or endpoint.query or endpoint.fragment or (endpoint.scheme != "https"
            and (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1"))):
        raise ValueError("Expected an explicit secure coordinator origin")


def connect(url, token_file, state_dir):
    """Check a local socket before every request. Require verified TLS elsewhere."""
    from fast_worker.client import (HttpCoordinatorClient, _NoRedirect, _ResilientHTTPConnection,
                                    load_token, read_daemon_info, resolve_state_dir)

    validate_origin(url)
    endpoint = urlsplit(url)
    token, _ = load_token(token_file=token_file)
    if not token:
        raise ValueError("Missing coordinator credential")
    client = HttpCoordinatorClient(url, token)
    if endpoint.scheme == "https":
        return client
    state = resolve_state_dir(state_dir)
    for path, kind in ((state, stat.S_ISDIR), (state / "daemon.json", stat.S_ISREG)):
        meta = path.lstat()
        if not kind(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_mode & 0o077:
            raise ValueError("Private local coordinator state required")
    info = read_daemon_info(state) or {}
    pid = info.get("pid")
    if (not client.protected_transport or not isinstance(pid, int) or pid <= 1
            or url != info.get("url") or endpoint.hostname != "127.0.0.1"):
        raise ValueError("Approved placement requires local coordinator or HTTPS")

    class LocalConnection(_ResilientHTTPConnection):
        def connect(self):
            super().connect()
            if not _owns_peer(self.sock, pid):
                self.close()
                raise RuntimeError("Unverified coordinator peer")

    class LocalHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(LocalConnection, req)

    client._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalHandler(), _NoRedirect())
    health = client.health()
    if not health.get("authenticated") or health.get("pid") != pid or health.get("instance_id") != info["instance_id"]:
        raise ValueError("Coordinator identity mismatch")
    return client


def runtime_digest(template: WorkerTemplate | str | None = None):
    """Compare installed sources and native code by content, independent of install paths."""
    tmpl = resolve_template(template) or DEFAULT_TEMPLATE
    files = {}
    for name in tmpl.runtime_modules:
        spec = find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            raise ValueError(f"Missing runtime module for approved placement: {name}")
        for location in spec.submodule_search_locations:
            for path in Path(location).rglob("*"):
                if path.suffix in (".py", ".so", ".dylib", ".metallib"):
                    key = name + "/" + str(path.relative_to(location))
                    files[key] = _file_hash(path, _version(path.stat()))
    for key, path in native_runtime_paths(tmpl):
        files[key] = _file_hash(path, _version(path.stat()))
    versions = {p: metadata.version(p) for p in tmpl.runtime_packages}
    # Reservation and local checkpoint directory paths identify this host.
    # verify_lease checks locks and model_proof hashes weight content directly.
    local = {"FAST_SILICON_GPU_LOCK_HELD", "FAST_SILICON_GPU_LOCK_PATH", "FAST_SILICON_GPU_LOCK_HELD_PATH"}
    policy = {k: v for k, v in os.environ.items()
              if k not in local and not k.endswith(_HOST_LOCAL_ENV_SUFFIXES)
              and k.startswith(tmpl.env_prefixes)}
    return digest([platform.machine(), sys.version, files, versions, policy, tmpl.factory, tmpl.options])


def placement_for_target(placement_opt: dict, factory: str) -> dict:
    """Resolve the chunk-level `_placement` binding from single- or multi-model journal options."""
    node = placement_opt.get("node")
    runtimes = placement_opt.get("runtimes")
    if isinstance(runtimes, dict):
        return {"node": node, "runtime": runtimes.get(digest(factory), "")}
    return {"node": node, "runtime": placement_opt.get("runtime", "")}


def probe_child(node, challenge, template_id: str = DEFAULT_TEMPLATE.model_id):
    from fast_worker.protected import verify_lease

    tmpl = template_for_model(template_id)
    if tmpl is None or not tmpl.supports_protected_placement:
        raise ValueError("Unsupported approved placement model template")
    job, node, fence = verify_lease(node)
    proof = dict(job=job, node=node, fence=fence, challenge=challenge, runtime=runtime_digest(tmpl),
                 model=model_proof(tmpl.factory, tmpl.options)[0])
    verify_lease(node)
    with Path(OUTPUT).open("x", encoding="utf-8") as stream:
        json.dump(proof, stream)


def check_install(client, node):
    from fast_worker.models import compute_code_fingerprint

    code = compute_code_fingerprint()
    health = client.health()
    if (not client.protected_transport or health.get("authenticated") is not True
            or health.get("protected_placement") != 1 or health.get("code_fingerprint") != code):
        raise ValueError("Unverified protected coordinator")
    matches = [n for n in client.list_nodes() if n.node_id == node]
    if (len(matches) != 1 or matches[0].status != "online"
            or matches[0].caps.protected_placement != 1 or matches[0].caps.code_fingerprint != code):
        raise ValueError("No compatible approved agent")


def verified_artifact(client, job, node):
    from .batch_worker import download_chunk

    receipt = job.receipt or {}
    expected = dict(job_id=job.job_id, node_id=node, state="succeeded", attempt=1, fencing_token=1, exit_code=0)
    if (job.state != "succeeded" or job.node_id != node or job.spec.protected_node_id != node
            or job.attempts != 1 or job.fencing_token != 1 or job.exit_code != 0
            or digest({k: receipt.get(k) for k in expected}) != digest(expected)):
        raise ValueError("Invalid protected receipt")
    data = download_chunk(client, job)
    if hashlib.sha256(data).hexdigest() != receipt.get("extra", {}).get("artifact_sha256", {}).get(OUTPUT):
        raise ValueError("Invalid protected artifact")
    return data


def preflight(client, node, target, payload, recovery, cancel):
    from fast_worker.models import JobSpec, TERMINAL_JOB_STATES
    from .batch_worker import RecoveryPending, _execution_digest

    tmpl = template_for_factory(target.factory)
    if (tmpl is None or not tmpl.supports_protected_placement
            or target.profile != tmpl.profile or target.factory != tmpl.factory
            or target.factory_kwargs != tmpl.options
            or payload.get("model_name") != tmpl.model_id or not payload.get("_model_sha256")
            or payload.get("kind") not in tmpl.allowed_kinds or "chunk_sizes" in payload):
        raise ValueError("Only standard offline approved model templates support approved placement")
    check_install(client, node)
    challenge = uuid.uuid4().hex
    probe_cmd = [*RUNNER, "--probe-batch-model", "--protected-node=" + node]
    if tmpl.model_id != DEFAULT_TEMPLATE.model_id:
        probe_cmd.append("--template=" + tmpl.model_id)
    probe_cmd.append("--challenge=" + challenge)
    spec = JobSpec.from_profile(
        tmpl.profile, cmd=probe_cmd,
        protected_node_id=node, require={"node_id": node}, prefer={"node_id": node},
        quiesce="none", sync_mode="none", python_mode="none", retries=0, retry_on_lease_loss=False,
        preemptible=False, rerun_on_contention=0, timeout_sec=120, artifacts=[OUTPUT],
        artifact_sync_mode="http", label="batch-install-probe",
    )
    stop = time.monotonic() + 150
    jid = client.submit_job(spec).job_id
    while True:
        job = client.get_job(jid)
        if job.state in TERMINAL_JOB_STATES:
            break
        if (time.monotonic() >= stop or time.time() >= recovery.deadline
                or recovery.shutdown.is_set() or cancel.is_set()):
            client.cancel_job(jid, reason="batch_probe_aborted")
            if recovery.shutdown.is_set():
                raise RecoveryPending("Stopped during installation probe")
            raise RuntimeError("Protected probe aborted")
        recovery.shutdown.wait(0.2)
    if job.job_id != jid or _execution_digest(job.spec) != _execution_digest(spec):
        raise ValueError("Protected probe identity mismatch")
    proof = json.loads(verified_artifact(client, job, node))
    expected = dict(job=jid, node=node, fence=1, challenge=challenge,
                    model=payload["_model_sha256"], runtime=payload["_placement"]["runtime"])
    if digest(proof) != digest(expected):
        raise ValueError("Installed runner or model differs on approved worker")
    check_install(client, node)
