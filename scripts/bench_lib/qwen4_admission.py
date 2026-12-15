"""Preload controls for one reviewed, diagnostic-only Qwen4 startup."""

from hashlib import sha256
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import re
import sys

from . import pressure
from .observations import fingerprint


def _hash(value):
    return sha256(value.encode()).hexdigest() if value else None


def process_identity(root, directories, packages):
    """Hash the diagnostic sources independently of absolute bundle location."""
    sources = {}
    for directory in directories:
        for path in directory.rglob("*"):
            if path.suffix in {".py", ".metal", ".h", ".cpp", ".hpp", ".mm", ".json"} and path.is_file():
                sources[path.relative_to(root).as_posix()] = sha256(path.read_bytes()).hexdigest()
    local = all(
        (spec := find_spec(name)) and spec.origin and Path(spec.origin).resolve().is_relative_to(directory)
        for name, directory in zip(("bench_lib", *packages), directories, strict=True)
    )
    return dict(
        pid=os.getpid(), interpreter_sha256=_hash(sys.executable), python=sys.version.split()[0],
        source_sha256=fingerprint(sources), local_sources=local, host_sha256=_hash(os.uname().nodename),
        first_attempt=(os.environ["FAST_WORKER_FIRST_ATTEMPT"] == "1"
                       if "FAST_WORKER_FIRST_ATTEMPT" in os.environ else None),
        fence=int(os.getenv("FAST_WORKER_FENCING_TOKEN") or 0),
        worker_job_sha256=_hash(os.getenv("FAST_WORKER_JOB_ID")),
        worker_node_sha256=_hash(os.getenv("FAST_WORKER_NODE_ID")),
        safe_wired_limit_bytes=int(os.getenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES") or 0),
        dont_write_bytecode=sys.dont_write_bytecode,
        env_suppressed=os.getenv("PYTHONDONTWRITEBYTECODE") == "1",
    )


def _check(condition, reason="admission_incomplete"):
    if not condition:
        raise ValueError(reason)


def _digest(value):
    _check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value))
    return value


def _count(value, minimum=0):
    _check(isinstance(value, int) and not isinstance(value, bool) and value >= minimum)
    return value


VM_KEYS = ("Pages free", "Pages speculative", "Pages wired down", "File-backed pages")


def _observation(data, host, process, *, suppressed, control):
    """Match the initial VM window and per-shard residency. Never sum overlapping page classes."""
    _check(process["local_sources"] is True and process["dont_write_bytecode"] is suppressed
           and process["env_suppressed"] is suppressed, "admission_process")
    _count(process["pid"], 1)
    # Older daemons expose the attempt only in the completed receipt. This
    # suffices for a no-load control, never to authorize a live model load.
    if not control:
        _check(process["first_attempt"] is True and _count(process["fence"], 1), "admission_attempt")
    _digest(process["worker_job_sha256"])
    _check(_count(process["pyc_before"]) == 0, "admission_bundle_not_fresh")
    _check(all(host[k] and host[k] != "unknown" for k in ("chip", "macos_ver", "mlx_ver", "python_ver")))
    _check(process["python"] == host["python_ver"])
    cap = _count(host["capacity_bytes"], 1)
    limit = cap * 78 // 100
    safe = _count(process["safe_wired_limit_bytes"], 1)
    _check(safe <= cap * 80 // 100, "admission_worker_limit")
    lines = data["device_guard_lines"]
    _check(len(lines) == 2 and all(_count(v, 1) for v in lines))
    page = _count(data["page_bytes"], 1)
    residency = data["residency"]
    shards = residency["shards"]
    sizes, readings = {}, {}
    for shard in shards:
        name = shard["file"]
        _check(isinstance(name, str) and name.endswith(".safetensors") and Path(name).name == name
               and name not in sizes)
        sizes[name] = _count(shard["size"], 1)
        count = _count(shard["resident_pages"])
        _check(count <= (sizes[name] + page - 1) // page)
        readings[name] = [count, count]
    _check(shards and residency["resident_bytes"] == sum(v[0] for v in readings.values()) * page)
    events = data["events"]
    phases = ["start", *(f"residency.{i + 1}" for i in range(len(shards)))]
    if control:
        phases += ["idle"] * 60 + ["closed"]
    _check([e["phase"] for e in events] == phases, "admission_phases")
    previous = events[0]["counters"]
    for event in events:
        current = event["counters"]
        _check(not event.get("issue") and not pressure.assess(dict(start=previous, end=current))[1],
               "admission_pressure")
        previous = current
    for key in VM_KEYS:
        values = [_count(e["vm"][key]) for e in events[:len(shards) + 1]]
        readings[key] = [min(values), max(values)]
        # Fit each boundary to its own repeated treatment observations.
        readings["initial." + key] = [values[0], values[0]]
        readings["sampled." + key] = [values[-1], values[-1]]
    _check(readings["Pages wired down"][1] * page <= limit, "admission_wired")
    ios = [process["io_early"], process["io_imported"], events[len(shards)]["io"]]
    for key in ("read_bytes", "written_bytes"):
        counts = [_count(io[key]) for io in ios]
        _check(counts == sorted(counts), "admission_io")
    for io_key in ("read_bytes", "written_bytes"):
        early = ios[0][io_key]
        readings["early." + io_key] = [early, early]
    read_delta = ios[-1]["read_bytes"] - ios[0]["read_bytes"]
    readings["preload_read_delta"] = [read_delta, read_delta]
    identity = dict(
        host=host, page_bytes=page, shards=sizes, limit_bytes=limit, safe_wired_limit_bytes=safe,
        device_guard_lines=lines, nocache=False, snapshot_fingerprint=_digest(data["snapshot_fingerprint"]),
        checkpoint_config_sha256=_digest(data["checkpoint_config_sha256"]),
        **{k: _digest(process[k]) for k in
           ("source_sha256", "interpreter_sha256", "host_sha256", "worker_node_sha256")},
    )
    return identity, readings, ios[-1]["written_bytes"] - ios[0]["written_bytes"]


def _control(data, receipt, suppressed):
    _check(data["probe"] == "control" and data["nocache"] is False and data["diagnostic_only"] is True
           and data["parent_dont_write_bytecode"] is True
           and data["deployment_approved"] is False and data["reasons"] == [] and not data.get("stopped")
           and data["mapped_available"] is True and data["watch"]["status"] == "ok"
           and data["child_host"] == data["host"] and not pressure.assess(data["counters"])[1],
           "admission_invalid_control")
    process = data["process"]
    watch = data["watch"]
    _check(watch["launched"] is True and not watch.get("issue") and _count(watch["polls"], 1)
           and watch["scans"] == watch["polls"] + 2 and _count(watch["max_contenders"]) == 0
           and data["lock"]["finalized"] is True and data["lock"]["swap_delta_mib"] <= 0,
           "admission_supervision")
    extra = receipt["extra"]
    _check(receipt["exit_code"] == 0 and receipt["state"] == "succeeded" and receipt["quiesce_mode"] == "strict"
           and receipt["workload_class"] == "exclusive_bench" and receipt["valid_row61"] is True
           and receipt["evicted_servers"] == [] and _count(receipt["attempt"]) == 1
           and _count(receipt["quiescence_contenders_start"]) == 0
           and type(receipt["swap_delta_mib"]) in (int, float)
           and math.isfinite(receipt["swap_delta_mib"]) and receipt["swap_delta_mib"] <= 0
           and extra["quiesce_degraded"] is False and extra["contenders_seen"] == []
           and _count(extra["during_contended_ticks"]) == 0 and _count(extra["during_total_ticks"], 1)
           and _count(receipt["fencing_token"], 1)
           and ((process["first_attempt"] is None and process["fence"] == 0)
                or (process["first_attempt"] is True and receipt["fencing_token"] == process["fence"]))
           and _hash(receipt["job_id"]) == process["worker_job_sha256"]
           and _hash(receipt["node_id"]) == process["worker_node_sha256"], "admission_worker")
    wired = data["wired"]
    _check(_count(wired["samples"], 2) and _count(wired["unavailable"]) == 0
           and max(_count(wired["peak_bytes"], 1), _count(data["peak_bytes"], 1))
           <= wired["limit_bytes"] == data["host"]["capacity_bytes"] * 78 // 100, "admission_wired")
    _check((_count(process["pyc_after"]) == 0) is suppressed, "admission_bytecode")
    identity, readings, writes = _observation(data, data["host"], process, suppressed=suppressed, control=True)
    evidence = dict(job=process["worker_job_sha256"], report=fingerprint(data), worker=fingerprint(receipt),
                    identity_sha256=fingerprint(identity), written_bytes=writes, ranges=readings,
                    start=receipt["started_at"], end=receipt["finished_at"])
    return identity, evidence


def _ranges(pairs, change, identity):
    """Recompute every bound from paired controls, including when replaying a record."""
    _check(set(change) == {"factor", "before", "after", "evidence_sha256", "rationale"}
           and change["factor"] == "bytecode" and change["before"] is False and change["after"] is True
           and isinstance(change["rationale"], str) and change["rationale"].strip(),
           "admission_no_material_change")
    _digest(change["evidence_sha256"])
    _check(len(pairs) >= 2 and len(pairs) % 2 == 0, "admission_repeats")
    # Receipts must show independent, non-overlapping A-B-B-A blocks.
    end = 0
    for i, pair in enumerate(pairs):
        for item in reversed(pair) if i % 2 else pair:
            _check(item["identity_sha256"] == fingerprint(identity), "admission_identity")
            _check(math.isfinite(item["end"]) and end <= item["start"] < item["end"], "admission_order")
            end = item["end"]
    for key in ("job", "report", "worker"):
        _check(len({_digest(item[key]) for pair in pairs for item in pair}) == 2 * len(pairs),
               "admission_reused_control")
    bounds = {}
    keys = pairs[0][0]["ranges"].keys()
    for a, b in pairs:
        _check(_count(a["written_bytes"]) > _count(b["written_bytes"]), "admission_no_write_reduction")
        _check(a["ranges"].keys() == b["ranges"].keys() == keys)
        for key in keys:
            low, high = map(_count, b["ranges"][key])
            a_low, a_high = map(_count, a["ranges"][key])
            if key.startswith(("initial.", "sampled.")):
                # Reject drift larger than 0.5% of host memory at either endpoint.
                tolerance = identity["host"]["capacity_bytes"] // (200 * identity["page_bytes"])
                _check(low == high and a_low == a_high and abs(low - a_low) <= tolerance,
                       "admission_unmatched_endpoint")
            else:
                _check(max(low, a_low) <= min(high, a_high), "admission_unmatched_pair")
            prev_low, prev_high = bounds.get(key, (low, high))
            bounds[key] = [min(prev_low, low), max(prev_high, high)]
    return bounds


def freeze_admission(controls, *, references, change):
    """Pair treatment controls with default references in comparison order.

    Each entry is a (diagnostic, scheduler receipt) pair. An independent review
    must supply evidence and explain why a material pressure change is plausible.
    A write reduction alone does not establish that paging will improve.
    """
    try:
        pairs = []
        identity = None
        for reference, control in zip(references, controls, strict=True):
            base, a = _control(*reference, suppressed=False)
            current, b = _control(*control, suppressed=True)
            if identity is None:
                identity = base
            _check(base == current == identity, "admission_control_mismatch")
            pairs.append([a, b])
        return dict(version=1, identity=identity, change=change, pairs=pairs, ranges=_ranges(pairs, change, identity))
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("admission_incomplete") from exc


def require_admission(args, data):
    """Check in the diagnostic child after residency and directly before construction."""
    try:
        _check(args.probe == "startup" and args.sample_residency is True and args.nocache is False,
               "admission_policy")
        raw = args.admission.read_bytes()
        _check(sha256(raw).hexdigest() == args.admission_digest, "admission_digest")
        record = json.loads(raw)
        bounds = _ranges(record["pairs"], record["change"], record["identity"])
        _check(record["version"] == 1 and bounds == record["ranges"], "admission_ranges")
        identity, readings, writes = _observation(data, args.host, args.process, suppressed=True, control=False)
        _check(fingerprint(identity) == fingerprint(record["identity"]), "admission_identity")
        _check(args.process["worker_job_sha256"] not in {item["job"] for p in record["pairs"] for item in p},
               "admission_reused_control")
        _check(writes <= max(b["written_bytes"] for _, b in record["pairs"]), "admission_writes")
        _check(bounds.keys() == readings.keys() and all(
            bounds[k][0] <= low <= high <= bounds[k][1] for k, (low, high) in readings.items()
        ), "admission_out_of_range")
        data["admission_digest"] = args.admission_digest
    except (KeyError, TypeError, AttributeError, IndexError, OSError, json.JSONDecodeError) as exc:
        raise ValueError("admission_incomplete") from exc
