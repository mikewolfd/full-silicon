"""Untimed, isolated Qwen4 diagnostics. Never authorizes a deployment or a ranking."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("fast_worker", "fast_shared", "fast_qwen4")
SOURCE_DIRS = (ROOT / "scripts", *(ROOT / "packages" / name.replace("_", "-") / "src" for name in PACKAGES))


def early_io():
    """Sample Darwin rusage_info_v4 before importing bench_lib, NumPy or any project modules."""
    if sys.platform != "darwin":
        return None
    import ctypes
    import struct

    buf = ctypes.create_string_buffer(512)
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)):
        raise OSError("early process I/O counters unavailable")
    reads, writes = struct.unpack_from("=QQ", buf, 144)
    return dict(read_bytes=reads, written_bytes=writes)


def pyc_count():
    return sum(1 for directory in SOURCE_DIRS for _ in directory.rglob("*.pyc"))


def start_process():
    io_early = early_io()
    before = pyc_count()
    from bench_lib.qwen4_admission import process_identity

    return dict(io_early=io_early, pyc_before=before, **process_identity(ROOT, SOURCE_DIRS, PACKAGES))


def write_report(path, report):
    with path.open("x") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(report, stream, indent=2)
        stream.write("\n")


def snapshot():
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=3)
    return {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s*(\d+)\.", vm, re.M)}


ACTION = (
    "Call a tool only when the user asks for the operation it performs and supplies the required "
    "arguments. A request for an explanation or advice does not authorize an action. "
    'If no operation is requested or required information is missing, return {"tool_calls":[]}. '
    "Never invent arguments. Output raw JSON only."
)


def intent_cases(fresh=False):
    import benchmark_outcomes as bench

    lock, _ = bench.load_lockfile(None)
    rows = bench.load_bfcl_v3(lock=lock, cache_dir=bench.resolve_cache_dir(None),
                              local_files_only=True, tier="tier1")
    if fresh:
        def subset(profile):
            datasets = bench._resolve_gauntlet_slice(profile)[1]
            return bench.filter_list_by_gauntlet(rows, "bfcl_v3", datasets)
        seen = {item["id"] for item in subset("medium-2m")}
        return [item for item in subset("standard") if item["id"] not in seen]
    base = next(row for row in rows if row["id"] == "irrelevance_43")
    cases = [base]
    for key, request in [
        ("execute", "Run the creature evolution simulation for 17 generations with a population "
                    "of 80 and a mutation rate of 0.03."),
        ("explain", "Explain how mutation rate affects a population of 80 creatures over "
                    "17 generations if the rate is 0.03."),
        ("missing", "Run the creature evolution simulation for 17 generations."),
    ]:
        cases.append(dict(base, id=key, split="diagnostic", question=[[dict(role="user", content=request)]],
                          is_irrelevance=key != "execute",
                          ground_truth=[{"evolve_creatures": {"population_size": [80], "generations": [17],
                                                             "mutation_rate": [0.03], "fitness_goal": ["", 1]}}]
                          if key == "execute" else []))
    return cases


def intent_check(engine, guard, args):
    from bench_lib import strict
    import benchmark_outcomes as bench
    import mlx.core as mx

    cases = intent_cases(args.fresh)
    if len(cases) < args.batch or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("missing or duplicate diagnostic inputs")
    prompts = [bench._format_bfcl_prompt(item) for item in cases]
    schemas = [bench.build_bfcl_response_schema(item["functions"]) for item in cases]
    reports = {}
    order = [("original", bench.TOOL_SYSTEM), ("action", ACTION)]
    for name, instruction in (reversed(order) if args.fresh else order):
        if guard.check()[1]:
            raise RuntimeError("guard tripped")
        with engine.capture_execution() as trace:
            result = engine.generate_batch(prompts, system_prompt=instruction, batch_size=args.batch,
                                           enable_thinking=False, speculative=False, temperature=0,
                                           per_doc_grammars=schemas, whitespace_flexible=True, max_tokens=384)
            mx.synchronize()
        outputs = [item.text for item in result.items]
        scores = bench.evaluate_bfcl_v3(cases, outputs, finish_reasons=[x.finish_reason for x in result.items])
        reports[name] = dict(
            must_abstain=[bool(item["is_irrelevance"]) for item in cases],
            ids=[item["id"] for item in cases], outputs=outputs,
            request_digest=trace["request_digest"], scores=scores["per_item_scores"], prompt_sha256=strict.fingerprint([instruction, prompts, schemas]),
            finish=[x.finish_reason for x in result.items], errors=trace["errors"], fallbacks=trace["fallbacks"],
            slots=[[e[k] for k in ("requested_slots", "configured_slots", "post_governor_slots", "active_slots")]
                   for e in trace["admissions"]],
        )
        if reports[name]["slots"] != [[args.batch] * 4]:
            raise RuntimeError("requested batch did not run at full width")
        if guard.check()[1] or trace["errors"] or trace["fallbacks"]:
            raise RuntimeError("guard or execution trace failed")
    return reports


def diagnose(args):
    if args.probe in ("control", "startup", "read", "actions"):
        from bench_lib.qwen4_startup import run

        return run(args, snapshot)

    from bench_lib import strict
    from fast_shared.bench import DeviceMemoryGuard, FourBucketMemoryProbe
    from fast_qwen4.engine import FastQwen4Engine
    import mlx.core as mx

    root = args.model.resolve()
    data = dict(phases={}, **strict.model_identity(root))
    meter = FourBucketMemoryProbe(model_directories=[root, *(p.resolve() for p in root.glob("*.safetensors"))])
    guard = DeviceMemoryGuard()

    def phase(name):
        data["phases"][name] = dict(vm=snapshot(), active=mx.get_active_memory(),
                                    peak=mx.get_peak_memory(), cache=mx.get_cache_memory())

    phase("start")
    if args.probe == "idle":
        time.sleep(8)
        phase("idle")
        return data
    with FastQwen4Engine(
        root, local_files_only=True, load_mtp=False, cold_expert_offload_ratio=args.offload,
        kv_mode="bf16", indexer_mode="bf16", gdn_state_mode="fp32", fp32_router=True,
        ple_mmap="on", prefix_cache_mb=0, suffix_cascade=False,
    ) as engine:
        phase("loaded")
        data["offload_ratio"] = engine.model._cold_expert_offload_ratio
        if data["offload_ratio"] != args.offload:
            raise RuntimeError("requested offload was not applied")
        mx.synchronize()
        phase("synchronized")
        guard.arm()
        if not guard.armed or guard.check()[1]:
            raise RuntimeError("guard unavailable or exceeded")
        if args.probe == "intent":
            data["intent"] = intent_check(engine, guard, args)
            phase("intent")
        if args.offload:
            data["offload"] = engine.model._expert_offload_pool.stats()
            if not data["offload"]["offloaded_layers"]:
                raise RuntimeError("offload has no active layers")
        measured = meter.snapshot(evict_mapped=False)
        data["peak_bytes"] = measured["peak_combined_with_model_mapped_bytes"]
        data["mapped_available"] = measured["mapped_files"]["available"]
    phase("closed")
    return data


def main():
    # run_isolated_json_worker appends this flag to the fresh interpreter.
    process = start_process() if "--worker-out-file" in sys.argv else None
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("--probe", choices=["process", "idle", "load", "intent", "control", "startup", "read", "actions"], required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--worker-out-file", type=Path)
    cli.add_argument("--batch", type=int, choices=(1, 2, 4, 6, 8, 16), default=1)
    cli.add_argument("--action-arm", choices=("original", "checked"))
    cli.add_argument("--actions-digest", help="frozen development manifest SHA-256")
    cli.add_argument("--offload", type=float, choices=(0.0, 0.5), default=0.0)
    cli.add_argument("--sample-residency", action="store_true",
                     help="measure cached checkpoint pages before control or startup")
    cli.add_argument("--admission", type=Path, help="reviewed startup admission record")
    cli.add_argument("--admission-digest", help="frozen admission file SHA-256")
    cli.add_argument("--nocache", action="store_true", help="isolate file caching on the lazy MLX reader")
    cli.add_argument("--fresh", action="store_true", help="use standard tool cases outside medium-2m")
    args = cli.parse_args()
    if args.probe == "startup":
        if not args.sample_residency or not args.admission or not args.admission_digest:
            cli.error("startup requires --sample-residency, --admission and --admission-digest")
    elif args.admission or args.admission_digest:
        cli.error("admission options require --probe startup")
    if (args.model is None) != (args.probe == "process"):
        cli.error("provide a model for all probes except process")
    if args.probe in ("process", "idle", "control", "startup", "read", "actions") and args.offload:
        cli.error("this probe does not support offload")
    if args.sample_residency and args.probe not in ("control", "startup"):
        cli.error("--sample-residency requires control or startup")
    if args.nocache and args.probe != "startup":
        cli.error("--nocache requires startup")
    if args.probe == "actions":
        if not args.action_arm or not args.actions_digest:
            cli.error("actions requires --action-arm and --actions-digest")
    elif args.action_arm or args.actions_digest:
        cli.error("action options require --probe actions")
    if args.probe not in ("intent", "actions") and args.batch != 1:
        cli.error("this probe does not generate a batch")
    if args.fresh and args.probe != "intent":
        cli.error("--fresh requires intent")
    if args.probe == "intent" and not args.fresh and args.batch > 4:
        cli.error("the intent probe has only four cases")
    if args.worker_out_file and process is None:
        cli.error("use the full --worker-out-file argument")
    if args.probe == "process":
        # Minimal flag propagation check. No model, hardware probes or scheduler lock.
        if args.worker_out_file:
            print(json.dumps(dict(**process, io_imported=early_io(), pyc_after=pyc_count())))
        else:
            output = subprocess.check_output(
                [sys.executable, *sys.argv, "--worker-out-file", "-"], text=True, timeout=30,
            )
            write_report(args.out, dict(probe="process", parent_dont_write_bytecode=sys.dont_write_bytecode,
                                        process=json.loads(output)))
        return 0

    if args.worker_out_file and os.getenv("QWEN4_WATCH_PARENT") != str(os.getppid()):
        cli.error("diagnostic child requires the live parent supervisor")
    from bench_lib import pressure, strict
    from bench_lib.qwen4_startup import monitor_wired, wired_issue
    from bench_lib.qwen4_watch import emit_progress, run_watched
    from fast_shared.bench import locked_swap_window, write_worker_json

    if args.worker_out_file:
        args.process = process
        args.host = strict.host_metadata()
        process["io_imported"] = early_io()
        if args.probe in ("control", "startup") and process["io_imported"]:
            def progress(phase, io, active=None):
                emit_progress(phase, **io, suppressed=process["dont_write_bytecode"], active_bytes=active,
                              pyc_files=pyc_count() if phase in ("imports", "sampled") else None)

            args.progress = progress
            progress("imports", process["io_imported"])
        payload = diagnose(args)
        process["pyc_after"] = pyc_count()
        payload.update(process=process, child_host=args.host)
        write_worker_json(payload, worker_out_file=args.worker_out_file)
        return 0
    if args.out.exists():
        cli.error("choose a new output path")
    host = strict.host_metadata()
    try:
        strict.check_qwen4_slots(host["capacity_bytes"], args.batch)
    except ValueError as exc:
        cli.error(str(exc))
    with locked_swap_window(label="qwen4-diagnose", min_free_mem_gib=18 if "oQ3e" in str(args.model) else 24) as lock:
        with pressure.window(True) as counters, monitor_wired(host["capacity_bytes"]) as wired:
            worker, watch = run_watched([sys.executable, *sys.argv], counters, wired)
    payload = (worker or {}).get("payload") or {}
    reasons = [watch["issue"]] if watch.get("issue") else []
    issue = pressure.assess(counters)[1]
    if issue and issue not in reasons:
        reasons.append(issue)
    if (issue := wired_issue(wired)) and issue not in reasons:
        reasons.append(issue)
    if not lock.get("finalized") or lock.get("swap_delta_mib", 1) > 0:
        reasons.append("invalid_lock")
    if worker is None:
        reasons.append("interrupted" if watch["launched"] else "not_launched")
    elif worker["returncode"] != 0 or not payload:
        if "worker_failed" not in reasons:
            reasons.append("worker_failed")
    elif args.probe != "idle" and (not payload.get("mapped_available") or
                                  not 0 < payload.get("peak_bytes", 0) <= host["capacity_bytes"] * 78 // 100):
        reasons.append("invalid_peak")
    for event in payload.get("events", []):
        if event.get("issue") and event["issue"] not in reasons:
            reasons.append(event["issue"])
    if payload.get("stopped") and payload["stopped"] not in reasons:
        reasons.append(payload["stopped"])
    lock_info = {key: lock.get(key) for key in ("finalized", "inherited", "swap_delta_mib", "free_mem_gib_start")}
    report = dict(lock=lock_info, probe=args.probe, nocache=args.nocache, diagnostic_only=True, deployment_approved=False,
                  parent_dont_write_bytecode=sys.dont_write_bytecode,
                  host=host, counters=counters, wired=wired, watch=watch, reasons=reasons, **payload)
    write_report(args.out, report)
    print(args.probe, reasons, counters)
    return int(bool(reasons))


if __name__ == "__main__":
    raise SystemExit(main())
