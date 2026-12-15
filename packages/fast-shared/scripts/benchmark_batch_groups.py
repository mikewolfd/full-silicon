"""Measure cold Gemma 4 worker processes inside one fast-worker bench reservation.

Each arm runs four ordered chunks at the selected width. A fresh process handles
each group. ABBA pairs adjacent runs, as in scripts/benchmark_outcomes.py.
Cold latency covers launch through the first published group. This program
does not submit nested jobs or measure interactive traffic or scheduler delay.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

from fast_shared.bench import (
    check_uma_headroom, is_gpu_lock_inherited, read_process_rusage_v6, run_isolated_json_worker,
)
from fast_shared.worker_hooks import safe_wired_limit_bytes_from_env

WIDTHS = (1, 2, 4, 8, 16, 32)
BUCKETS = (8, 16, 24, 36, 48)
OPTIONS = dict(max_tokens=12, temperature=0, seed=42, mode="gpu", speculative=False, kv_i8=False)
SCRIPT = Path(__file__).resolve()


def _peak_bytes():
    # Darwin's lifetime physical footprint and resident high-water mark overlap.
    # Use the larger counter, never their sum. Include mapped file pages via RSS.
    usage = read_process_rusage_v6(os.getpid())
    if not usage or not usage["lifetime_max_phys_footprint_bytes"]:
        raise RuntimeError("Missing physical footprint measurement")
    return max(usage["lifetime_max_phys_footprint_bytes"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class MeasuredEngine:
    """Worker factory. Record actual rows entering slot prefill and engine lifetime."""

    _delegates_generation = True

    def __init__(self, proof, model_dir, **cache):
        start = perf_counter()
        from fast_gemma4.engine import FastGemma4Engine

        imported = perf_counter()
        self.engine = FastGemma4Engine(model_dir=model_dir, local_files_only=True, warmup=False,
                                       default_mode="gpu", **(cache or {"prefix_cache_mb": 0}))
        loaded = perf_counter()
        self.path = Path(proof)
        self.proof = dict(pid=os.getpid(), load_s=loaded - start, import_s=imported - start,
                          init_s=loaded - imported, prefills=[], calls=[])
        self.disk = getattr(self.engine, "prefix_disk_store", None)
        if cache.get("prefix_disk_dir") and self.disk is None:
            self.engine.close()
            raise RuntimeError("Requested disk cache is unavailable")
        if self.disk is not None:
            self._observe_restores(self.engine.prefix_tree)
        prefill = self.engine.model.prefill_slots_lazy_lg

        def observe(suffixes, slots, *args, **kwargs):
            if len(suffixes) != len(set(slots)):
                raise RuntimeError("Slot count differs from admitted requests")
            self.proof["prefills"][-1].append(len(suffixes))
            return prefill(suffixes, slots, *args, **kwargs)

        self.engine.model.prefill_slots_lazy_lg = observe

    def _observe_restores(self, tree):
        # A segment read may be discarded, or only part of a match may come
        # from disk. Count the actual chunks accepted by PrefixTree.record.
        # Keep only their identities so the observer never pins model buffers.
        get, record = self.disk.get, tree.record
        self._reads = set()

        def read(*args, **kwargs):
            segment = get(*args, **kwargs)
            if segment is not None:
                self._reads.update(map(id, segment.chunks))
            return segment

        def accepted(match, *, restored, **kwargs):
            result = record(match, restored=restored, **kwargs)
            if restored:
                count = sum(id(chunk) in self._reads for chunk in match.chunks)
                self.proof["calls"][-1]["restored_tokens"] += count * tree.chunk_tokens
            self._reads.clear()
            return result

        self.disk.get, tree.record = read, accepted

    def generate_batch(self, prompts, **kwargs):
        from fast_shared.serving_options import checked_kwargs

        kwargs = checked_kwargs(self.engine.generate_batch, kwargs)
        self.proof["prefills"].append([])
        call = dict(restored_tokens=0, disk_hit_delta=0)
        self.proof["calls"].append(call)
        if self.disk is not None:
            self._reads.clear()
            before = self.disk.disk_hits
        result = self.engine.generate_batch(prompts, **kwargs)
        if self.disk is not None:
            call["disk_hit_delta"] = self.disk.disk_hits - before
            if result.stats["prefix_disk"]["disk_hits"] != self.disk.disk_hits:
                raise RuntimeError("Inconsistent disk telemetry")
        return result

    def close(self):
        start = perf_counter()
        self.engine.close()
        self.proof.update(close_s=perf_counter() - start, peak_bytes=_peak_bytes())
        # A failed close cannot create a proof. Duplicate opens cannot overwrite it.
        with self.path.open("x") as handle:
            json.dump(self.proof, handle)


def workload(width, mixed=False):
    """Use an exact numeric answer. The mixed set also has a partial last call."""
    chunks = []
    for i in range(4):
        rows = []
        for j in range(max(1, width // 2) if mixed and i == 3 else width):
            value = 42
            code = "print(6 * 7)"
            if mixed and i in (1, 3):
                value = 10 + j + 2 * i
                code = "# Python example\n" * (4 * (j % 8)) + f"print({value})"
            prompt = f"Python code:\n{code}\nWhat does this print? Answer only the number."
            rows.append(([{"role": "user", "content": prompt}], str(value)))
        chunks.append(rows)
    return chunks


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _swap_mib():
    # Unlike a missing sample, zero is a valid measurement.
    text = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used\s*=\s*([0-9.]+)([KMG])", text)
    if not match:
        raise RuntimeError("Cannot verify swap usage")
    return float(match[1]) * {"K": 1/1024, "M": 1, "G": 1024}[match[2]]


def launch(chunks, model_dir, width, **cache):
    sizes = [len(chunk) for chunk in chunks]
    with tempfile.TemporaryDirectory() as tmp:
        source, target, proof = (Path(tmp) / name for name in ("in.json", "out.json", "proof.json"))
        payload = dict(kind="chat", factory="benchmark_batch_groups:MeasuredEngine",
                       factory_kwargs=dict(proof=str(proof), model_dir=str(model_dir), **cache),
                       prompts=[p for chunk in chunks for p, _ in chunk],
                       gen_kwargs={**OPTIONS, "batch_size": width})
        if len(chunks) > 1:
            payload["chunk_sizes"] = sizes
        source.write_text(json.dumps(payload))
        mode = "--run-batch-group" if len(chunks) > 1 else "--run-batch-chunk"
        result = run_isolated_json_worker(
            [sys.executable, "-m", "fast_shared.worker_bridge", mode, "--input", str(source)],
            worker_out_arg="--output", worker_out_file=target,
            env={"PYTHONPATH": os.pathsep.join(filter(None, [str(SCRIPT.parent), os.getenv("PYTHONPATH")]))},
            timeout_sec=120,
        )
        if result["status"] != "ok":
            print(result["stderr_tail"], file=sys.stderr)
            raise RuntimeError(f"Worker {result['status']} with exit {result['returncode']}")
        return result["payload"], json.loads(proof.read_text())


def _loads(jobs):
    """Count engine instances separately from calls, rows and worker launches."""
    return dict(engine_loads=len(jobs), engine_calls=sum(len(j["calls"]) for j in jobs),
                load_s=sum(j["load_s"] for j in jobs))


def _cache_counts(stats, calls):
    if len(stats) != len(calls):
        raise RuntimeError("Incomplete cache probe")
    for row, call in zip(stats, calls):
        cached, restored, delta = row["prefix_reused_tokens"], call["restored_tokens"], call["disk_hit_delta"]
        if (any(type(n) is not int or n < 0 for n in (cached, restored, delta))
                or restored > cached or (restored and not delta)):
            raise RuntimeError("Invalid cache counters")
    return dict(cached_tokens=[row["prefix_reused_tokens"] for row in stats],
                restored_tokens=[c["restored_tokens"] for c in calls],
                disk_hit_delta=[c["disk_hit_delta"] for c in calls],
                disk_hits=[row.get("prefix_disk", {}).get("disk_hits", 0) for row in stats])


def cache_probe(model_dir, limit):
    """Compare equal admission demand in four cold children vs one primed process."""
    code = "".join(f"VALUE_{i} = {i}\n" for i in range(320))
    prompt = f"Python code:\n{code}\nprint(6 * 7)\nWhat does this print? Answer only the number."
    changed = prompt.replace("VALUE_0", "FIRST")
    before = _swap_mib()
    children, reference = [], None
    # The observations used to decide admission may live only in memory.
    # Each reader below is a new process, including the two post-primer reads.
    cases = [
        ("disabled", None, [prompt]),
        *((f"singleton_{i}", "single", [prompt]) for i in range(1, 5)),
        ("singleton_reuse", "single", [prompt, changed]),
        ("admit", "primed", [prompt] * 4),
        ("reuse", "primed", [prompt, changed]),
        ("isolated", "isolated", [prompt]),
    ]
    with tempfile.TemporaryDirectory() as directory:
        for label, storage, texts in cases:
            if check_uma_headroom(6.0) is None:
                raise RuntimeError("Missing memory measurement")
            options = {} if not storage else dict(prefix_disk_dir=str(Path(directory) / storage),
                                                   prefix_disk_budget_mb=512)
            chunks = [[([{"role": "user", "content": text}], "42")] for text in texts]
            start = perf_counter()
            result, proof = launch(chunks, model_dir, 1, **options)
            elapsed = perf_counter() - start
            stats = result.get("chunk_stats", [result["stats"]])
            if len(result["items"]) != len(texts) or len(stats) != len(texts):
                raise RuntimeError("Incomplete cache probe")
            counts = _cache_counts(stats, proof["calls"])
            cold = label in {"disabled", "singleton_1", "admit", "isolated"}
            for i, text in enumerate(texts):
                if (text == changed or (cold and i == 0)) and (
                    counts["cached_tokens"][i] or counts["disk_hit_delta"][i]
                ):
                    raise RuntimeError("Unexpected cache sharing")
            for item in result["items"]:
                if reference is None:
                    reference = item["token_ids"]
                if not reference or item["text"].strip() != "42" or item["token_ids"] != reference:
                    raise RuntimeError("Cache result differs from cold answer")
            peak = _peak_bytes() + proof["peak_bytes"]
            if peak > limit or _swap_mib() > before:
                raise RuntimeError("Unsafe cache probe")
            children.append(dict(label=label, **proof, **counts, elapsed_s=elapsed, estimated_peak_bytes=peak))
    if len({c["pid"] for c in children}) != len(children):
        raise RuntimeError("Unexpected process reuse")
    by_label = {c["label"]: c for c in children}
    return dict(children=children, **_loads(children),
                singleton_reuse_observed=by_label["singleton_reuse"]["restored_tokens"][0] >= 2048,
                reuse_observed=by_label["reuse"]["restored_tokens"][0] >= 2048, qualified=False)


def trial(chunks, group, model_dir, width):
    jobs, rows = [], []
    available = check_uma_headroom(5.0, label="Gemma 4 group comparison")
    if available is None:
        raise RuntimeError("Missing UMA measurement")
    before = _swap_mib()
    start = perf_counter()
    for offset in range(0, len(chunks), group):
        part = chunks[offset:offset + group]
        payload, job = launch(part, model_dir, width)
        job["published_s"] = perf_counter() - start
        stats = payload.get("chunk_stats", [payload["stats"]])
        sizes = [len(c) for c in part]
        job["admitted"] = sizes
        if (job["prefills"] != [[n] for n in sizes] or len(job["calls"]) != len(sizes)
                or [s["docs"] for s in stats] != sizes
                or len(payload["items"]) != sum(sizes)):
            raise RuntimeError(f"Admission mismatch: expected {sizes}, got {job['prefills']}")
        job["stats"] = [{k: s[k] for k in ("docs", "mode_used", "kv_i8", "rolling", "prompt_tokens",
                                          "prefill_sec", "decode_sec", "completion_tokens",
                                          "prefix_reused_tokens", "peak_gb")} for s in stats]
        jobs.append(job)
        for item, (_, ref) in zip(payload["items"], (r for c in part for r in c), strict=True):
            rows.append(dict(text=item["text"], reference=ref, finish=item["finish_reason"],
                             ids=item["token_ids"], correct=item["text"].strip() == ref))
    elapsed = perf_counter() - start
    swap = _swap_mib() - before
    peak = _peak_bytes() + max(j["peak_bytes"] for j in jobs)
    valid = (all(r["correct"] for r in rows) and len({j["pid"] for j in jobs}) == len(jobs)
             and all(s["mode_used"] == "gpu" and not s["kv_i8"] and not s["prefix_reused_tokens"]
                     for job in jobs for s in job["stats"]))
    return dict(group=group, configured_width=width, jobs=jobs, **_loads(jobs), rows=rows, valid=valid, peak_bytes=peak,
                cold_s=jobs[0]["published_s"], elapsed_s=elapsed, swap_delta_mib=swap,
                available_gib=available, correct_per_s=sum(r["correct"] for r in rows) / elapsed)


def compare(runs, pilot=None):
    from fast_shared.outcome_eval.metrics import compute_paired_se

    # Alternating pairs avoid assigning the first position to one arm every time.
    groups = [r["group"] for r in runs]
    if len(runs) < 4 or len(runs) % 4 or groups[1] not in (2, 4) or groups != [1, groups[1], groups[1], 1] * (len(runs)//4):
        raise ValueError("Expected complete matched ABBA blocks")
    if pilot is not None and [r["group"] for r in pilot] != groups[:2]:
        raise ValueError("Pilot groups must match the measured comparison")
    # Only the timed pairs contribute to speed. Include pilots in every safety
    # and accuracy check, anchored to the first ungrouped cold result.
    samples = [*(pilot or ()), *runs]
    a, b = ([r for r in runs if r["group"] == n] for n in groups[:2])
    baseline = [r["correct_per_s"] for r in a]
    candidate = [r["correct_per_s"] for r in b]
    paired = compute_paired_se(baseline, candidate)
    gain = statistics.mean(candidate) / statistics.mean(baseline) - 1 if any(baseline) else None

    def p95(arm):
        return sorted(r["cold_s"] for r in arm)[math.ceil(len(arm)*.95)-1]

    cold = p95(b) / p95(a) - 1
    peaks = [max(r["peak_bytes"] for r in samples if r["group"] == g) for g in groups[:2]]
    fit = [[gb for gb in BUCKETS if peak <= gb * 10**9 * 80 // 100] for peak in peaks]
    gates = dict(parity=all(r["valid"] and r["rows"] == samples[0]["rows"] for r in samples),
                 no_swap=all(r["swap_delta_mib"] <= 0 for r in samples),
                 gain=gain is not None and gain >= .10 and paired["ci95_low"] > 0,
                 cold=cold <= .05, memory=all(fit))
    gates["repeats"] = len(a) >= 4
    return dict(gates=gates, valid=gates["parity"] and gates["no_swap"], screen_passed=all(gates.values()),
                gain=gain, paired_correct_per_s=paired, peak_is_estimate=True,
                cold_p95_s=[p95(a), p95(b)], cold_change=cold, peak_bytes=peaks, fitting_gb=fit)


def _source_digest():
    """Hash the selected Python sources even in a bundle with no Git metadata."""
    root = SCRIPT.parents[3] / "packages"
    files = {}
    for package in ("fast_shared", "fast_gemma4", "fast_worker"):
        src = root / package.replace("_", "-") / "src" / package
        spec = importlib.util.find_spec(package)
        if not spec or not spec.origin or Path(spec.origin).resolve() != src / "__init__.py":
            raise RuntimeError(f"Unexpected import source for {package}")
        for path in src.rglob("*.py"):
            files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _digest(files)


def manifest(model_dir, tokenizer):
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise RuntimeError("Missing staged weights")
    hashes = {}
    for path in [*files, model_dir / "config.json", tokenizer]:
        with path.open("rb") as f:
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    harness_sha = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SCRIPT.parent, text=True,
                                           stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = f"script-sha256:{harness_sha}"
    return dict(files=hashes, generation=OPTIONS, python=platform.python_version(),
                harness_sha256=harness_sha, source_sha256=_source_digest(),
                safe_wired_limit_bytes=safe_wired_limit_bytes_from_env(),
                host_bytes=int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
                chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                os=platform.mac_ver()[0], mlx=importlib.metadata.version("mlx"),
                revision=revision,
                job=os.environ["FAST_WORKER_JOB_ID"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=[1])
    parser.add_argument("--groups", nargs="+", type=int, choices=(2, 4), default=[2, 4])
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--cache-probe", action="store_true")
    parser.add_argument("--rounds", type=int, help="Number of complete ABBA blocks after pilot")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not os.getenv("FAST_WORKER_JOB_ID") or not is_gpu_lock_inherited():
        parser.error("Run under a fast-worker bench reservation")
    if args.rounds is not None and args.rounds < 1:
        parser.error("Need at least one ABBA block")
    from fast_gemma4.paths import resolve_paths

    paths = resolve_paths()
    model = paths.resolve_model_dir(local_files_only=True)
    report = dict(environment=manifest(model, paths.resolve_tokenizer_json(model)),
                  width_scope="Admitted slots. Prefill microbatches and active decode width are unmeasured.",
                  scope="Isolated worker process through publication. Excludes scheduler and interactive traffic.",
                  memory="Estimate from separate lifetime peaks of driver and largest sequential child. "
                         "Each uses the larger of RSS and physical footprint.",
                  workload="mixed" if args.mixed else "uniform", cases=[], complete=False, valid=False)
    env = report["environment"]
    limit = env["host_bytes"] * 80 // 100
    if env["safe_wired_limit_bytes"] is not None:
        limit = min(limit, env["safe_wired_limit_bytes"])
    env["memory_limit_bytes"] = limit

    def save():
        stage = args.out.with_suffix(".partial")
        stage.write_text(json.dumps(report, allow_nan=False))
        stage.replace(args.out)

    def measure(case, phase, size):
        record = trial(chunks, size, model, width)
        case[phase].append(record)
        save()
        if record["swap_delta_mib"] > 0 or record["peak_bytes"] > limit:
            raise RuntimeError("Swap growth or memory limit exceeded")

    try:
        if args.cache_probe:
            report["workload"] = "private_disk_cache"
            report["probe"] = cache_probe(model, limit)
            report["complete"] = report["valid"] = True
            print(json.dumps(report["probe"]), flush=True)
            return
        for width in args.widths:
            chunks = workload(width, args.mixed)
            for group in args.groups:
                case = dict(width=width, group=group, inputs_sha256=_digest(chunks), pilot=[], trials=[])
                report["cases"].append(case)
                for g in [1, group]:
                    measure(case, "pilot", g)
                a, b = case["pilot"]
                case["pilot_passed"] = a["valid"] and b["valid"] and a["rows"] == b["rows"]
                print(json.dumps(dict(width=width, group=group, pilot_passed=case["pilot_passed"],
                                      pilot_correct_per_s=[a["correct_per_s"], b["correct_per_s"]])), flush=True)
                if args.pilot_only or not case["pilot_passed"]:
                    continue
                # Freeze a larger repeat count when pilot cold process times vary widely.
                baseline = case["pilot"][0]["jobs"]
                times = [b["published_s"] - a for b, a in zip(baseline, [0] + [j["published_s"] for j in baseline[:-1]])]
                case["blocks"] = args.rounds or (4 if statistics.stdev(times) > .1 * statistics.mean(times) else 2)
                save()
                for g in [1, group, group, 1] * case["blocks"]:
                    measure(case, "trials", g)
                case["comparison"] = compare(case["trials"], case["pilot"])
                print(json.dumps({"width": width, "group": group, **case["comparison"]}), flush=True)
        report["complete"] = True
        report["valid"] = all(c["pilot_passed"] and (args.pilot_only or c["comparison"]["valid"])
                              for c in report["cases"])
    finally:
        save()
    if not report["valid"]:
        raise SystemExit("Pilot or timed trial failed validation. See individual recorded outputs.")


if __name__ == "__main__":
    main()
