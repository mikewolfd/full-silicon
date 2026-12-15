"""Workload-oriented vpack searches, with quality gates before selection."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from bench_vpack_matrix import check_row, unit

PQ = "pq4d_c16"
ROOT = Path.home() / ".cache/fast-silicon"
COHERE = "msmarco_cohere_v3_100k_dev1k_v1"
MILLION = "vc72_msmarco_cohere_1m"
MEMORY_BUCKETS_GB = (8, 16, 24, 36, 48)
# Minimum recall, p95 limit per call (ms), primary objective.
TARGETS = {
    "interactive": (0.98, 1, "p50_ms"),
    "local_rag": (0.99, 5, "p50_ms"),
    "agent_memory": (0.99, 1, "append_ms"),
    "vocabulary": (0.999, 2, "correct_first"),
    "hybrid": (0.99, 20, "dev_ndcg"),
    "web_search": (0.99, 20, "dev_ndcg"),
    "bulk": (0.99, None, "qps"),
    "offline": (0.95, 10, "bytes"),
    "filtered": (0.99, 5, "p50_ms"),
    "filtered_fast": (0.99, 5, "p50_ms"),
    "high_precision": (0.999, 50, "recall"),
    "high_precision_maxsim": (0.999, 50, "recall"),
    "large": (0.95, 20, "p50_ms"),
}
GROUPS = (
    "selector",
    "large_ivf",
    "large_tune",
    "large_scan",
    "large_disk",
    "dense",
    "bulk",
    "filtered",
    "memory",
    "vocabulary",
    "hybrid",
    "sparse",
    "precision",
)


def peak_rss_bytes() -> int:
    val = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return val if sys.platform == "darwin" else val * 1024


def memory_bucket_fits(peak_bytes: int, pct: int = 80) -> dict[str, object]:
    fitting = [gb for gb in MEMORY_BUCKETS_GB if int(peak_bytes) <= gb * 1_000_000_000 * pct // 100]
    return dict(
        policy_pct=pct,
        peak_bytes=int(peak_bytes),
        smallest_fit_gb=fitting[0] if fitting else None,
        fitting_buckets_gb=fitting,
    )


def arguments(p):
    p.add_argument("--group", choices=(*GROUPS, "report", "list"), required=True)
    p.add_argument("--root", type=Path, default=ROOT, help="Parent of the vpack fixture directories")
    p.add_argument("--metal", action="store_true")
    p.add_argument(
        "--require-native-ivf",
        action="store_true",
        help="Reject IVF runs unless both native scan and FP16 refinement execute",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("result.json"))
    p.add_argument("--inputs", nargs="+", type=Path, help="Group JSON files to combine with --group report")
    p.add_argument("--labels", type=Path, default=Path(__file__).with_name("bench_vpack_fiqa.json"))
    p.add_argument("--legal", type=Path)
    p.add_argument(
        "--sparseup-model",
        type=Path,
        default=None,
        help="SPARSEUP-v2 model directory (config.json, tokenizer.json, model.safetensors); auto-discovers HF cache if omitted",
    )
    p.add_argument(
        "--sparseup-weights",
        type=Path,
        default=None,
        help="Optional explicit SPARSEUP-v2 checkpoint (.safetensors) override",
    )
    p.add_argument(
        "--sparseup-profiles",
        type=str,
        default=None,
        help="Comma-separated SPARSEUP-v2 profiles for --group sparse (default: e8_3b,bf16 on --metal; e8_3b,fp32 on CPU)",
    )
    p.add_argument(
        "--sparseup-max-docs",
        type=int,
        default=0,
        help="Optional cap on FiQA passages for quick --group sparse smoke runs (0 = full 50,000 corpus)",
    )


def fingerprint(arr):
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()


def cohere(root, large=False):
    base = root / COHERE
    folder = root / MILLION if large else base
    docs = np.load(folder / "corpus.npy", mmap_mode="r")
    q = np.load(base / "queries.npy")
    truth = np.load(folder / "gt_ids.npy")[:, :10]
    if (
        docs.shape != (1000000 if large else 100000, 1024)
        or q.shape != (1000, 1024)
        or truth.shape != (1000, 10)
    ):
        raise ValueError("Unexpected MS MARCO fixture")
    # The cached neighbors were computed on these exact source files.
    hashes = json.loads((base / "meta.json").read_text())["sha256"]
    if large:
        hashes.update(json.loads((folder / "sha.json").read_text()))
    for path in (folder / "corpus.npy", folder / "gt_ids.npy", base / "queries.npy"):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hashes[path.name]:
                raise ValueError("MS MARCO input checksum mismatch")
    return docs, q, truth


def assess(ids, scores, truth, mask):
    if ids.shape != truth.shape or scores.shape != ids.shape:
        raise ValueError("Unexpected result shape")
    hits = []
    for row, sc, gt in zip(ids, scores, truth, strict=True):
        checked = check_row(list(zip(row, sc, strict=True)), len(gt), mask, -np.inf)
        hits.append(len(set(checked).intersection(gt)))
    return dict(
        hits=sum(hits),
        slots=truth.size,
        recall=sum(hits) / truth.size,
        worst_misses=truth.shape[1] - min(hits),
        missed_queries=sum(h < truth.shape[1] for h in hits),
        ids_sha256=fingerprint(ids.astype("<i8")),
        scores_sha256=fingerprint(scores.astype("<f8")),
    )


def source_digest():
    """Bundle jobs may lack Git metadata. Hash the actual Python and embedded kernel sources."""
    import fast_search
    import fast_shared

    shared_root = Path(fast_shared.__file__).parent
    search_root = Path(fast_search.__file__).parent
    digest = hashlib.sha256()
    paths = [
        Path(__file__),
        Path(__file__).with_name("bench_vpack_matrix.py"),
        *sorted(search_root.rglob("*.py")),
        *sorted(shared_root.rglob("*.py")),
    ]
    for path in paths:
        if path.is_relative_to(shared_root):
            name = Path("fast_shared") / path.relative_to(shared_root)
        elif path.is_relative_to(search_root):
            name = Path("fast_search") / path.relative_to(search_root)
        else:
            name = Path(path.name)
        digest.update(str(name).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


_NATIVE_IVF = ("pq4d_c16_ivf_batch_topk_fastscan", "rerank_dense_fp16_candidates_fast")
_NATIVE_IVF_SCANS = ("pq4d_c16_ivf_batch_topk_fastscan", "ivf_soar_batch_topk_fast")
_NATIVE_LIB_CHECKED = {
    *_NATIVE_IVF,
    "pq4d_c16_topk_dense_fastscan",
    "ivf_soar_batch_topk_fast",
    "ivf_count_allowed_per_list_fast",
    "warp_select_route_batch_fast",
    "topk_osq_2b_fastscan",
    "topk_osq_4b_fast",
    "_score_native",
}
_TRACKED = {
    *_NATIVE_LIB_CHECKED,
    "pq4d_c16_search_topk_fastscan",
    "_score_dense_subset_cpu",
    "hist11_fp16bin_topk_f32_metal",
    "rerank_dense_fp16_batch_metal",
    "rerank_dense_fp16_metal",
    "fp16_maxsim_rerank_candidates_fast",
    "rabitq_siftmax_maxsim_topk_fast",
    "adaptive_dense_fp16_rerank_fast",
    "adaptive_packed10_rerank_fast",
    "adaptive_grouped9_rerank_fast",
    "adaptive_maxsim_fp16_rerank_fast",
    "adaptive_disk_fp16_rerank_fast",
    "rerank_adaptive",
    "rerank_fixed",
    "search_ivfpq4d_metal",
    "get_bm25_maxscore_lib",
}


def trace_dispatch(fn, block):
    """Observe the first quality block without replacing cached functions or timing the hook."""
    counts = {}

    def observe(frame, event, result):
        name = frame.f_code.co_name
        if event != "return" or name not in _TRACKED:
            return
        if result is None:
            name += ":declined"
        elif name in _NATIVE_LIB_CHECKED:
            # These wrappers also support a NumPy path. A wrapper call alone is insufficient.
            has_lib = frame.f_locals.get("lib") is not None or frame.f_locals.get("native_lib") is not None
            name += ":native" if has_lib else ":fallback"
        counts[name] = counts.get(name, 0) + 1

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        output = fn(block)
    finally:
        sys.setprofile(previous)
    return output, counts


def measure(fn, q, truth, mask, width, repeats, *, require_native_ivf=False):
    """Check all rows outside timing. Use equal, full-width blocks for the latency sample."""
    ids = []
    scores = []
    for j in range(0, len(q), width):
        block = q[j : j + width]
        if j == 0:
            (rows, sc), dispatch = trace_dispatch(fn, block)
            if require_native_ivf:
                has_scan = any(dispatch.get(name + ":native") for name in _NATIVE_IVF_SCANS)
                has_rr = bool(dispatch.get("rerank_dense_fp16_candidates_fast:native"))
                if not (has_scan and has_rr):
                    raise RuntimeError(f"Expected native IVF scan and FP16 refinement, observed {dispatch}")
        else:
            rows, sc = fn(block)
        ids.append(np.atleast_2d(rows))
        scores.append(np.atleast_2d(sc))
    quality = assess(np.concatenate(ids), np.concatenate(scores), truth, mask)
    # Same deterministic query sample for competing settings at each width.
    count = min(len(q) // width, max(1, 256 // width))
    if not count:
        raise ValueError("At least one complete batch required")
    chosen = np.random.default_rng(827).permutation(len(q) // width)[:count] * width
    blocks = [q[j : j + width] for j in chosen]
    samples = []
    for i in range(repeats):
        for block in blocks if i % 2 == 0 else reversed(blocks):
            t = perf_counter_ns()
            fn(block)
            samples.append((perf_counter_ns() - t) / 1e6)
    return dict(
        quality,
        dispatch=dispatch,
        batch=width,
        requested_batch=width,
        admitted_batch=width,
        observed_active_batch=width,
        **timing(samples, width),
    )


def timing(times, width=1):
    return dict(
        calls=len(times),
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        p99_ms=float(np.percentile(times, 99)) if len(times) >= 100 else None,
        qps=1000 * len(times) * width / sum(times),
    )


def objective(profile, row):
    metric = TARGETS[profile][2]
    value = row[metric]
    return -value if metric in ("correct_first", "qps", "recall", "dev_ndcg") else value


def tradeoffs(rows):
    """Show additional choices when a workload can trade recall, latency, or size for its objective."""
    groups = {}
    for row in rows:
        if not row.get("checks", True):
            continue
        for profile in row["profiles"]:
            label = f"filtered_{row['allowed']}" if profile == "filtered" else profile
            cost = (objective(profile, row), -row["recall"], row["p95_ms"], row["bytes"])
            groups.setdefault(label, []).append((cost, row))

    result = {}
    for label, choices in groups.items():
        result[label] = [
            row
            for cost, row in choices
            if not any(
                other != cost and all(a <= b for a, b in zip(other, cost, strict=True)) for other, _ in choices
            )
        ]
    return result


def select(rows, profile, minimum=None):
    floor, limit, _ = TARGETS[profile]
    if minimum is not None:
        floor = minimum
    eligible = [
        r
        for r in rows
        if profile in r["profiles"]
        and r["recall"] >= floor
        and (limit is None or r["p95_ms"] < limit)
        and r.get("checks", True)
    ]
    return min(
        eligible, key=lambda r: (objective(profile, r), r["p50_ms"], -r["recall"], r["bytes"]), default=None
    )


def select_memory(rows, profile, minimum=None):
    floor, limit, _ = TARGETS[profile]
    if minimum is not None:
        floor = minimum
    eligible = [
        r
        for r in rows
        if profile in r["profiles"]
        and r["recall"] >= floor
        and (limit is None or r["p95_ms"] < limit)
        and r.get("checks", True)
    ]
    return min(
        eligible, key=lambda r: (r["bytes"], r["p50_ms"], -r["recall"]), default=None
    )


def _write_normalized_fp16_chunks(path: Path, docs: np.ndarray, *, chunk_rows: int = 100_000) -> int:
    """Stream L2-normalized FP16 vectors to disk without materializing a full 1M FP16 matrix in RAM."""
    import fcntl
    from fast_search.vpack import l2_normalize_f32

    n_rows = int(docs.shape[0])
    total = 0
    with path.open("wb") as f:
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(f.fileno(), 48, 1)  # F_NOCACHE
            except OSError:
                pass
        for start in range(0, n_rows, chunk_rows):
            chunk = l2_normalize_f32(np.asarray(docs[start : start + chunk_rows], dtype=np.float32))
            raw = np.ascontiguousarray(chunk, dtype=np.float16).tobytes()
            f.write(raw)
            total += len(raw)
        f.flush()
    return total


def large(args, add):
    import gc
    from fast_search.backends import cpu as ck
    from fast_search.codecs.adaptive_rescore import AdaptiveDiskRerankStore, DEFAULT_ADAPTIVE_RESCORE_Z
    from fast_search.codecs.osq import OsqIndex
    from fast_search.vpack import CompressedVPackIndex, _rotate_query_cpu
    from fast_search.ivf import IVFPQ4DIndex

    docs, q, truth = cohere(args.root, True)
    mask = np.ones(len(docs), bool)

    if args.group == "large_disk":
        with TemporaryDirectory() as tmp:
            f16_path = Path(tmp) / "rerank_1m.f16"
            t_disk = perf_counter_ns()
            disk_bytes = _write_normalized_fp16_chunks(f16_path, docs)
            disk_write_s = (perf_counter_ns() - t_disk) / 1e9

            start = perf_counter_ns()
            index = CompressedVPackIndex.build(
                docs,
                codec=PQ,
                include_rerank_fp16=False,
                include_sigma_u8=True,
                use_metal=False,
            )
            sig_u8, sig_scale = index.ensure_sigma_u8()
            blocks = index._get_pq4d_fastscan_blocks()
            build_s = (perf_counter_ns() - start) / 1e9 + disk_write_s
            ram_bytes = int(index.total_nbytes)

            for mode in ("nocache_pread", "mmap_madvise"):
                with AdaptiveDiskRerankStore(f16_path, dim=int(docs.shape[1]), mode=mode) as store:
                    for depth in (128, 256):
                        for z_val in (None, DEFAULT_ADAPTIVE_RESCORE_Z):
                            for width in (1, 4, 16):

                                def disk_search(x, _depth=depth, _z=z_val, _store=store):
                                    q_norm = np.asarray(x, dtype=np.float32)
                                    nrm = np.linalg.norm(q_norm, axis=1, keepdims=True)
                                    q_u = q_norm / np.where(nrm > 0, nrm, 1.0)
                                    q_f16 = np.ascontiguousarray(q_u.astype(np.float16).astype(np.float32), dtype=np.float32)
                                    q_rot, q_sq, q_const = _rotate_query_cpu(q_u, index.mu_f32, index._r1_f32, index._r2_f32)
                                    cids, cest = ck.pq4d_c16_topk_dense_fastscan(
                                        q_rot,
                                        q_const,
                                        index.codebook_f32,
                                        blocks,
                                        index.scale_bias_f16,
                                        num_vectors=index.num_vectors,
                                        k=_depth,
                                        raw_codes=index.codes_u32,
                                        max_threads=4,
                                    )
                                    if _z is None:
                                        return _store.rerank_fixed(q_f16, cids, k=10, max_threads=4)
                                    return _store.rerank_adaptive(
                                        q_f16,
                                        cids,
                                        cest,
                                        sig_u8,
                                        sig_scale,
                                        q_norm=np.sqrt(q_sq).astype(np.float32),
                                        q_const=q_const,
                                        scale_bias_f16=index.scale_bias_f16,
                                        k=10,
                                        z=float(_z),
                                        max_threads=4,
                                    )

                                add(
                                    dict(
                                        codec=PQ,
                                        precision=f"disk_{mode}",
                                        disk_mode=mode,
                                        rescore_width_z=z_val,
                                        profiles=["large"],
                                        docs=len(docs),
                                        bytes=ram_bytes,
                                        ram_bytes=ram_bytes,
                                        disk_bytes=disk_bytes,
                                        build_s=build_s,
                                        depth=depth,
                                        nprobe=None,
                                        **measure(disk_search, q, truth, mask, width, args.repeats),
                                    )
                                )
        return

    if args.group in ("large_ivf", "large_tune"):
        if args.metal:
            from fast_search.backends.ivf_metal import MetalIVFIndex

            for m_codec in ("pq4d_c16", "gw1b_fwht"):
                start = perf_counter_ns()
                m_idx = MetalIVFIndex.build(docs, nlist=128, codec=m_codec, chunk_rows=8192, include_rerank_fp16=True)
                build_s = (perf_counter_ns() - start) / 1e9
                for rr_cpu in (True, False):
                    for probes in (16, 32, 64):
                        for depth in (64, 128, 256):
                            for width in (1, 4, 16):

                                def m_search(x, _p=probes, _d=depth, _rc=rr_cpu, _m=m_idx):
                                    return _m.search(
                                        x, top_k=10, nprobe=_p, rerank_k=_d, rerank_on_cpu=_rc, max_threads=4
                                    )[::-1]

                                add(
                                    dict(
                                        codec=f"metal_ivf_{m_codec}",
                                        precision="fp16",
                                        nlist=128,
                                        rerank_on_cpu=rr_cpu,
                                        profiles=["large"],
                                        docs=len(docs),
                                        bytes=int(m_idx.total_nbytes),
                                        build_s=build_s,
                                        depth=depth,
                                        nprobe=probes,
                                        **measure(m_search, q, truth, mask, width, args.repeats),
                                    )
                                )
                m_idx = None
                gc.collect()
            return

        variants = [
            (
                "baseline",
                dict(soar_lambda=0.0, soar_spill_frac=0.0, residual_mu_c=False),
                [(p, 256) for p in (32, 64, 96, 128)]
                if args.group == "large_ivf"
                else [(p, r) for p in (24, 28, 72, 80) for r in (64, 128)],
                (1, 16) if args.group == "large_ivf" else (1,),
            ),
            (
                "soar_mu_c",
                dict(soar_lambda=1.0, soar_spill_frac=0.25, residual_mu_c=True),
                [(p, r) for p in (16, 24, 32, 48, 64) for r in (64, 128, 256)]
                if args.group == "large_ivf"
                else [(p, r) for p in (12, 16, 20, 24, 32, 48, 56, 64) for r in (64, 128)],
                (1, 16) if args.group == "large_ivf" else (1, 4, 16),
            ),
        ]
        for tag, build_kw, settings, widths in variants:
            start = perf_counter_ns()
            index = IVFPQ4DIndex.build(docs[:100000], nlist=128, max_threads=4, **build_kw)
            for j in range(100000, len(docs), 100000):
                index.append(docs[j : j + 100000])
            if index.num_docs != len(docs):
                raise ValueError("Incomplete IVF index")
            build_s = (perf_counter_ns() - start) / 1e9
            config = dict(
                codec="ivf_pq4d" if tag == "baseline" else "ivf_pq4d_soar",
                precision="fp16",
                nlist=128,
                training_prefix=100000,
                **build_kw,
            )
            for probes, depth in settings:
                for width in widths:

                    def ivf_search(x, _idx=index, _p=probes, _d=depth):
                        return _idx.search(x, top_k=10, nprobe=_p, rerank_k=_d, max_threads=4)[::-1]

                    add(
                        dict(
                            config,
                            profiles=["large"],
                            docs=len(docs),
                            bytes=int(index.total_nbytes),
                            build_s=build_s,
                            depth=depth,
                            nprobe=probes,
                            **measure(
                                ivf_search,
                                q,
                                truth,
                                mask,
                                width,
                                args.repeats,
                                require_native_ivf=bool(args.require_native_ivf and probes < 128),
                            ),
                        )
                    )
            index.close()
            index = None
            gc.collect()
        return

    # large_scan (CPU or --metal)
    if args.metal:
        for prec, depths in [("fp16", (64, 128, 256)), ("grouped9", (64, 128))]:
            start = perf_counter_ns()
            index = CompressedVPackIndex.build(docs, codec=PQ, rerank_precision=prec, use_metal=False)
            build_s = (perf_counter_ns() - start) / 1e9
            rr_modes = (True, False) if prec == "fp16" else ("auto",)
            for rr_cpu in rr_modes:
                for depth in depths:
                    for width in (1, 4, 16):

                        def m_scan(x, _idx=index, _d=depth, _rc=rr_cpu):
                            return _idx.search_dense(
                                x, k=10, rerank_top_r=_d, use_metal=True, rerank_on_cpu=_rc, max_threads=4
                            )

                        add(
                            dict(
                                codec=PQ,
                                precision=prec,
                                rerank_on_cpu=rr_cpu,
                                profiles=["large"],
                                docs=len(docs),
                                bytes=int(index.total_nbytes),
                                build_s=build_s,
                                depth=depth,
                                nprobe=None,
                                **measure(m_scan, q, truth, mask, width, args.repeats),
                            )
                        )
            index = None
            gc.collect()
        return

    # CPU large_scan: grouped9 baseline + adaptive grouped9 + zero-rerank OSQ-4b/OSQ-2b
    start = perf_counter_ns()
    index = CompressedVPackIndex.build(
        docs, codec=PQ, rerank_precision="grouped9", include_sigma_u8=True, use_metal=False
    )
    build_s = (perf_counter_ns() - start) / 1e9
    for depth in (32, 64, 128, 256, 512):
        for z_val in (None, 2.5) if depth in (64, 128, 256) else (None,):
            for width in (1, 16) if depth in (64, 128, 256) else (1,):

                def g9_scan(x, _idx=index, _d=depth, _z=z_val):
                    return _idx.search_dense(
                        x, k=10, rerank_top_r=_d, use_metal=False, max_threads=4, rescore_width_z=_z
                    )

                add(
                    dict(
                        codec=PQ,
                        precision="grouped9",
                        rescore_width_z=z_val,
                        profiles=["large"],
                        docs=len(docs),
                        bytes=int(index.total_nbytes),
                        build_s=build_s,
                        depth=depth,
                        nprobe=None,
                        **measure(g9_scan, q, truth, mask, width, args.repeats),
                    )
                )
    index = None
    gc.collect()

    for osq_codec in ("osq_4b", "osq_2b"):
        start = perf_counter_ns()
        oidx = OsqIndex.build(docs, codec=osq_codec, include_rerank_fp16=False, max_threads=4)
        build_s = (perf_counter_ns() - start) / 1e9
        for width in (1, 16):

            def osq_scan(x, _o=oidx):
                return _o.search_dense(x, k=10, use_rerank=False, max_threads=4)

            add(
                dict(
                    codec=osq_codec,
                    precision="none",
                    profiles=["large"],
                    docs=len(docs),
                    bytes=int(oidx.total_nbytes),
                    build_s=build_s,
                    depth=10,
                    nprobe=None,
                    **measure(osq_scan, q, truth, mask, width, args.repeats),
                )
            )
        oidx = None
        gc.collect()


def select_all(rows):
    """Compare only like workloads, including each allowed-set size separately."""
    results = {}
    for profile in TARGETS:
        cases = [r for r in rows if profile in r["profiles"]]
        if not cases:
            continue
        if profile == "filtered":
            for n in sorted({r["allowed"] for r in cases}):
                results[f"filtered_{n}"] = select([r for r in cases if r["allowed"] == n], profile)
        else:
            results[profile] = select(cases, profile)
        if profile == "large":
            results["large_99"] = select(cases, profile, 0.99)
    return results


def select_all_memory(rows):
    """Lowest-byte qualified configuration meeting recall and latency floors per workload."""
    results = {}
    for profile in TARGETS:
        cases = [r for r in rows if profile in r["profiles"]]
        if not cases:
            continue
        if profile == "filtered":
            for n in sorted({r["allowed"] for r in cases}):
                results[f"filtered_{n}"] = select_memory([r for r in cases if r["allowed"] == n], profile)
        else:
            results[profile] = select_memory(cases, profile)
        if profile == "large":
            results["large_99"] = select_memory(cases, profile, 0.99)
    return results


def compare(paths):
    """Rank only measured candidates. Keep missing and failed profiles distinct."""
    by_chip = {}
    unverified = []
    sources = set()
    for path in paths:
        run = json.loads(path.read_text())
        worker = run.get("worker", {})
        if not {"cores", "quiesce_mode", "exit_code"} <= worker.keys():
            unverified.append(path.name)
        if (
            run["threads"] != 4
            or worker.get("cores", 4) != 4
            or worker.get("quiesce_mode", "headroom") != "headroom"
            or worker.get("exit_code", 0)
        ):
            raise ValueError(f"Expected successful four-thread headroom run in {path.name}")
        host = run["host"]["chip"]
        sources.add(run.get("source_sha256") or run["host"].get("commit") or "unknown")
        if "unknown" in sources and len(paths) > 1:
            raise ValueError("Cannot pool unversioned runs. Supply a verified source hash or commit.")
        if len(sources) > 1:
            raise ValueError("Cannot rank different vpack source versions together")
        for row in run["rows"]:
            by_chip.setdefault(host, []).append(dict(row, source=path.name))
    result = {}
    for host, rows in by_chip.items():
        present = {p for row in rows for p in row["profiles"]}
        peak_b = max((int(r.get("peak_rss_bytes") or r.get("bytes") or 0) for r in rows), default=0)
        result[host] = dict(
            selected=select_all(rows),
            memory_selected=select_all_memory(rows),
            tradeoffs=tradeoffs(rows),
            missing=sorted(set(TARGETS) - present),
            devices=sorted({r["device"] for r in rows}),
            candidates=len(rows),
            memory_buckets_80pct=memory_bucket_fits(peak_b, 80),
            memory_buckets_78pct=memory_bucket_fits(peak_b, 78),
        )
    return dict(
        targets=TARGETS,
        large_99_floor=0.99,
        chips=result,
        source_version=next(iter(sources), "unknown"),
        unverified_worker_inputs=unverified,
    )


def run(args, vp):
    if args.group == "list":
        from dataclasses import asdict
        from fast_search.profiles import VPACK_PROFILES, vpack_profile

        presets = {}
        for chip in ("M4 Pro", "M5"):
            settings = {name: asdict(vpack_profile(name, chip=chip)) for name in VPACK_PROFILES}
            settings["bulk_metal"] = asdict(vpack_profile("bulk", chip=chip, metal=True))
            settings["large_metal"] = asdict(vpack_profile("large", chip=chip, metal=True))
            settings["large_99_metal"] = asdict(vpack_profile("large_99", chip=chip, metal=True))
            settings["web_search_cpu"] = asdict(vpack_profile("web_search", metal=False))
            settings["web_search_metal"] = asdict(vpack_profile("web_search", metal=True))
            settings["hybrid_sparseup_cpu"] = asdict(vpack_profile("hybrid_sparseup", metal=False))
            settings["hybrid_sparseup_metal"] = asdict(vpack_profile("hybrid_sparseup", metal=True))
            for count in (128, 10000, 50000):
                settings[f"filtered_{count}"] = asdict(
                    vpack_profile("filtered", chip=chip, documents=100000, eligible=count)
                )
            presets[chip] = settings
        print(json.dumps(dict(groups=GROUPS, targets=TARGETS, large_99_floor=0.99, presets=presets), indent=2))
        return 0
    if args.group == "report":
        if not args.inputs:
            raise ValueError("--group report needs --inputs")
        args.output.write_text(json.dumps(compare(args.inputs), indent=2, allow_nan=False) + "\n")
        return 0
    if args.group == "precision" and not args.legal:
        raise ValueError("--group precision needs --legal")

    caps = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")
    if any(os.environ.get(cap) != "4" for cap in caps) or args.repeats < 1:
        raise ValueError("Use positive repeats and set all thread limits to four: " + ", ".join(caps))
    if args.require_native_ivf and args.group not in ("large_ivf", "large_tune"):
        raise ValueError("--require-native-ivf requires large_ivf or large_tune")
    if args.metal and args.group not in ("bulk", "selector", "large_ivf", "large_scan", "precision", "hybrid", "sparse"):
        raise ValueError("Use --metal with bulk, selector, large_ivf, large_scan, precision, hybrid, or sparse")
    if args.metal:
        from fast_search.vpack import metal_available

        if not metal_available():
            raise RuntimeError("Metal unavailable")
    rows = []

    def add(row):
        row["device"] = "metal" if args.metal else "cpu"
        row.setdefault("peak_rss_bytes", peak_rss_bytes())
        rows.append(row)
        print(
            row["codec"],
            row["precision"],
            row.get("depth"),
            row.get("nprobe"),
            row.get("batch"),
            row["recall"],
            round(row["p95_ms"], 3),
            flush=True,
        )

    if args.group.startswith("large"):
        large(args, add)
    else:
        workloads(args, add)
    vp.assert_zero_mlx(allow_metal=args.metal)
    summary = select_all(rows)
    job_peak = peak_rss_bytes()
    report = dict(
        group=args.group,
        source_sha256=source_digest(),
        host=vp.detect_host_metadata(),
        repeats=args.repeats,
        threads=4,
        job_id=os.environ.get("FAST_WORKER_JOB_ID"),
        peak_rss_bytes=job_peak,
        memory_buckets_80pct=memory_bucket_fits(job_peak, 80),
        memory_buckets_78pct=memory_bucket_fits(job_peak, 78),
        targets=TARGETS,
        rows=rows,
        selected=summary,
        memory_selected=select_all_memory(rows),
        tradeoffs=tradeoffs(rows),
    )
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    return 0


def workloads(args, add):
    if args.group == "hybrid":
        return hybrid(args, add)
    if args.group == "sparse":
        return sparse(args, add)
    if args.group == "precision":
        return precision(args, add)
    docs, q, truth = cohere(args.root)
    if args.group == "vocabulary":
        return vocabulary(args, add, docs)
    if args.group == "dense":
        return dense(args, add, docs, q, truth)
    from fast_search.vpack import CompressedVPackIndex

    mask = np.ones(len(docs), bool)
    if args.group == "selector":
        # Isolate batch dispatch. Never let a control compete for the bulk preset.
        idx = CompressedVPackIndex.build(docs, codec=PQ, rerank_precision="grouped9", use_metal=False)

        def control(x):
            return idx.search_dense(x, k=10, rerank_top_r=128, use_metal=args.metal, max_threads=4)

        for width in (1, 2, 4, *range(7, 17)):
            add(
                dict(
                    profiles=[],
                    codec=PQ,
                    precision="grouped9",
                    depth=128,
                    docs=len(docs),
                    bytes=int(idx.total_nbytes),
                    **measure(control, q, truth, mask, width, args.repeats),
                )
            )
        return
    references = {}
    codec_specs = [(PQ, "grouped9"), (PQ, "fp16"), (PQ, "packed10")] + (
        [("e8q_c4", "fp16"), ("gw1b_fwht", "fp16")] if args.metal else []
    )
    for codec, precision_name in codec_specs:
        start = perf_counter_ns()
        memory = args.group == "memory"
        want_sigma = codec == PQ and not args.metal and precision_name in ("grouped9", "packed10")
        idx = CompressedVPackIndex.build(
            docs[:-1000] if memory else docs,
            codec=codec,
            rerank_precision=precision_name,
            include_sigma_u8=want_sigma,
            use_metal=False,
        )
        config = dict(
            codec=codec, precision=precision_name, docs=len(docs), build_s=(perf_counter_ns() - start) / 1e9
        )
        if memory:
            costs = []
            for block in np.split(docs[-1000:], 4):
                t = perf_counter_ns()
                idx.append(block, use_metal=False)
                costs.append((perf_counter_ns() - t) / 1e6)
            if idx.num_docs != len(docs):
                raise ValueError("Missing appended documents")
            config.update(append_ms=float(np.median(costs)), append_rows=250, append_trials=costs)
        config["bytes"] = int(idx.total_nbytes)
        if args.group == "filtered":
            filtered(args, add, idx, config, docs, q, references)
        else:
            widths = [1, 4] if memory else [1, 4, 8, 16, 64, 256]
            depths = [128, 192, 224, 256, 512] if codec == "e8q_c4" else (
                [64, 128, 256] if codec == "gw1b_fwht" else [32, 48, 64, 96, 128]
            )
            rr_modes = (True, False) if (args.metal and precision_name == "fp16" and codec in (PQ, "gw1b_fwht")) else ("auto",)
            z_modes = (None, 2.5) if (want_sigma and not memory) else (None,)
            for rr_cpu in rr_modes:
                for z_val in z_modes:
                    eff_depths = [64, 128, 256] if z_val is not None else depths
                    for depth in eff_depths:
                        extra_kw = {}
                        if args.metal and rr_cpu != "auto":
                            extra_kw["rerank_on_cpu"] = rr_cpu
                        if codec == "gw1b_fwht":
                            extra_kw["query_bits"] = 4
                            if args.metal:
                                extra_kw["mma_escape"] = True
                        if z_val is not None:
                            extra_kw["rescore_width_z"] = z_val

                        def lookup(x, _idx=idx, _d=depth, _ek=extra_kw):
                            return _idx.search_dense(x, k=10, rerank_top_r=_d, use_metal=args.metal, max_threads=4, **_ek)

                        if memory:
                            # Verify that the original ID of each sampled append is searchable.
                            new_ids = np.arange(len(docs) - 1000, len(docs), 10)
                            ids, _ = lookup(docs[new_ids])
                            hit = sum(i in row for i, row in zip(new_ids, ids, strict=True))
                            config.update(new_hits=hit, new_total=len(new_ids), checks=hit == len(new_ids))
                        for width in widths:
                            metrics = measure(lookup, q, truth, mask, width, max(args.repeats, width // 8, 3))
                            row_meta = dict(config, profiles=["agent_memory" if memory else "bulk"], depth=depth, **metrics)
                            if args.metal and rr_cpu != "auto":
                                row_meta["rerank_on_cpu"] = rr_cpu
                            if z_val is not None:
                                row_meta["rescore_width_z"] = z_val
                            add(row_meta)
        idx = None  # Release the index before building the next codec.

    # Wave-1 pure-CPU OSQ-2b / OSQ-4b + IVF-SOAR / LIRE / Metal-IVF competitors
    if args.group == "bulk" and not args.metal:
        from fast_search.codecs.osq import OsqIndex

        for osq_codec, rr_flag, depths in [
            ("osq_2b", True, [64, 128]),
            ("osq_4b", False, [10]),
            ("osq_4b", True, [64]),
        ]:
            start = perf_counter_ns()
            oidx = OsqIndex.build(docs, codec=osq_codec, include_rerank_fp16=rr_flag, max_threads=4)
            build_s = (perf_counter_ns() - start) / 1e9
            for depth in depths:

                def osq_lookup(x, _o=oidx, _d=depth, _rr=rr_flag):
                    return _o.search_dense(x, k=10, rerank_top_r=_d if _rr else None, use_rerank=_rr, max_threads=4)

                for width in (1, 4, 8, 16, 64, 256):
                    metrics = measure(osq_lookup, q, truth, mask, width, max(args.repeats, width // 8, 3))
                    add(
                        dict(
                            codec=osq_codec,
                            precision="fp16" if rr_flag else "none",
                            docs=len(docs),
                            build_s=build_s,
                            bytes=int(oidx.total_nbytes),
                            profiles=["bulk"],
                            depth=depth,
                            **metrics,
                        )
                    )
            oidx = None

    if args.group == "bulk" and args.metal:
        from fast_search.backends.ivf_metal import MetalIVFIndex

        for m_codec in ("pq4d_c16", "gw1b_fwht"):
            start = perf_counter_ns()
            m_idx = MetalIVFIndex.build(docs, nlist=128, codec=m_codec, chunk_rows=8192, include_rerank_fp16=True)
            build_s = (perf_counter_ns() - start) / 1e9
            for rr_cpu in (True, False):
                for depth in (64, 128):

                    def m_ivf_lookup(x, _m=m_idx, _d=depth, _rc=rr_cpu):
                        return _m.search(x, top_k=10, nprobe=32, rerank_k=_d, rerank_on_cpu=_rc, max_threads=4)[::-1]

                    for width in (1, 4, 8, 16, 64, 256):
                        metrics = measure(m_ivf_lookup, q, truth, mask, width, max(args.repeats, width // 8, 3))
                        add(
                            dict(
                                codec=f"metal_ivf_{m_codec}",
                                precision="fp16",
                                nlist=128,
                                nprobe=32,
                                rerank_on_cpu=rr_cpu,
                                docs=len(docs),
                                build_s=build_s,
                                bytes=int(m_idx.total_nbytes),
                                profiles=["bulk"],
                                depth=depth,
                                **metrics,
                            )
                        )
            m_idx = None

    if args.group == "memory":
        from fast_search.ivf import IVFPQ4DIndex

        start = perf_counter_ns()
        ivf_mem = IVFPQ4DIndex.build(
            docs[:-1000],
            nlist=128,
            max_threads=4,
            soar_lambda=1.0,
            soar_spill_frac=0.25,
            residual_mu_c=True,
            list_slack_blocks=2,
        )
        build_s = (perf_counter_ns() - start) / 1e9
        costs = []
        for block in np.split(docs[-1000:], 4):
            t = perf_counter_ns()
            ivf_mem.append(block)
            costs.append((perf_counter_ns() - t) / 1e6)
        if ivf_mem.num_docs != len(docs):
            raise ValueError("Missing appended IVF documents")
        t_reb = perf_counter_ns()
        reb_stats = ivf_mem.rebalance_lire()
        reb_ms = (perf_counter_ns() - t_reb) / 1e6
        new_ids = np.arange(len(docs) - 1000, len(docs), 10)
        for probes, depth in ((24, 64), (48, 128)):

            def ivf_mem_lookup(x, _idx=ivf_mem, _p=probes, _d=depth):
                return _idx.search(x, top_k=10, nprobe=_p, rerank_k=_d, max_threads=4)[::-1]

            ids, _ = ivf_mem_lookup(docs[new_ids])
            hit = sum(i in row for i, row in zip(new_ids, ids, strict=True))
            for width in (1, 4):
                metrics = measure(ivf_mem_lookup, q, truth, mask, width, max(args.repeats, 3))
                add(
                    dict(
                        codec="ivf_pq4d_soar",
                        precision="fp16",
                        nlist=128,
                        nprobe=probes,
                        list_slack_blocks=2,
                        rebalance_lire_ms=reb_ms,
                        rebalance_splits=int(reb_stats.get("splits", 0)),
                        docs=len(docs),
                        build_s=build_s,
                        append_ms=float(np.median(costs)),
                        append_rows=250,
                        append_trials=costs,
                        new_hits=hit,
                        new_total=len(new_ids),
                        checks=hit == len(new_ids),
                        bytes=int(ivf_mem.total_nbytes),
                        profiles=["agent_memory"],
                        depth=depth,
                        **metrics,
                    )
                )
        ivf_mem.close()

    if args.group == "filtered":
        from fast_search.codecs.osq import OsqIndex
        from fast_search.ivf import IVFPQ4DIndex

        for tag, bkw in (
            ("ivf_pq4d", dict(soar_lambda=0.0, soar_spill_frac=0.0, residual_mu_c=False)),
            ("ivf_pq4d_soar", dict(soar_lambda=1.0, soar_spill_frac=0.25, residual_mu_c=True)),
        ):
            start = perf_counter_ns()
            f_ivf = IVFPQ4DIndex.build(docs, nlist=128, max_threads=4, **bkw)
            f_cfg = dict(
                codec=tag,
                precision="fp16",
                nlist=128,
                docs=len(docs),
                build_s=(perf_counter_ns() - start) / 1e9,
                bytes=int(f_ivf.total_nbytes),
                **bkw,
            )
            filtered_ivf(args, add, f_ivf, f_cfg, docs, q, references)
            f_ivf.close()

        for osq_codec, rr_flag, depths in (("osq_2b", True, (64, 128)), ("osq_4b", True, (64,)), ("osq_4b", False, (10,))):
            start = perf_counter_ns()
            oidx = OsqIndex.build(docs, codec=osq_codec, include_rerank_fp16=rr_flag, max_threads=4)
            o_cfg = dict(
                codec=osq_codec,
                precision="fp16" if rr_flag else "none",
                docs=len(docs),
                build_s=(perf_counter_ns() - start) / 1e9,
                bytes=int(oidx.total_nbytes),
            )
            filtered_osq(args, add, oidx, o_cfg, docs, q, references, rr_flag, depths)
            oidx = None


def dense(args, add, docs, q, truth):
    from fast_search.codecs.osq import OsqIndex
    from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack
    from fast_search.vpack import CompressedVPackIndex

    mask = np.ones(len(docs), bool)
    grid = [
        (PQ, "grouped9", [16, 24, 32, 48, 64, 96, 128, 176, 256, 512]),
        (PQ, "packed10", [32, 48, 64, 96, 128, 256, 512]),
        (PQ, "fp16", [32, 36, 40, 44, 48, 56, 64, 96, 128, 176, 256, 384, 512]),
        (PQ, "none", [10]),
        ("binary_i8", "int8", [96, 128, 192, 256, 384, 512, 2048]),
        ("flat_f16", "fp16", [10]),
    ]
    for codec, prec, depths in grid:
        v2 = codec in ("binary_i8", "flat_f16")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.vpack"
            start = perf_counter_ns()
            kw = (
                {}
                if v2
                else dict(
                    rerank_precision=None if prec == "none" else prec,
                    include_rerank_fp16=prec != "none",
                    rid_layout="identity",
                    use_metal=False,
                )
            )
            pin = write_vpack(path, docs, mode=codec, **kw)
            build_s = (perf_counter_ns() - start) / 1e9
            t = perf_counter_ns()
            with CompactRetrievalSemanticIndex.from_vpack(
                path, trusted_sidecar_digest=pin, use_metal=False
            ) as idx:
                open_ms = (perf_counter_ns() - t) / 1e6
                for depth in depths:

                    def lookup(x, _idx=idx, _d=depth):
                        pairs = _idx.search_rids(x[0], top_k=10, rerank_top_r=_d, min_cosine=-1)
                        return tuple(np.asarray(col) for col in zip(*pairs))

                    metrics = measure(lookup, q, truth, mask, 1, args.repeats)
                    add(
                        dict(
                            codec=codec,
                            precision=prec,
                            depth=depth,
                            docs=len(docs),
                            build_s=build_s,
                            verified_open_ms=open_ms,
                            bytes=path.stat().st_size,
                            profiles=["interactive", "local_rag", "offline", "high_precision"],
                            **metrics,
                        )
                    )

    # Wave-1 pure-CPU OSQ-2b / OSQ-4b dense codecs (fs-m6ie)
    for osq_codec, rr_flag, depths in [
        ("osq_2b", True, [32, 64, 128, 256]),
        ("osq_4b", False, [10]),
        ("osq_4b", True, [32, 64, 128]),
    ]:
        start = perf_counter_ns()
        oidx = OsqIndex.build(docs, codec=osq_codec, include_rerank_fp16=rr_flag, max_threads=4)
        build_s = (perf_counter_ns() - start) / 1e9
        for depth in depths:

            def osq_lookup(x, _o=oidx, _d=depth, _rr=rr_flag):
                return _o.search_dense(x, k=10, rerank_top_r=_d if _rr else None, use_rerank=_rr, max_threads=4)

            metrics = measure(osq_lookup, q, truth, mask, 1, args.repeats)
            add(
                dict(
                    codec=osq_codec,
                    precision="fp16" if rr_flag else "none",
                    depth=depth,
                    docs=len(docs),
                    build_s=build_s,
                    bytes=int(oidx.total_nbytes),
                    profiles=["interactive", "local_rag", "offline", "high_precision"],
                    **metrics,
                )
            )
        oidx = None

    # Wave-1 adaptive z*sigma early-exit on Packed10 & Grouped9 (fs-gwr8)
    for prec, depths in [("packed10", [64, 128, 256, 384]), ("grouped9", [64, 128, 256])]:
        start = perf_counter_ns()
        aidx = CompressedVPackIndex.build(
            docs, codec=PQ, rerank_precision=prec, include_sigma_u8=True, use_metal=False
        )
        build_s = (perf_counter_ns() - start) / 1e9
        for depth in depths:
            for width in (1, 4):

                def adapt_lookup(x, _a=aidx, _d=depth):
                    return _a.search_dense(x, k=10, rerank_top_r=_d, use_metal=False, max_threads=4, rescore_width_z=2.5)

                metrics = measure(adapt_lookup, q, truth, mask, width, args.repeats)
                add(
                    dict(
                        codec=PQ,
                        precision=prec,
                        rescore_width_z=2.5,
                        depth=depth,
                        docs=len(docs),
                        build_s=build_s,
                        bytes=int(aidx.total_nbytes),
                        profiles=["interactive", "local_rag", "offline", "high_precision"] if width == 1 else [],
                        **metrics,
                    )
                )
        aidx = None


def _filtered_setup(docs, q, references):
    q_sub = q[np.random.default_rng(56).choice(len(q), 128, replace=False)]
    sets = []
    for count in (128, 10000, 50000):
        mask = np.zeros(len(docs), bool)
        allowed = np.sort(np.random.default_rng(19).choice(len(docs), count, replace=False))
        mask[allowed] = True
        key = (count, fingerprint(q_sub))
        if key not in references:
            d = unit(docs[allowed])
            truth = []
            for chunk in np.array_split(unit(q_sub), 20):
                order = np.argsort(-(chunk @ d.T), axis=1, kind="stable")[:, :10]
                truth.append(allowed[order])
            references[key] = np.concatenate(truth)
        sets.append((count, mask, allowed, references[key]))
    return q_sub, sets


def filtered(args, add, index, config, docs, q, references):
    # Use the identical preselected queries for all selectivities, including the slow sparse path.
    q_sub, sets = _filtered_setup(docs, q, references)
    for count, mask, allowed, truth in sets:
        for how in ("mask", "ids"):
            kw = {"allow_mask": mask} if how == "mask" else {"allow_ids": allowed}
            depths = [128] if count == 128 else [32, 64, 128]
            if count == 10000:
                depths = [64, 10000] if config["precision"] != "fp16" else [64]
            for depth in depths:

                def lookup(x, _d=depth, _kw=kw):
                    return index.search_dense(x, k=10, rerank_top_r=_d, use_metal=False, max_threads=4, **_kw)

                metrics = measure(lookup, q_sub, truth, mask, 1, args.repeats)
                add(dict(config, profiles=["filtered"], depth=depth, allowed=count, filter=how, **metrics))

            if count == 10000 and config["precision"] == "grouped9":
                from fast_shared import vpack_profile

                fast = vpack_profile("filtered_fast")
                for z_val in (None, 2.5):
                    for width in (1, 16) if z_val is not None else (1,):

                        def masked(x, _kw=kw, _z=z_val):
                            return fast.search(index, x, k=10, max_threads=4, rescore_width_z=_z, **_kw)

                        metrics = measure(masked, q_sub, truth, mask, width, args.repeats)
                        row_meta = dict(
                            config,
                            profiles=["filtered_fast"] if width == 1 else [],
                            depth=fast.depth,
                            allowed=count,
                            filter=how,
                            **metrics,
                        )
                        if z_val is not None:
                            row_meta["rescore_width_z"] = z_val
                        add(row_meta)


def filtered_ivf(args, add, ivf_index, config, docs, q, references):
    q_sub, sets = _filtered_setup(docs, q, references)
    for count, mask, allowed, truth in sets:
        for how in ("mask", "ids"):
            kw = {"allow_mask": mask} if how == "mask" else {"allow_ids": allowed}
            for probes, depth in ((24, 64), (48, 128)):

                def lookup(x, _p=probes, _d=depth, _kw=kw):
                    return ivf_index.search(x, top_k=10, nprobe=_p, rerank_k=_d, max_threads=4, **_kw)[::-1]

                metrics = measure(lookup, q_sub, truth, mask, 1, args.repeats)
                add(
                    dict(
                        config,
                        profiles=["filtered"],
                        depth=depth,
                        nprobe=probes,
                        allowed=count,
                        filter=how,
                        **metrics,
                    )
                )


def filtered_osq(args, add, oidx, config, docs, q, references, rr_flag, depths):
    q_sub, sets = _filtered_setup(docs, q, references)
    for count, mask, allowed, truth in sets:
        for how in ("mask", "ids"):
            kw = {"allow_mask": mask} if how == "mask" else {"allow_ids": allowed}
            for depth in depths:

                def lookup(x, _d=depth, _kw=kw):
                    return oidx.search_dense(
                        x, k=10, rerank_top_r=_d if rr_flag else None, use_rerank=rr_flag, max_threads=4, **_kw
                    )

                metrics = measure(lookup, q_sub, truth, mask, 1, args.repeats)
                add(dict(config, profiles=["filtered"], depth=depth, allowed=count, filter=how, **metrics))


def vocabulary(args, add, docs):
    """Proxy for term resolution. Pair perturbed known vectors with unrelated probes."""
    from tempfile import TemporaryDirectory
    from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack

    rng = np.random.default_rng(1216)
    chosen = rng.choice(len(docs), 1000, replace=False)
    clean = unit(docs[chosen])
    noise = unit(rng.standard_normal(clean.shape))
    noise = unit(noise - (noise * clean).sum(1, keepdims=True) * clean)
    score = np.linspace(0.70, 0.95, len(chosen))[:, None]
    positives = (score * clean + np.sqrt(1 - score**2) * noise).astype(np.float32)
    negative = rng.standard_normal(positives.shape).astype(np.float32)
    for prec in ("grouped9", "fp16"):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.vpack"
            # Non-identity resource IDs, two vectors share each term.
            pin = write_vpack(
                path,
                docs,
                [[int(i // 2) + 1] for i in range(len(docs))],
                mode=PQ,
                rerank_precision=prec,
                use_metal=False,
            )
            with CompactRetrievalSemanticIndex.from_vpack(
                path, trusted_sidecar_digest=pin, use_metal=False
            ) as idx:
                for depth in (32, 64, 128, 256, 512):
                    for floor in (0.55, 0.65, 0.75):

                        def search(x):
                            return idx.search_rids(x, top_k=10, min_cosine=floor, rerank_top_r=depth)

                        rows = [search(x) for x in positives]
                        hits = sum(any(rid == i // 2 + 1 for rid, _ in row) for i, row in zip(chosen, rows))
                        false_accepts = sum(
                            bool(row)
                            for row in idx.search_rids_batch(
                                negative, top_k=10, min_cosine=floor, rerank_top_r=depth
                            )
                        )
                        times = []
                        for _ in range(args.repeats):
                            for x in positives[:128]:
                                t = perf_counter_ns()
                                search(x)
                                times.append((perf_counter_ns() - t) / 1e6)
                        for margin in (0.0, 0.005, 0.01):
                            auto = [
                                row if len(row) < 2 or row[0][1] - row[1][1] >= margin else [] for row in rows
                            ]
                            first = sum(bool(row) and row[0][0] == i // 2 + 1 for i, row in zip(chosen, auto))
                            incorrect = sum(
                                bool(row) and row[0][0] != i // 2 + 1 for i, row in zip(chosen, auto)
                            )
                            add(
                                dict(
                                    margin=margin,
                                    abstained=len(chosen) - int(first) - int(incorrect),
                                    codec=PQ,
                                    precision=prec,
                                    profiles=["vocabulary"],
                                    batch=1,
                                    docs=len(docs),
                                    terms=len(docs) // 2,
                                    hits=int(hits),
                                    slots=len(chosen),
                                    recall=float(hits / len(chosen)),
                                    depth=depth,
                                    floor=floor,
                                    correct_first=int(first),
                                    wrong_first=int(incorrect),
                                    negative_count=len(negative),
                                    false_accepts=false_accepts,
                                    checks=bool(incorrect == 0 and false_accepts == 0),
                                    bytes=path.stat().st_size,
                                    **timing(times),
                                )
                            )


def hybrid(args, add):
    import pyarrow.parquet as pq
    from fast_search.hybrid import BM25Index, HybridRetrievalPipeline, MmapTextStore
    from fast_search.vpack import CompressedVPackIndex

    root = args.root / "vpack_fiqa"
    mapping = json.loads(args.labels.read_text())
    for model in ("eg2", "pplx"):
        spec = mapping["models"][model]

        def read(kind):
            meta = spec["dataset"]
            split = meta["splits"][kind]
            path = root / model / (kind + ".npy")
            with path.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != split["sha256"]:
                    raise ValueError("Wrong FiQA vectors")
            table = pq.read_table(root / (kind + ".parquet"), columns=["_id", "text"], use_threads=False)
            order = np.sort(
                np.random.default_rng(meta["seed"]).choice(len(table), split["count"], replace=False)
            )
            rows = table.take(order)
            if (
                hashlib.sha256("\n".join(map(str, rows["_id"].to_pylist())).encode()).hexdigest()
                != split["ids_sha256"]
            ):
                raise ValueError("Wrong FiQA labels")
            return np.load(path, mmap_mode="r"), rows["text"].to_pylist()

        docs, passages = read("corpus")
        q, questions = read("queries")
        lexical = BM25Index(passages, max_threads=4)
        split = [[int(i) for i, j in spec["splits"][s].items() if j] for s in ("dev", "test")]
        both = split[0] + split[1]
        if set(split[0]) & set(split[1]):
            raise ValueError("Overlapping FiQA labels")
        # The FiQA corpus contains blank passages. Match the index's zero-vector convention.
        vecs = docs.astype(np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if not np.isfinite(norms).all():
            raise ValueError("Non-finite corpus")
        vecs /= np.where(norms > 0, norms, 1)
        actual = np.argsort(-(unit(q[both]) @ vecs.T), kind="stable")[:, :10]

        with TemporaryDirectory() as tmp:
            tstore_path = Path(tmp) / f"fiqa_{model}.txtbin"
            MmapTextStore.write(tstore_path, passages)
            text_store_bytes = tstore_path.stat().st_size

        def eval_pipe(pipe, test_ids_list, dev_ids_list, width=1):
            def dcg(grades):
                return sum((2**g - 1) / np.log2(j + 2) for j, g in enumerate(grades))

            gains = []
            for s, indices in zip(("dev", "test"), (dev_ids_list, test_ids_list)):
                vals = []
                for i in indices:
                    judg = spec["splits"][s][str(i)]
                    found = pipe.search(questions[i], q[i], k=10, mode="hybrid")[0]
                    vals.append(
                        dcg([judg.get(str(x), 0) for x in found])
                        / dcg(sorted(judg.values(), reverse=True)[:10])
                    )
                gains.append(float(np.mean(vals)))
            times = []
            if width == 1:
                _, dispatch = trace_dispatch(lambda _: pipe.search(questions[test_ids_list[0]], q[test_ids_list[0]], k=10, mode="hybrid"), None)
                for _ in range(args.repeats):
                    for i in test_ids_list:
                        t = perf_counter_ns()
                        pipe.search(questions[i], q[i], k=10, mode="hybrid")
                        times.append((perf_counter_ns() - t) / 1e6)
            else:
                blocks = [test_ids_list[j : j + width] for j in range(0, len(test_ids_list) - width + 1, width)]
                _, dispatch = trace_dispatch(
                    lambda _: pipe.search([questions[i] for i in blocks[0]], q[blocks[0]], k=10, mode="hybrid"), None
                )
                for _ in range(args.repeats):
                    for blk in blocks:
                        t = perf_counter_ns()
                        pipe.search([questions[i] for i in blk], q[blk], k=10, mode="hybrid")
                        times.append((perf_counter_ns() - t) / 1e6)
            return gains, timing(times, width), dispatch

        if not args.metal:
            index = CompressedVPackIndex.build(docs, codec=PQ, use_metal=False)
            for depth in (128, 256, 512):
                ids, sc = index.search_dense(q[both], k=10, rerank_top_r=depth, use_metal=False, max_threads=4)
                metrics = assess(
                    ids[len(split[0]) :], sc[len(split[0]) :], actual[len(split[0]) :], np.ones(len(docs), bool)
                )
                for fusion in ("rrf", "tmm_cc"):
                    for weight in (0.25, 1.0):
                        pipe = HybridRetrievalPipeline(
                            dense_index=index,
                            bm25_index=lexical,
                            dense_use_metal=False,
                            dense_rerank_top_r=depth,
                            fusion_mode=fusion,
                            bm25_weight=weight,
                        )
                        gains, t_stats, dispatch = eval_pipe(pipe, split[1], split[0], width=1)
                        add(
                            dict(
                                codec=PQ,
                                precision="fp16",
                                depth=depth,
                                profiles=["hybrid"],
                                model=model,
                                docs=len(docs),
                                fusion=fusion,
                                bm25_weight=weight,
                                batch=1,
                                requested_batch=1,
                                admitted_batch=1,
                                observed_active_batch=1,
                                dev_ndcg=gains[0],
                                ndcg=gains[1],
                                test_queries=len(split[1]),
                                zero_docs=int(np.count_nonzero(norms == 0)),
                                bytes=int(index.total_nbytes),
                                text_store_bytes=text_store_bytes,
                                dispatch=dispatch,
                                **metrics,
                                **t_stats,
                            )
                        )
            index = None

        # Wave-1 web_search profile candidate (PQ4D + Packed10 R384 + tmm_cc 0.25 + optional Metal B=16)
        ws_index = CompressedVPackIndex.build(
            docs, codec=PQ, rerank_precision="packed10", include_sigma_u8=not args.metal, use_metal=False
        )
        ws_depth = 384
        ws_ids, ws_sc = ws_index.search_dense(
            q[both], k=10, rerank_top_r=ws_depth, use_metal=args.metal, max_threads=4
        )
        ws_metrics = assess(
            ws_ids[len(split[0]) :], ws_sc[len(split[0]) :], actual[len(split[0]) :], np.ones(len(docs), bool)
        )
        ws_pipe = HybridRetrievalPipeline(
            dense_index=ws_index,
            bm25_index=lexical,
            dense_use_metal=args.metal,
            dense_rerank_top_r=ws_depth,
            fusion_mode="tmm_cc",
            bm25_weight=0.25,
        )
        for width in (1, 16):
            gains, t_stats, dispatch = eval_pipe(ws_pipe, split[1], split[0], width=width)
            add(
                dict(
                    codec=PQ,
                    precision="packed10",
                    depth=ws_depth,
                    profiles=["hybrid", "web_search"] if width == 1 else ["web_search"],
                    model=model,
                    docs=len(docs),
                    fusion="tmm_cc",
                    bm25_weight=0.25,
                    batch=width,
                    requested_batch=width,
                    admitted_batch=width,
                    observed_active_batch=width,
                    dev_ndcg=gains[0],
                    ndcg=gains[1],
                    test_queries=len(split[1]),
                    zero_docs=int(np.count_nonzero(norms == 0)),
                    bytes=int(ws_index.total_nbytes),
                    text_store_bytes=text_store_bytes,
                    dispatch=dispatch,
                    **ws_metrics,
                    **t_stats,
                )
            )
        ws_index = None


def _fiqa_dcg(grades):
    return sum((2**g - 1) / np.log2(j + 2) for j, g in enumerate(grades))


def _fiqa_ndcg_from_ranked(ranked_lists, query_indices, judgments):
    vals = []
    for q_idx, found in zip(query_indices, ranked_lists, strict=True):
        judg = judgments[str(q_idx)]
        denom = _fiqa_dcg(sorted(judg.values(), reverse=True)[:10])
        if denom <= 0:
            continue
        vals.append(_fiqa_dcg([judg.get(str(int(x)), 0) for x in found[:10]]) / denom)
    return float(np.mean(vals)) if vals else 0.0


def _fuse_ranked_lists(
    lists_with_weights: list[tuple[np.ndarray, np.ndarray, float]],
    *,
    fusion: str,
    k: int = 10,
    rrf_k: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine 2+ ranked `(doc_ids, scores, weight)` channels via `rrf` or `tmm_cc`."""
    totals: dict[int, float] = {}
    for ids, scs, weight in lists_with_weights:
        ids_a = np.asarray(ids, dtype=np.int64).ravel()
        scs_a = np.asarray(scs, dtype=np.float64).ravel()
        valid = ids_a >= 0
        ids_a = ids_a[valid]
        scs_a = scs_a[valid]
        if ids_a.size == 0 or weight <= 0.0:
            continue
        if fusion == "rrf":
            for rank, did in enumerate(ids_a.tolist()):
                totals[did] = totals.get(did, 0.0) + float(weight) / float(rrf_k + rank + 1)
        elif fusion == "tmm_cc":
            s_min = float(np.min(scs_a))
            s_max = float(np.max(scs_a))
            denom = s_max - s_min
            for did, val in zip(ids_a.tolist(), scs_a.tolist(), strict=True):
                norm = (val - s_min) / denom if denom > 1e-12 else 1.0
                totals[did] = totals.get(did, 0.0) + float(weight) * norm
        else:
            raise ValueError(f"Unsupported fusion={fusion!r}")
    ordered = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    out_ids = np.full((k,), -1, dtype=np.int32)
    out_scs = np.full((k,), -np.inf, dtype=np.float32)
    for pos, (did, val) in enumerate(ordered):
        out_ids[pos] = int(did)
        out_scs[pos] = np.float32(val)
    return out_ids, out_scs


def _resolve_sparseup_model_dir(args) -> Path:
    if getattr(args, "sparseup_model", None) is not None:
        p = Path(args.sparseup_model)
        if not (p / "config.json").exists() or not (p / "tokenizer.json").exists():
            raise FileNotFoundError(f"SPARSEUP-v2 model dir missing config.json/tokenizer.json: {p}")
        return p
    cands: list[Path] = [args.root / "sparseup"]
    hf_snaps = (
        Path.home()
        / ".cache/huggingface/hub/models--Linkup-Platform--linkup-sparseup-embed-v2/snapshots"
    )
    if hf_snaps.is_dir():
        cands.extend(sorted(hf_snaps.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True))
    for cand in cands:
        if (cand / "config.json").exists() and (cand / "tokenizer.json").exists():
            return cand
    raise FileNotFoundError(
        "SPARSEUP-v2 model directory not found; pass --sparseup-model or cache Linkup-Platform/linkup-sparseup-embed-v2"
    )


def _load_fiqa_split_for_sparse(args):
    import pyarrow.parquet as pq

    root = args.root / "vpack_fiqa"
    mapping = json.loads(args.labels.read_text())
    cap = int(getattr(args, "sparseup_max_docs", 0) or 0)
    models_data = {}
    passages_ref = None
    questions_ref = None
    max_tokens = 96

    for model in ("eg2", "pplx"):
        spec = mapping["models"][model]
        meta = spec["dataset"]
        max_tokens = int(meta.get("max_tokens", 96))

        def _read_kind(kind):
            split = meta["splits"][kind]
            path = root / model / (kind + ".npy")
            with path.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != split["sha256"]:
                    raise ValueError(f"Wrong FiQA {model} {kind} vectors")
            table = pq.read_table(root / (kind + ".parquet"), columns=["_id", "text"], use_threads=False)
            order = np.sort(
                np.random.default_rng(meta["seed"]).choice(len(table), split["count"], replace=False)
            )
            rows = table.take(order)
            if (
                hashlib.sha256("\n".join(map(str, rows["_id"].to_pylist())).encode()).hexdigest()
                != split["ids_sha256"]
            ):
                raise ValueError(f"Wrong FiQA {model} {kind} labels")
            return np.load(path, mmap_mode="r"), rows["text"].to_pylist()

        docs, passages = _read_kind("corpus")
        q, questions = _read_kind("queries")
        if cap > 0 and cap < len(passages):
            docs = np.array(docs[:cap], copy=True)
            passages = passages[:cap]
            judg_splits = {}
            for sname in ("dev", "test"):
                judg_splits[sname] = {
                    qid: {did: g for did, g in rels.items() if int(did) < cap}
                    for qid, rels in spec["splits"][sname].items()
                }
                judg_splits[sname] = {qid: rels for qid, rels in judg_splits[sname].items() if rels}
        else:
            judg_splits = spec["splits"]

        dev_ids = [int(i) for i, j in judg_splits["dev"].items() if j]
        test_ids = [int(i) for i, j in judg_splits["test"].items() if j]
        if set(dev_ids) & set(test_ids):
            raise ValueError("Overlapping FiQA labels")

        vecs = np.asarray(docs, dtype=np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if not np.isfinite(norms).all():
            raise ValueError("Non-finite corpus")
        vecs /= np.where(norms > 0, norms, 1)
        both = dev_ids + test_ids
        actual = np.argsort(-(unit(q[both]) @ vecs.T), kind="stable")[:, :10] if both else np.zeros((0, 10), dtype=np.int64)
        models_data[model] = dict(
            docs=docs,
            q=q,
            dev_ids=dev_ids,
            test_ids=test_ids,
            judg_splits=judg_splits,
            actual=actual,
            zero_docs=int(np.count_nonzero(norms == 0)),
        )
        if passages_ref is None:
            passages_ref = passages
            questions_ref = questions
    assert passages_ref is not None and questions_ref is not None
    return passages_ref, questions_ref, max_tokens, models_data


def sparse(args, add):
    """Benchmark SPARSEUP-v2 learned-sparse search (index + E2E encode + VPack hybrid fusion) on FiQA."""
    from fast_search.hybrid import BM25Index
    from fast_search.sparse import SparseInvertedIndex, SparseRerankFusion, open_sparse_index
    from fast_search.vpack import CompressedVPackIndex
    from fast_shared.sparseup import (
        FastSparseUpEngine,
        collect_sparseup_hessians,
        export_sparseup_e8_checkpoint,
    )

    model_dir = _resolve_sparseup_model_dir(args)
    passages, questions, max_tokens, models_data = _load_fiqa_split_for_sparse(args)
    n_docs = len(passages)
    corpus_sha = hashlib.sha256("\n".join(passages).encode("utf-8")).hexdigest()[:16]

    ref_model = models_data["eg2"]
    dev_ids = ref_model["dev_ids"]
    test_ids = ref_model["test_ids"]
    dev_judg = ref_model["judg_splits"]["dev"]
    test_judg = ref_model["judg_splits"]["test"]
    all_judged_q = set(dev_ids) | set(test_ids)
    judged_doc_ids = {
        int(did)
        for sp in (dev_judg, test_judg)
        for rels in sp.values()
        for did in rels
    }

    cache_dir = args.root / "vpack_fiqa" / "sparseup"
    cache_dir.mkdir(parents=True, exist_ok=True)

    raw_profiles = getattr(args, "sparseup_profiles", None)
    if raw_profiles:
        prof_list = [p.strip() for p in raw_profiles.split(",") if p.strip()]
    else:
        prof_list = ["e8_3b", "bf16"] if args.metal else ["e8_3b", "fp32"]

    cached_hessians = None

    def _resolve_weights(prof: str) -> Path:
        nonlocal cached_hessians
        if prof in ("bf16", "fp32"):
            return model_dir / "model.safetensors"
        explicit = getattr(args, "sparseup_weights", None)
        if explicit is not None and (len(prof_list) == 1 or prof in Path(explicit).name):
            return Path(explicit)
        for cand in (
            model_dir / f"sparseup_{prof}.safetensors",
            model_dir / f"sparseup_{prof}_ldlq.safetensors",
            cache_dir / f"sparseup_{prof}_ldlq.safetensors",
            cache_dir / f"sparseup_{prof}.safetensors",
        ):
            if cand.exists():
                return cand
        # Export on demand using strictly disjoint unjudged FiQA calibration texts (zero leakage!)
        if args.metal:
            if cached_hessians is None:
                cal_q = [questions[i] for i in range(len(questions)) if i not in all_judged_q][:256]
                cal_d = [passages[i] for i in range(n_docs) if i not in judged_doc_ids][:128]
                print(
                    f"[sparseup] collecting disjoint FiQA Hessians (q={len(cal_q)}, d={len(cal_d)})...",
                    flush=True,
                )
                cached_hessians = collect_sparseup_hessians(
                    model_dir,
                    calibration_queries=cal_q,
                    calibration_documents=cal_d,
                    doc_max_length=max_tokens,
                )
            out_p = cache_dir / f"sparseup_{prof}_ldlq.safetensors"
            print(f"[sparseup] exporting LDLQ checkpoint {prof} -> {out_p.name}", flush=True)
            return export_sparseup_e8_checkpoint(
                model_dir, out_p, profile=prof, hessians=cached_hessians  # type: ignore[arg-type]
            )
        out_p = cache_dir / f"sparseup_{prof}_rtn.safetensors"
        print(f"[sparseup] exporting zero-MLX RTN checkpoint {prof} -> {out_p.name}", flush=True)
        return export_sparseup_e8_checkpoint(model_dir, out_p, profile=prof, hessians=None)  # type: ignore[arg-type]

    # Build shared dense vpack web_search indexes (eg2 + pplx) & BM25 once for hybrid comparison
    lexical = BM25Index(passages, max_threads=4)
    ws_depth = min(384, n_docs)
    cand_k = min(100, n_docs)
    dense_ws = {}
    for m_name, m_data in models_data.items():
        ws_idx = CompressedVPackIndex.build(
            m_data["docs"],
            codec=PQ,
            rerank_precision="packed10",
            include_sigma_u8=not args.metal,
            use_metal=False,
        )
        both_q = m_data["dev_ids"] + m_data["test_ids"]
        ws_ids, ws_sc = ws_idx.search_dense(
            m_data["q"][both_q], k=10, rerank_top_r=ws_depth, use_metal=args.metal, max_threads=4
        )
        ws_metrics = assess(
            ws_ids[len(m_data["dev_ids"]) :],
            ws_sc[len(m_data["dev_ids"]) :],
            m_data["actual"][len(m_data["dev_ids"]) :],
            np.ones(n_docs, bool),
        )
        dense_ws[m_name] = (ws_idx, ws_metrics)

    ref_top10_by_q: dict[int, set[int]] | None = None
    # Process dense reference (bf16/fp32) first if present so quantized profiles can measure top-10 overlap
    ordered_profs = sorted(prof_list, key=lambda p: 0 if p in ("bf16", "fp32") else 1)

    for prof in ordered_profs:
        weights_path = _resolve_weights(prof)
        with weights_path.open("rb") as wf:
            w_sha12 = hashlib.file_digest(wf, "sha256").hexdigest()[:12]
        ckpt_bytes = int(weights_path.stat().st_size)
        dev_str = "gpu" if args.metal else "cpu"
        dtype_str = "bf16" if prof == "bf16" else "fp32"
        eng = FastSparseUpEngine(
            model_dir,
            weights_path=weights_path,
            device=dev_str,
            dtype=dtype_str,
            num_threads=4,
            serving_mode="latency",
        )
        try:
            fssp_path = cache_dir / f"fiqa{n_docs}_{prof}_{w_sha12}_ml{max_tokens}.fssp"
            meta_path = fssp_path.with_suffix(".meta.json")
            index_cached = False
            build_s = 0.0
            if fssp_path.exists() and meta_path.exists():
                meta_obj = json.loads(meta_path.read_text())
                if meta_obj.get("corpus_sha") == corpus_sha and meta_obj.get("weights_sha12") == w_sha12:
                    index_cached = True
                    build_s = float(meta_obj.get("build_s", 0.0))

            if not index_cached:
                t_b0 = perf_counter_ns()
                all_doc_terms: list[list[tuple[int, float]]] = []
                chunk = 2048 if args.metal else 256
                bs = 64 if args.metal else 16
                for start in range(0, n_docs, chunk):
                    end = min(n_docs, start + chunk)
                    part = eng.encode_sparse(
                        passages[start:end],
                        kind="document",
                        batch_size=bs,
                        max_terms=256,
                        max_length=max_tokens,
                    )
                    all_doc_terms.extend(part)
                    if end % 10000 < chunk or end == n_docs:
                        el = max((perf_counter_ns() - t_b0) / 1e9, 1e-6)
                        print(
                            f"[sparseup:{prof}] indexed {end}/{n_docs} docs ({end / el:.0f} docs/s)",
                            flush=True,
                        )
                built_idx = SparseInvertedIndex.build(
                    all_doc_terms, vocab_size=eng.vocab_size, max_terms_per_doc=256
                )
                built_idx.save(fssp_path)
                build_s = (perf_counter_ns() - t_b0) / 1e9
                meta_path.write_text(
                    json.dumps(
                        dict(
                            profile=prof,
                            corpus_sha=corpus_sha,
                            weights_sha12=w_sha12,
                            n_docs=n_docs,
                            max_tokens=max_tokens,
                            build_s=round(build_s, 3),
                            docs_per_s=round(n_docs / max(build_s, 1e-6), 2),
                        ),
                        indent=2,
                    )
                )

            t_open = perf_counter_ns()
            sidx = open_sparse_index(fssp_path, mmap=True)
            open_ms = (perf_counter_ns() - t_open) / 1e6
            idx_bytes = int(fssp_path.stat().st_size)

            # Encode all dev & test queries once for warm index evaluation & oracle parity check
            dev_texts = [questions[i] for i in dev_ids]
            test_texts = [questions[i] for i in test_ids]
            dev_q_terms = eng.encode_queries(dev_texts, batch_size=16, max_terms=64)
            test_q_terms = eng.encode_queries(test_texts, batch_size=16, max_terms=64)

            # Native vs exact NumPy oracle verification on every judged query
            max_oracle_diff = 0.0
            oracle_exact = True
            dev_ranked: list[np.ndarray] = []
            test_ranked: list[np.ndarray] = []
            for bucket, q_terms_list in ((dev_ranked, dev_q_terms), (test_ranked, test_q_terms)):
                for qt in q_terms_list:
                    nat_ids, nat_sc = sidx.score(qt, top_k=10, backend="auto")
                    np_ids, np_sc = sidx.score(qt, top_k=10, backend="numpy")
                    if not np.array_equal(nat_ids, np_ids):
                        oracle_exact = False
                    if nat_sc.size and np_sc.size:
                        max_oracle_diff = max(max_oracle_diff, float(np.max(np.abs(nat_sc - np_sc))))
                    bucket.append(nat_ids)

            dev_ndcg = _fiqa_ndcg_from_ranked(dev_ranked, dev_ids, dev_judg)
            test_ndcg = _fiqa_ndcg_from_ranked(test_ranked, test_ids, test_judg)

            if prof in ("bf16", "fp32") or ref_top10_by_q is None:
                ref_top10_by_q = {
                    qid: set(int(x) for x in r.tolist() if int(x) >= 0)
                    for qid, r in zip(test_ids, test_ranked, strict=True)
                }
                rel_recall = 1.0
            else:
                hits_rel = sum(
                    len(set(int(x) for x in r.tolist() if int(x) >= 0) & ref_top10_by_q[qid])
                    for qid, r in zip(test_ids, test_ranked, strict=True)
                )
                denom_rel = sum(len(ref_top10_by_q[qid]) for qid in test_ids)
                rel_recall = float(hits_rel / max(denom_rel, 1))

            # (1) Warm SparseInvertedIndex timing across B = 1, 2, 4, 8, 16
            for width in (1, 2, 4, 8, 16):
                if len(test_q_terms) < width:
                    continue
                if width == 1:
                    _, dispatch = trace_dispatch(lambda _: sidx.score(test_q_terms[0], top_k=10), None)
                    times = []
                    for _ in range(max(args.repeats, 3)):
                        for qt in test_q_terms:
                            t0 = perf_counter_ns()
                            sidx.score(qt, top_k=10)
                            times.append((perf_counter_ns() - t0) / 1e6)
                else:
                    blocks = [
                        test_q_terms[j : j + width]
                        for j in range(0, len(test_q_terms) - width + 1, width)
                    ]
                    _, dispatch = trace_dispatch(
                        lambda _: sidx.score_batch(blocks[0], top_k=10, max_threads=4), None
                    )
                    times = []
                    for _ in range(max(args.repeats, 3)):
                        for blk in blocks:
                            t0 = perf_counter_ns()
                            sidx.score_batch(blk, top_k=10, max_threads=4)
                            times.append((perf_counter_ns() - t0) / 1e6)
                add(
                    dict(
                        codec="sparseup_index",
                        precision=prof,
                        profiles=[],
                        docs=n_docs,
                        nnz=int(sidx.nnz),
                        bytes=idx_bytes,
                        index_bytes=idx_bytes,
                        ckpt_bytes=ckpt_bytes,
                        build_s=round(build_s, 3),
                        index_cached=index_cached,
                        verified_open_ms=round(open_ms, 3),
                        batch=width,
                        requested_batch=width,
                        admitted_batch=width,
                        observed_active_batch=width,
                        recall=1.0 if oracle_exact else 0.0,
                        ref_top10_overlap=round(rel_recall, 4),
                        dev_ndcg=dev_ndcg,
                        ndcg=test_ndcg,
                        oracle_max_diff=round(max_oracle_diff, 6),
                        checks=bool(oracle_exact and max_oracle_diff < 1e-4),
                        dispatch=dispatch,
                        **timing(times, width),
                    )
                )

            # (1b) Filtered SparseInvertedIndex (candidate_ids at 128 and 10,000 eligible docs)
            rng_f = np.random.default_rng(19)
            for allow_n in (128, 10000):
                if allow_n >= n_docs:
                    continue
                allow_ids = np.sort(rng_f.choice(n_docs, allow_n, replace=False)).astype(np.int32)
                allow_set = set(allow_ids.tolist())
                leaked = 0
                f_times = []
                for _ in range(max(args.repeats, 3)):
                    for qt in test_q_terms:
                        t0 = perf_counter_ns()
                        fids, _ = sidx.score(qt, top_k=10, candidate_ids=allow_ids)
                        f_times.append((perf_counter_ns() - t0) / 1e6)
                        leaked += sum(1 for x in fids.tolist() if int(x) >= 0 and int(x) not in allow_set)
                add(
                    dict(
                        codec="sparseup_index",
                        precision=prof,
                        profiles=[],
                        filter="candidate_ids",
                        allowed=allow_n,
                        docs=n_docs,
                        bytes=idx_bytes,
                        batch=1,
                        requested_batch=1,
                        admitted_batch=1,
                        observed_active_batch=1,
                        recall=1.0 if leaked == 0 else 0.0,
                        leaked_disallowed=leaked,
                        checks=(leaked == 0),
                        **timing(f_times, 1),
                    )
                )

            # (2) End-to-end live SPARSEUP-v2 query encode + inverted-index search across B = 1, 2, 4, 8, 16
            e2e_b1_p50_ms = 0.0
            e2e_b1_p95_ms = 0.0
            eval_texts = test_texts[:32] if len(test_texts) >= 32 else test_texts
            # Warmup encoder once before timing
            _ = eng.encode_queries(eval_texts[: min(4, len(eval_texts))], batch_size=4, max_terms=64)
            for width in (1, 2, 4, 8, 16):
                if len(eval_texts) < width:
                    continue
                blocks = [
                    eval_texts[j : j + width]
                    for j in range(0, len(eval_texts) - width + 1, width)
                ]
                enc_times = []
                srch_times = []
                tot_times = []
                reps = args.repeats if (args.metal or width >= 4) else max(1, min(args.repeats, 2))
                for _ in range(reps):
                    for blk in blocks:
                        t0 = perf_counter_ns()
                        q_terms = eng.encode_queries(blk, batch_size=width, max_terms=64)
                        t1 = perf_counter_ns()
                        if width == 1:
                            sidx.score(q_terms[0], top_k=10)
                        else:
                            sidx.score_batch(q_terms, top_k=10, max_threads=4)
                        t2 = perf_counter_ns()
                        enc_times.append((t1 - t0) / 1e6)
                        srch_times.append((t2 - t1) / 1e6)
                        tot_times.append((t2 - t0) / 1e6)
                t_tot = timing(tot_times, width)
                if width == 1:
                    e2e_b1_p50_ms = t_tot["p50_ms"]
                    e2e_b1_p95_ms = t_tot["p95_ms"]
                add(
                    dict(
                        codec=f"sparseup_{prof}",
                        precision=prof,
                        profiles=[],
                        docs=n_docs,
                        bytes=ckpt_bytes + idx_bytes,
                        ckpt_bytes=ckpt_bytes,
                        index_bytes=idx_bytes,
                        isa=eng.isa_name,
                        blas=eng.blas_name,
                        num_threads=eng.num_threads,
                        serving_mode=eng.serving_mode,
                        batch=width,
                        requested_batch=width,
                        admitted_batch=width,
                        observed_active_batch=width,
                        encode_p50_ms=float(np.median(enc_times)),
                        search_p50_ms=float(np.median(srch_times)),
                        recall=round(rel_recall, 4),
                        dev_ndcg=dev_ndcg,
                        ndcg=test_ndcg,
                        checks=bool(oracle_exact),
                        **t_tot,
                    )
                )

            # (2b) On CPU, also benchmark serving_mode="concurrent" (4 workers x 1 thread each) on B=4, 8, 16
            if not args.metal:
                eng_conc = FastSparseUpEngine(
                    model_dir,
                    weights_path=weights_path,
                    device="cpu",
                    serving_mode="concurrent",
                )
                try:
                    _ = eng_conc.encode_queries(eval_texts[:4], max_terms=64, max_workers=4)
                    for width in (4, 8, 16):
                        if len(eval_texts) < width:
                            continue
                        blocks = [
                            eval_texts[j : j + width]
                            for j in range(0, len(eval_texts) - width + 1, width)
                        ]
                        tot_times = []
                        enc_times = []
                        srch_times = []
                        for blk in blocks:
                            t0 = perf_counter_ns()
                            q_terms = eng_conc.encode_queries(blk, max_terms=64, max_workers=4)
                            t1 = perf_counter_ns()
                            sidx.score_batch(q_terms, top_k=10, max_threads=4)
                            t2 = perf_counter_ns()
                            enc_times.append((t1 - t0) / 1e6)
                            srch_times.append((t2 - t1) / 1e6)
                            tot_times.append((t2 - t0) / 1e6)
                        add(
                            dict(
                                codec=f"sparseup_{prof}_concurrent",
                                precision=prof,
                                profiles=[],
                                docs=n_docs,
                                bytes=ckpt_bytes + idx_bytes,
                                ckpt_bytes=ckpt_bytes,
                                index_bytes=idx_bytes,
                                isa=eng_conc.isa_name,
                                blas=eng_conc.blas_name,
                                num_threads=eng_conc.num_threads,
                                serving_mode="concurrent",
                                workers=4,
                                batch=width,
                                requested_batch=width,
                                admitted_batch=width,
                                observed_active_batch=width,
                                encode_p50_ms=float(np.median(enc_times)),
                                search_p50_ms=float(np.median(srch_times)),
                                recall=round(rel_recall, 4),
                                dev_ndcg=dev_ndcg,
                                ndcg=test_ndcg,
                                checks=bool(oracle_exact),
                                **timing(tot_times, width),
                            )
                        )
                finally:
                    eng_conc.close()

            # (3) Hybrid VPack Dense (PQ4D + Packed10 R384) + SPARSEUP-v2 Reranking & Fusion on FiQA (eg2 & pplx)
            for m_name, m_data in models_data.items():
                ws_idx, ws_metrics = dense_ws[m_name]
                q_mat = m_data["q"]
                d_ids_dev = m_data["dev_ids"]
                d_ids_test = m_data["test_ids"]
                d_judg_dev = m_data["judg_splits"]["dev"]
                d_judg_test = m_data["judg_splits"]["test"]
                dev_q_map = dict(zip(dev_ids, dev_q_terms, strict=True))
                test_q_map = dict(zip(test_ids, test_q_terms, strict=True))

                # (3a) SparseRerankFusion: dense top-100 reranked by SPARSEUP-v2
                def _rerank_one(q_idx: int, q_terms):
                    cids, _ = ws_idx.search_dense(
                        q_mat[q_idx], k=cand_k, rerank_top_r=ws_depth, use_metal=args.metal, max_threads=4
                    )
                    cand = np.asarray(cids, dtype=np.int32).ravel()
                    return sidx.score(q_terms, top_k=10, candidate_ids=cand, fallback_ids=cand)

                rr_dev = [_rerank_one(i, dev_q_map[i])[0] for i in d_ids_dev]
                rr_test = [_rerank_one(i, test_q_map[i])[0] for i in d_ids_test]
                rr_times = []
                for _ in range(args.repeats):
                    for i in d_ids_test:
                        t0 = perf_counter_ns()
                        _rerank_one(i, test_q_map[i])
                        rr_times.append((perf_counter_ns() - t0) / 1e6)
                rr_t = timing(rr_times, 1)
                add(
                    dict(
                        codec=f"pq4d_c16+sparseup_{prof}_rerank",
                        precision="packed10",
                        sparseup_profile=prof,
                        depth=384,
                        profiles=["hybrid", "web_search"],
                        model=m_name,
                        docs=n_docs,
                        fusion="sparse_rerank",
                        batch=1,
                        requested_batch=1,
                        admitted_batch=1,
                        observed_active_batch=1,
                        dev_ndcg=_fiqa_ndcg_from_ranked(rr_dev, d_ids_dev, d_judg_dev),
                        ndcg=_fiqa_ndcg_from_ranked(rr_test, d_ids_test, d_judg_test),
                        test_queries=len(d_ids_test),
                        bytes=int(ws_idx.total_nbytes) + idx_bytes,
                        dense_bytes=int(ws_idx.total_nbytes),
                        index_bytes=idx_bytes,
                        ckpt_bytes=ckpt_bytes,
                        e2e_p50_ms=round(rr_t["p50_ms"] + e2e_b1_p50_ms, 3),
                        e2e_p95_ms=round(rr_t["p95_ms"] + e2e_b1_p95_ms, 3),
                        **ws_metrics,
                        **rr_t,
                    )
                )

                # (3b) 2-way (Dense + SPARSEUP) and 3-way (Dense + BM25 + SPARSEUP) fusion
                for fusion_mode in ("rrf", "tmm_cc"):
                    for sp_weight in (0.25, 0.5, 1.0):
                        def _fuse2_one(q_idx: int, q_terms, _fm=fusion_mode, _sw=sp_weight):
                            d_ids, d_sc = ws_idx.search_dense(
                                q_mat[q_idx], k=cand_k, rerank_top_r=ws_depth, use_metal=args.metal, max_threads=4
                            )
                            s_ids, s_sc = sidx.score(q_terms, top_k=cand_k)
                            return _fuse_ranked_lists([(d_ids, d_sc, 1.0), (s_ids, s_sc, _sw)], fusion=_fm, k=10)

                        f2_dev = [_fuse2_one(i, dev_q_map[i])[0] for i in d_ids_dev]
                        f2_test = [_fuse2_one(i, test_q_map[i])[0] for i in d_ids_test]
                        f2_times = []
                        for _ in range(args.repeats):
                            for i in d_ids_test:
                                t0 = perf_counter_ns()
                                _fuse2_one(i, test_q_map[i])
                                f2_times.append((perf_counter_ns() - t0) / 1e6)
                        f2_t = timing(f2_times, 1)
                        add(
                            dict(
                                codec=f"pq4d_c16+sparseup_{prof}",
                                precision="packed10",
                                sparseup_profile=prof,
                                depth=384,
                                profiles=["hybrid", "web_search"],
                                model=m_name,
                                docs=n_docs,
                                fusion=fusion_mode,
                                sparse_weight=sp_weight,
                                batch=1,
                                requested_batch=1,
                                admitted_batch=1,
                                observed_active_batch=1,
                                dev_ndcg=_fiqa_ndcg_from_ranked(f2_dev, d_ids_dev, d_judg_dev),
                                ndcg=_fiqa_ndcg_from_ranked(f2_test, d_ids_test, d_judg_test),
                                test_queries=len(d_ids_test),
                                bytes=int(ws_idx.total_nbytes) + idx_bytes,
                                dense_bytes=int(ws_idx.total_nbytes),
                                index_bytes=idx_bytes,
                                ckpt_bytes=ckpt_bytes,
                                e2e_p50_ms=round(f2_t["p50_ms"] + e2e_b1_p50_ms, 3),
                                e2e_p95_ms=round(f2_t["p95_ms"] + e2e_b1_p95_ms, 3),
                                **ws_metrics,
                                **f2_t,
                            )
                        )

                    # 3-way fusion: Dense (1.0) + BM25 (0.25) + SPARSEUP (0.5)
                    def _fuse3_one(q_idx: int, q_terms, _fm=fusion_mode):
                        d_ids, d_sc = ws_idx.search_dense(
                            q_mat[q_idx], k=cand_k, rerank_top_r=ws_depth, use_metal=args.metal, max_threads=4
                        )
                        b_ids, b_sc = lexical.search(questions[q_idx], k=cand_k)
                        s_ids, s_sc = sidx.score(q_terms, top_k=cand_k)
                        return _fuse_ranked_lists(
                            [(d_ids, d_sc, 1.0), (b_ids, b_sc, 0.25), (s_ids, s_sc, 0.5)],
                            fusion=_fm,
                            k=10,
                        )

                    f3_dev = [_fuse3_one(i, dev_q_map[i])[0] for i in d_ids_dev]
                    f3_test = [_fuse3_one(i, test_q_map[i])[0] for i in d_ids_test]
                    f3_times = []
                    for _ in range(args.repeats):
                        for i in d_ids_test:
                            t0 = perf_counter_ns()
                            _fuse3_one(i, test_q_map[i])
                            f3_times.append((perf_counter_ns() - t0) / 1e6)
                    f3_t = timing(f3_times, 1)
                    add(
                        dict(
                            codec=f"pq4d_c16+bm25+sparseup_{prof}",
                            precision="packed10",
                            sparseup_profile=prof,
                            depth=384,
                            profiles=["hybrid", "web_search"],
                            model=m_name,
                            docs=n_docs,
                            fusion=fusion_mode,
                            bm25_weight=0.25,
                            sparse_weight=0.5,
                            batch=1,
                            requested_batch=1,
                            admitted_batch=1,
                            observed_active_batch=1,
                            dev_ndcg=_fiqa_ndcg_from_ranked(f3_dev, d_ids_dev, d_judg_dev),
                            ndcg=_fiqa_ndcg_from_ranked(f3_test, d_ids_test, d_judg_test),
                            test_queries=len(d_ids_test),
                            bytes=int(ws_idx.total_nbytes) + idx_bytes,
                            dense_bytes=int(ws_idx.total_nbytes),
                            index_bytes=idx_bytes,
                            ckpt_bytes=ckpt_bytes,
                            e2e_p50_ms=round(f3_t["p50_ms"] + e2e_b1_p50_ms, 3),
                            e2e_p95_ms=round(f3_t["p95_ms"] + e2e_b1_p95_ms, 3),
                            **ws_metrics,
                            **f3_t,
                        )
                    )
        finally:
            eng.close()
            import gc

            gc.collect()


def precision(args, add):
    """Additional MaxSim check on LegalBench-RAG, distinct from the dense target."""
    from fast_search.vpack import CompressedVPackIndex
    from fast_search.ivf import IVFMaxSimIndex

    with np.load(args.legal, allow_pickle=False) as archive:
        docs = archive["lb2_sub_vecs"].astype(np.float32)
        q = archive["lb2_qp_vecs"].astype(np.float32)
        offs = archive["lb2_chunk4k_offsets"]
        qo = archive["lb2_qp_offsets"]
    for offsets, vectors in [(offs, docs), (qo, q)]:
        if (
            offsets.ndim != 1
            or len(offsets) < 2
            or offsets[0] != 0
            or offsets[-1] != len(vectors)
            or np.any(offsets[1:] <= offsets[:-1])
        ):
            raise ValueError("Invalid LegalBench spans")
    blocks = []
    d = unit(docs)
    for part in np.array_split(unit(q), 20):
        blocks.append(np.maximum.reduceat(part @ d.T, offs[:-1], axis=1))
    scores = np.add.reduceat(np.concatenate(blocks), qo[:-1], axis=0)
    truth = np.argsort(-scores, kind="stable")[:, :10]
    queries = [q[a:b] for a, b in zip(qo[:-1], qo[1:], strict=True)]
    c_sha = fingerprint(docs)
    n_passages = len(offs) - 1
    ones_mask = np.ones(n_passages, bool)

    for prec in ("grouped9", "fp16"):
        idx = CompressedVPackIndex.build(
            docs,
            doc_offsets=offs,
            codec=PQ,
            rerank_precision=prec,
            include_sigma_u8=not args.metal,
            use_metal=False,
        )
        depths = (64, 128, 256, 512) if args.metal else (32, 64, 128, 256, 512, n_passages)
        for depth in depths:

            def lookup(block, _idx=idx, _d=depth):
                return _idx.search_maxsim(block[0], k=10, rerank_top_r=_d, use_metal=args.metal)

            metrics = measure(lookup, queries, truth, ones_mask, 1, args.repeats)
            add(
                dict(
                    codec=PQ,
                    precision=prec,
                    profiles=["high_precision_maxsim"],
                    depth=depth,
                    docs=n_passages,
                    vectors=len(docs),
                    corpus_sha256=c_sha,
                    bytes=int(idx.total_nbytes),
                    **metrics,
                )
            )
            # Wave-1 adaptive z*sigma MaxSim rescore (fs-gwr8, D=1024)
            if not args.metal and depth in (128, 256, 512):

                def adapt_lookup(block, _idx=idx, _d=depth):
                    return _idx.search_maxsim(
                        block[0], k=10, rerank_top_r=_d, use_metal=False, rescore_width_z=2.5
                    )

                a_metrics = measure(adapt_lookup, queries, truth, ones_mask, 1, args.repeats)
                add(
                    dict(
                        codec=PQ,
                        precision=prec,
                        rescore_width_z=2.5,
                        profiles=["high_precision_maxsim"],
                        depth=depth,
                        docs=n_passages,
                        vectors=len(docs),
                        corpus_sha256=c_sha,
                        bytes=int(idx.total_nbytes),
                        **a_metrics,
                    )
                )
        idx = None

    # Wave-1 WARP_SELECT routed IVFMaxSimIndex (fs-j673, CPU)
    if not args.metal:
        start = perf_counter_ns()
        ivf_ms = IVFMaxSimIndex.build(docs, doc_offsets=offs, nlist=32, max_threads=4)
        build_s = (perf_counter_ns() - start) / 1e9
        for probes, cand_docs, depth in [
            (8, 128, 64),
            (8, 256, 128),
            (16, 256, 128),
            (16, 512, 128),
        ]:

            def ivf_ms_lookup(block, _idx=ivf_ms, _p=probes, _c=cand_docs, _d=depth):
                return _idx.search(
                    block[0], top_k=10, nprobe=_p, candidate_docs=_c, rerank_k=_d, max_threads=4
                )[::-1]

            metrics = measure(ivf_ms_lookup, queries, truth, ones_mask, 1, args.repeats)
            add(
                dict(
                    codec="ivf_maxsim_warp",
                    precision="fp16",
                    nlist=32,
                    nprobe=probes,
                    candidate_docs=cand_docs,
                    build_s=build_s,
                    profiles=["high_precision_maxsim"],
                    depth=depth,
                    docs=n_passages,
                    vectors=len(docs),
                    corpus_sha256=c_sha,
                    bytes=int(ivf_ms.total_nbytes),
                    **metrics,
                )
            )
        ivf_ms.close()
