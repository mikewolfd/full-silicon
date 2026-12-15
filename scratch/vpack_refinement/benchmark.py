"""Benchmark PQ4D search with a float16 or row-symmetric int8 document sidecar."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from fast_shared import cpu_kernels as ck
from fast_shared import vpack_compressed as vp
from fast_shared.retrieval_index import quantize_int8_symmetric

from ceiling import load, order, recall


def exact(model, docs, queries):
    if model == "msmarco":
        path = (
            Path.home()
            / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1/gt_ids.npy"
        )
        return np.load(path)[:, :10]
    return np.concatenate(
        [
            order(vp.l2_normalize_f32(q) @ docs.T, 10)
            for q in np.array_split(queries, 32)
        ]
    )


class Search:
    def __init__(self, idx, codes, scales, backend):
        self.idx = idx
        self.backend = backend
        self.codes, self.scales = codes, scales
        if backend == "metal":
            self.buffers = idx._get_mlx_buffers(mx, need_rerank=True)
            self.device_codes, self.device_scales = mx.array(codes), mx.array(scales)
            mx.eval(self.device_codes, self.device_scales)  # guard: allow-eval

    def shortlist(self, q, depth):
        idx = self.idx
        if self.backend == "metal":
            scores = idx._score_dense_stage1_metal(
                mx, self.buffers, mx.array(q), query_bits=4
            )
            ids = vp._select_topk_indices_2d_metal(
                mx, scores, depth, out_dtype=mx.uint32
            )
            return ids, mx.take_along_axis(scores, ids, axis=-1)
        qr, _, _, qc = vp.prepare_queries_cpu(q, idx.mu_f32, idx._r1_f32, idx._r2_f32)
        return ck.pq4d_c16_topk_dense_fastscan(
            qr,
            qc,
            idx.codebook_f32,
            idx._get_pq4d_fastscan_blocks(),
            idx.scale_bias_f16,
            num_vectors=idx.num_vectors,
            raw_codes=idx.codes_u32,
            k=depth,
            max_threads=4,
        )

    def refine(self, q, ids, arm, *, topk=False):
        if self.backend == "metal":
            queries = mx.array(q).astype(mx.float16)
            if arm == "fp16":
                scores = vp.rerank_dense_fp16_batch_metal(
                    queries, self.buffers["rerank_fp16"], ids, self.idx.dim
                )
            else:
                # MLX owns the gather, float32 dot and reduction on Metal.
                values = self.device_codes[ids].astype(mx.float32)  # guard: allow-fp32
                scores = (
                    mx.sum(values * queries[:, None, :], axis=-1)
                    * self.device_scales[ids]
                )
            mx.eval(ids, scores)  # guard: allow-eval
            ids, scores = np.asarray(ids), np.asarray(scores)
        elif arm == "fp16":
            if topk:
                return ck.rerank_dense_fp16_candidates_fast(
                    q, self.idx.rerank_fp16, ids, k=10, max_threads=4
                )[0]
            scores = ck.rerank_dense_fp16_candidates_fast(
                q, self.idx.rerank_fp16, ids, max_threads=4
            )
        else:
            scores = (
                np.einsum("qd,qrd->qr", q, self.codes[ids], dtype=np.float32)
                * self.scales[ids]
            )
        if topk:
            return np.take_along_axis(
                ids, np.lexsort((ids, -scores), axis=1)[:, :10], axis=1
            )
        return scores

    def search(self, queries, depth, arm):
        q = vp.l2_normalize_f32(queries)
        ids, _ = self.shortlist(q, depth)
        return self.refine(q, ids, arm, topk=True)


def hit_curves(search, queries, truth, max_depth=512):
    curves = {arm: np.zeros(max_depth + 1, dtype=int) for arm in ("fp16", "int8")}
    for offset in range(0, len(queries), 16):
        q = vp.l2_normalize_f32(queries[offset : offset + 16])
        ids, sc = search.shortlist(q, max_depth)
        ranks = np.lexsort((np.asarray(ids), -np.asarray(sc)), axis=1)
        sorted_ids = np.take_along_axis(np.asarray(ids), ranks, axis=1)
        for arm, curve in curves.items():
            scores = np.take_along_axis(search.refine(q, ids, arm), ranks, axis=1)
            relevant = (
                sorted_ids[:, :, None] == truth[offset : offset + len(q), None, :]
            ).any(axis=-1)
            # Keep ten candidates in rank order as the shortlist grows from 10 to 512.
            positions = np.broadcast_to(np.arange(10), (len(q), 10))
            for depth in range(10, max_depth + 1):
                if depth > 10:
                    positions = np.column_stack((positions, np.full(len(q), depth - 1)))
                s = np.take_along_axis(scores, positions, axis=1)
                i = np.take_along_axis(sorted_ids, positions, axis=1)
                pick = np.lexsort((i, -s), axis=1)[:, :10]
                positions = np.take_along_axis(positions, pick, axis=1)
                curve[depth] += np.take_along_axis(relevant, positions, axis=1).sum()
    return curves


def select(curves, slots):
    common = set(curves["fp16"][10:]) & set(curves["int8"][10:])
    plans = []
    for target in (0.95, 0.98, 0.9951):
        want = int(np.ceil(slots * target))
        choices = [h for h in common if h >= want]
        if not choices:
            plans.append({"target": target, "status": "unattained in sweep"})
            continue
        h = int(min(choices))
        depths = {a: int(np.nonzero(c == h)[0][0]) for a, c in curves.items()}
        plans.append({"target": target, "predicted_hits": h, "depth": depths})
    return plans


def timed(search, queries, plan):
    select_q = np.random.default_rng(64).choice(len(queries), 32, replace=False)
    q = queries[select_q]
    times = {}
    for b in (1, 16):
        raw = {a: [] for a in plan["depth"]}
        for a, depth in plan["depth"].items():
            search.search(q[:b], depth, a)
        for a in ("fp16", "int8", "int8", "fp16", "int8", "fp16", "fp16", "int8"):
            start = perf_counter_ns()
            for pos in range(0, len(q), b):
                search.search(q[pos : pos + b], plan["depth"][a], a)
            raw[a].append((perf_counter_ns() - start) / 1e6 / (len(q) // b))
        times[str(b)] = {
            "mean_batch_ms_per_pass": raw,
            "median_batch_ms": {a: float(np.median(v)) for a, v in raw.items()},
        }
    return times


def benchmark(model):
    raw, q, hashes = load(model)
    docs = vp.l2_normalize_f32(raw)
    truth = exact(model, docs, q)
    idx = vp.CompressedVPackIndex.build(
        raw, codec="pq4d_c16", pq_iters=8, use_metal=True
    )
    codes, scales = quantize_int8_symmetric(docs)
    with TemporaryDirectory() as workspace:
        p = Path(workspace) / "index.vpack"
        vp.write_vpack_v3(p, idx, include_rerank_fp16=True, rerank_sidecar=True)
        baseline = sum(f.stat().st_size for f in p.parent.iterdir())
        vp.write_vpack_v3(p, idx, include_rerank_fp16=False)
        stage1 = p.stat().st_size
        ref = p.parent / "rows.npz"
        # ZIP_STORED allows exact byte accounting without compressing the vectors.
        np.savez(ref, codes=codes, scales=scales)
        size = {
            "fp16_pack_plus_sidecar": baseline,
            "compressed_pack": stage1,
            "prototype_int8_pack_plus_npz": stage1 + ref.stat().st_size,
        }
    result = {
        "model": model,
        "hashes": hashes,
        "slots": truth.size,
        "size_bytes": size,
        "backends": {},
    }
    for backend in ("cpu", "metal"):
        search = Search(idx, codes, scales, backend)
        curves = hit_curves(search, q, truth)
        plans = select(curves, truth.size)
        for plan in plans:
            if "depth" in plan:
                plan["measured_hits"] = {
                    a: sum(
                        recall(
                            truth[i : i + 16], search.search(q[i : i + 16], depth, a)
                        )
                        for i in range(0, len(q), 16)
                    )
                    for a, depth in plan["depth"].items()
                }
                plan["timing"] = timed(search, q, plan)
        result["backends"][backend] = {
            "plans": plans,
            "max_hits_at_depth_le_512": {a: int(v.max()) for a, v in curves.items()},
        }
        print(
            model,
            backend,
            [(p["target"], p.get("measured_hits")) for p in plans],
            flush=True,
        )
    return result


if __name__ == "__main__":
    results = []
    for dataset in os.environ.get("REFINEMENT_DATASETS", "msmarco").split(","):
        results.append(benchmark(dataset))
        Path("result.json").write_text(json.dumps(results, indent=2))
