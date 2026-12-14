"""Finite Cartesian vpack benchmark. Invoked by bench_vpack_peers.py matrix."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

V2 = ("binary_i8", "ivf_i8", "flat_f16")
OSQ = ("osq_2b", "osq_4b")
PQ = "pq4d_c16"
L5 = "l5_r4"
FAMILIES = ("dense", "rid", "maxsim", "ivf", "ivf_maxsim", "hybrid")


def arguments(parser):
    parser.add_argument("--full", action="store_true", help="Wider finite domains. Preview with --plan.")
    parser.add_argument("--grid", default="{}", help="JSON object of axis lists or a JSON file")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Show domains and exact case counts without building",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Dense corpus.npy and queries.npy instead of synthetic data",
    )
    parser.add_argument(
        "--n-docs",
        type=int,
        help="Prefix length (synthetic default 48, real default all)",
    )
    parser.add_argument("--dim", type=int, default=128, help="Synthetic width, multiple of 128")
    parser.add_argument(
        "--n-queries",
        type=int,
        help="Synthetic default 4 (16 with --full), real default all",
    )
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument(
        "--metal",
        action="store_true",
        help="Request Metal instead of CPU for eligible families",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Timed passes after the accuracy pass, zero for validation only",
    )
    parser.add_argument("--min-recall", type=float, help="Fail cells below this exact-neighbor recall")
    parser.add_argument(
        "--max-misses-per-query", type=int, help="Reject any query missing more reference results than this"
    )
    parser.add_argument(
        "--require-batch-parity",
        action="store_true",
        help="Fail on any ordered-ID difference from the equivalent single-query call",
    )
    parser.add_argument("--jsonl-out", type=Path, help="Stream per-case receipts plus a final summary")
    parser.add_argument("--shard", default="1/1", help="One-based build partition, e.g. 2/4")


def domains(args, vp):
    from fast_shared.cpu_kernels import VALID_CPU_BACKEND_MODES
    from fast_shared.vpack_compressed import VALID_VPACK_V3_CODECS

    families = list(FAMILIES)
    if args.data_dir:
        families = ["dense", "rid", "ivf"]
    if args.metal:
        families = [f for f in families if f != "ivf_maxsim"]
    choices = dict(
        family=FAMILIES,
        codec=(*V2, *OSQ, *sorted(VALID_VPACK_V3_CODECS)),
        precision=("none", "fp16", "packed10", "grouped9"),
        l5_encoder=vp.L5_ENCODERS,
        l5_compand_mode=vp.L5_COMPAND_MODES,
        l5_alpha_mode=vp.L5_ALPHA_MODES,
        query_bits=(1, 4),
        filter=("all", "ids", "mask", "bitset", "empty"),
        rid_layout=("explicit", "identity"),
        sidecar=(False, True),
        split=(False, True),
        fused=(False, True),
        residual_mu_c=(False, True),
        rerank_on_cpu=("auto", False, True),
        backend=sorted(VALID_CPU_BACKEND_MODES),
        prune=("none", "siftmax"),
        negative=("none", "sum", "max", "mean"),
        fusion=("rrf", "tmm_cc"),
    )
    grid = {key: list(values) for key, values in choices.items()}
    grid.update(
        family=families,
        k=[10],
        depth=[16, 32] if not args.data_dir else [32, 128],
        batch=[1, 4],
        filter=["all", "mask"],
        backend=["auto"],
        threads=[4],
        floor=[-1.0],
        pq_iters=[12],
        fwht_seed=[2026],
        sidecar=[False],
        rid_layout=["explicit"],
        split=[False],
        fused=[False],
        soar_lambda=[0.0],
        residual_mu_c=[False],
        rescore_width_z=[None],
        rerank_on_cpu=["auto"],
        nlist=[8],
        nprobe=[1, 8],
        negative=["none"],
        prune=["none"],
        neg_weight=[1.0],
        sigma=[None],
        k1=[1.5],
        b=[0.75],
        bm25_weight=[0.25],
        rrf_k=[60],
        candidate_docs=[None],
    )
    if args.full:
        grid.update(
            k=[1, 10, 40],
            depth=[32, 64, 96, 100, 128, 176, 256, 512],
            batch=[1, 4, 8, 15, 16],
            floor=[-1.0, 0.25, 0.45, 0.55],
            nlist=[8, 16],
            nprobe=[1, 4, 8],
            soar_lambda=[0.0, 1.0],
            rescore_width_z=[None, 2.5],
            threads=[1, 4],
        )
        for key in (
            "filter",
            "sidecar",
            "rid_layout",
            "negative",
            "prune",
            "split",
            "fused",
            "residual_mu_c",
            "rerank_on_cpu",
            "backend",
        ):
            grid[key] = list(choices[key])
    raw = args.grid.strip()
    overrides = json.loads(raw if raw.startswith("{") else Path(raw).read_text())
    if not isinstance(overrides, dict) or overrides.keys() - grid.keys():
        raise ValueError(f"Expected an object with axes from {sorted(grid)}")
    for key, vals in overrides.items():
        if (
            not isinstance(vals, list)
            or not vals
            or any(isinstance(x, (list, dict)) for x in vals)
            or len(set(vals)) != len(vals)
        ):
            raise ValueError(f"Expected nonempty distinct values for {key}")
        for x in vals:
            if key == "rerank_on_cpu":
                ok = x == "auto" or isinstance(x, bool)
            elif key in choices:
                ok = (
                    x in choices[key]
                    and isinstance(x, type(choices[key][0]))
                    and isinstance(x, bool) == isinstance(choices[key][0], bool)
                )
            elif key in (
                "floor",
                "neg_weight",
                "sigma",
                "soar_lambda",
                "rescore_width_z",
                "b",
                "k1",
                "bm25_weight",
                "rrf_k",
            ):
                ok = (key in ("sigma", "rescore_width_z") and x is None) or (
                    type(x) in (float, int)
                    and math.isfinite(x)
                    and (
                        -1 <= x <= 1
                        if key == "floor"
                        else 0 <= x <= 1
                        if key == "b"
                        else x > 0
                        if key == "rescore_width_z"
                        else x >= 0
                    )
                )
            else:
                ok = (key == "candidate_docs" and x is None) or (
                    isinstance(x, int)
                    and not isinstance(x, bool)
                    and x >= (0 if key in ("threads", "fwht_seed", "depth") else 1)
                )
            if not ok:
                raise ValueError(f"Invalid {key} value {x!r}")
        grid[key] = vals
    if set(grid["family"]) - set(families):
        raise ValueError(f"Selected data/device supports {families}")
    return grid, overrides


def cross(grid, keys):
    for values in product(*(grid[key] for key in keys)):
        yield dict(zip(keys, values, strict=True))


def builds(grid, metal):
    """Emit each effective build once. Inactive axes contribute one choice."""
    for family in grid["family"]:
        ivf = family.startswith("ivf")
        for codec in grid["codec"]:
            if codec in V2:
                if family == "rid" and not metal and "explicit" in grid["rid_layout"]:
                    yield dict(family=family, codec=codec, rid_layout="explicit")
                continue
            if codec in OSQ:
                if family != "dense" or metal:
                    continue
                for precision in grid["precision"]:
                    if precision not in ("none", "fp16"):
                        continue
                    for opts in cross(grid, ["fwht_seed"]):
                        yield dict(family=family, codec=codec, precision=precision, **opts)
                continue
            if ivf and codec != PQ or family == "maxsim" and codec == "e8q_c4":
                continue
            for precision in grid["precision"]:
                if precision in ("packed10", "grouped9") and (
                    codec != PQ or ivf or (precision == "packed10" and family == "maxsim")
                ):
                    continue
                keys = ["fwht_seed"]
                if codec == PQ:
                    keys.append("pq_iters")
                if codec == L5:
                    keys.extend(["l5_encoder", "l5_compand_mode", "l5_alpha_mode"])
                if codec == "e8_2b" and metal:
                    keys.append("fused")
                if family == "rid":
                    keys.append("rid_layout")
                    if precision != "none":
                        keys.append("sidecar")
                if ivf:
                    keys.append("nlist")
                    if family == "ivf" and not metal:
                        keys.extend(["soar_lambda", "residual_mu_c"])
                if family == "hybrid":
                    keys.extend(["k1", "b"])
                for opts in cross(grid, keys):
                    yield dict(family=family, codec=codec, precision=precision, **opts)


def cases(grid, build, metal, n):
    family = build["family"]
    ivf = family.startswith("ivf")
    refined = build.get("precision") != "none"
    keys = ["k", "batch", "filter"]
    if refined or ivf:
        keys.append("depth")
    if family == "rid":
        keys.append("floor")
    if not metal and (family == "dense" or ivf):
        keys.extend(["backend", "threads"])
    if metal and build.get("precision") == "fp16" and family in ("dense", "ivf"):
        keys.append("rerank_on_cpu")
    if build["codec"] == "gw1b_fwht" and family in ("dense", "maxsim"):
        keys.append("query_bits")
    if ivf:
        keys.append("nprobe")
    if family == "ivf_maxsim":
        keys.append("candidate_docs")
    if family == "maxsim":
        keys.append("negative")
        if not metal and build["precision"] == "fp16":
            keys.append("prune")
    if family == "hybrid":
        keys.extend(["fusion", "bm25_weight"])
    for opts in cross(grid, keys):
        if opts["filter"] == "bitset" and family != "maxsim":
            continue
        if ivf and metal and opts["filter"] != "all":
            continue
        if ivf and opts["nprobe"] > build["nlist"]:
            continue
        if opts.get("prune") == "siftmax" and opts["negative"] != "none":
            continue
        extra = []
        if opts.get("negative", "none") != "none":
            extra.append("neg_weight")
        if opts.get("prune") == "siftmax":
            extra.append("sigma")
        if opts.get("fusion") == "rrf":
            extra.append("rrf_k")
        if (
            not metal
            and build["codec"] == PQ
            and refined
            and family in ("dense", "maxsim")
            and opts.get("negative", "none") == "none"
            and opts.get("prune", "none") == "none"
            and opts["filter"] != "bitset"
        ):
            extra.append("rescore_width_z")
        if (
            metal
            and family == "dense"
            and build.get("l5_compand_mode") == "none"
            and opts["batch"] == 1
            and opts["filter"] == "all"
            and n > 512
            and max(opts["k"], opts.get("depth", 0)) <= 512
        ):
            extra.append("split")
        for more in cross(grid, extra):
            yield {**opts, **more}


def plan(grid, overrides, metal, n, shard):
    part, total = map(int, shard.split("/"))
    if not 1 <= part <= total:
        raise ValueError("Expected --shard I/N with 1 <= I <= N")
    counts = Counter()
    seen = {key: set() for key in overrides}
    jobs = []
    for index, build in enumerate(builds(grid, metal)):
        size = 0
        for case in cases(grid, build, metal, n):
            size += 1
            for key in seen:
                if key in case or key in build:
                    seen[key].add(case.get(key, build.get(key)))
        if size and index % total == part - 1:
            jobs.append((build, size))
            counts[build["family"]] += size
    unused = {
        key: list(set(overrides[key]) - values) for key, values in seen.items() if set(overrides[key]) - values
    }
    if unused:
        raise ValueError(f"Requested values have no eligible combination: {unused}")
    if not jobs:
        raise ValueError("Empty plan or shard")
    return jobs, dict(counts)


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Expected finite, nonzero embeddings")
    return x / norm


class Fixture:
    """Keep bounded exact top-k lists, not a queries-by-corpus score matrix."""

    def __init__(self, vp, args, multi, max_k):
        self.multi = multi
        self.limit = max_k
        self.n = args.n_docs
        if multi:
            self.docs, self.offsets, self.q = vp.make_clustered_maxsim_corpus(
                self.n,
                4 if args.full else 2,
                args.dim,
                n_queries=args.n_queries,
                q_tokens=4,
                seed=args.seed,
            )
            self.neg = np.roll(self.q, 1, axis=0)[:, :2].copy()
        elif args.data_dir:
            self.docs, self.q = load_real(args.data_dir)
            self.docs = self.docs[: self.n]
            self.q = self.q[: args.n_queries]
        else:
            self.docs, self.q, self.labels, self.topics = vp.make_clustered_vectors(
                self.n, args.dim, n_queries=args.n_queries, seed=args.seed
            )
        self.masks = {
            "all": np.ones(self.n, bool),
            "empty": np.zeros(self.n, bool),
            "subset": np.arange(self.n) % 2 == 0,
        }
        self.truth = lru_cache(maxsize=16)(self._truth)

    def _truth(self, subset, negative, weight):
        allowed = np.flatnonzero(self.masks[subset])
        width = min(self.limit, len(allowed))
        k_ids = np.empty((len(self.q), width), np.int64)
        k_scores = np.empty_like(k_ids, dtype=np.float64)
        if width == 0:
            return k_ids, k_scores
        docs = self.docs.reshape(self.n, -1, self.docs.shape[-1])
        q = unit(self.q)
        neg = unit(self.neg) if negative != "none" else None
        for start in range(0, len(q), 256):
            block = q[start : start + 256]
            ids = np.empty((len(block), 0), np.int64)
            best = np.empty_like(ids, dtype=np.float64)
            for j in range(0, len(allowed), 2048):
                idx = allowed[j : j + 2048]
                d = unit(docs[idx])
                if self.multi:

                    def token_max(tokens):
                        return (
                            (tokens @ d.reshape(-1, d.shape[-1]).T)
                            .reshape(len(block), tokens.shape[1], len(idx), -1)
                            .max(-1)
                        )

                    scores = token_max(block).sum(1)
                    if neg is not None:
                        penalty = token_max(neg[start : start + len(block)])
                        scores -= weight * getattr(np, negative)(penalty, axis=1)
                else:
                    scores = block @ d[:, 0].T
                scores = np.concatenate((best, scores), axis=1)
                candidates = np.concatenate((ids, np.broadcast_to(idx, (len(block), len(idx)))), axis=1)
                order = np.argsort(-scores, axis=1, kind="stable")[:, :width]
                ids = np.take_along_axis(candidates, order, axis=1)
                best = np.take_along_axis(scores, order, axis=1)
            k_ids[start : start + len(block)] = ids
            k_scores[start : start + len(block)] = best
        return k_ids, k_scores


def load_real(folder):
    docs, q = (
        np.load(folder / name, mmap_mode="r", allow_pickle=False) for name in ("corpus.npy", "queries.npy")
    )
    if (
        docs.ndim != 2
        or q.ndim != 2
        or docs.shape[1] != q.shape[1]
        or docs.dtype != np.float32
        or q.dtype != np.float32
    ):
        raise ValueError("Expected two float32 matrices with matching widths")
    return docs, q


@contextmanager
def index_for(data, b, metal, *, need_sigma: bool = False):
    from fast_shared._vpack_osq import OsqIndex
    from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack
    from fast_shared.vpack_compressed import CompressedVPackIndex, write_vpack_v3
    from fast_shared.vpack_ivf import IVFPQ4DIndex, IVFMaxSimIndex

    family = b["family"]
    if b["codec"] in OSQ:
        idx = OsqIndex.build(
            data.docs,
            codec=b["codec"],
            fwht_seed=b["fwht_seed"],
            include_rerank_fp16=b["precision"] != "none",
        )
        yield idx, int(idx.total_nbytes)
        return
    opts = {
        k: b[k]
        for k in (
            "pq_iters",
            "fwht_seed",
            "l5_encoder",
            "l5_compand_mode",
            "l5_alpha_mode",
            "nlist",
        )
        if k in b
    }
    if data.multi:
        opts["doc_offsets"] = data.offsets
    if "precision" in b:
        opts["include_rerank_fp16"] = b["precision"] != "none"
    if family.startswith("ivf"):
        cls = IVFMaxSimIndex if data.multi else IVFPQ4DIndex
        if family == "ivf":
            if metal:
                opts["use_metal"] = True
            else:
                soar_l = float(b.get("soar_lambda", 0.0))
                opts["soar_lambda"] = soar_l
                opts["soar_spill_frac"] = 0.25 if soar_l > 0.0 else 0.0
                opts["residual_mu_c"] = bool(b.get("residual_mu_c", False))
        idx = cls.build(data.docs, **opts)
        try:
            yield idx, int(idx.total_nbytes)
        finally:
            idx.close()
        return
    if b["codec"] not in V2:
        opts.update(
            codec=b["codec"],
            use_metal=metal,
            e8_fused_encode=b.get("fused", False),
            rerank_precision=None if b["precision"] == "none" else b["precision"],
            include_sigma_u8=bool(need_sigma and b["codec"] == PQ and b["precision"] != "none" and not metal),
        )
    if family == "rid":
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.vpack"
            if b["codec"] in V2:
                pin = write_vpack(path, data.docs, mode=b["codec"])
            else:
                pin = write_vpack_v3(
                    path,
                    data.docs,
                    rid_layout=b["rid_layout"],
                    rerank_sidecar=b.get("sidecar", False),
                    **opts,
                )
            with CompactRetrievalSemanticIndex.from_vpack(
                path, trusted_sidecar_digest=pin, use_metal=metal
            ) as idx:
                yield (
                    idx,
                    sum(p.stat().st_size for p in path.parent.iterdir() if p.is_file()),
                )
        return
    idx = CompressedVPackIndex.build(data.docs, **opts)
    if family == "hybrid":
        from fast_shared.hybrid_retrieval import BM25Index

        text = BM25Index(
            [f"topic{v} document{i}" for i, v in enumerate(data.labels)],
            k1=b["k1"],
            b=b["b"],
        )
        yield (idx, text), int(idx.total_nbytes)
    else:
        yield idx, int(idx.total_nbytes)


def prepare(data, index, b, c, metal, mask):
    from fast_shared.retrieval_index import pack_allow_bitset

    family = b["family"]
    k = c["k"]
    depth = c.get("depth", k)
    filt = c["filter"]
    filters = {}
    if filt != "all":
        if filt == "bitset":
            filters["allow_bitset"] = pack_allow_bitset(mask, data.n)
        elif filt == "mask":
            filters["allow_mask"] = mask
        else:
            filters["allow_ids"] = np.flatnonzero(mask)
    cpu = dict(cpu_backend=c.get("backend", "auto"), max_threads=c.get("threads", 0))
    common = dict(k=k, rerank_top_r=depth, use_metal=metal, **filters)
    if "query_bits" in c:
        common["query_bits"] = c["query_bits"]
    if family == "dense":
        if b["codec"] in OSQ:
            refined = b["precision"] != "none"
            return lambda s: index.search_dense(
                data.q[s],
                k=k,
                rerank_top_r=depth if refined else None,
                use_rerank=refined,
                **filters,
                **cpu,
            )
        extra_dense = {}
        if c.get("rescore_width_z") is not None:
            extra_dense["rescore_width_z"] = c["rescore_width_z"]
        if "rerank_on_cpu" in c:
            extra_dense["rerank_on_cpu"] = c["rerank_on_cpu"]
        return lambda s: index.search_dense(
            data.q[s], **common, **cpu, l5_split_r512=c.get("split", False), **extra_dense
        )
    if family == "maxsim":
        extra_ms = {}
        if c.get("rescore_width_z") is not None:
            extra_ms["rescore_width_z"] = c["rescore_width_z"]
        return lambda s: index.search_maxsim(
            data.q[s],
            **common,
            prune_mode=c.get("prune", "none"),
            siftmax_t_sigma=c.get("sigma"),
            **(
                dict(q_neg=data.neg[s], neg_weight=c["neg_weight"], neg_agg=c["negative"])
                if c["negative"] != "none"
                else {}
            ),
            **extra_ms,
        )
    if family.startswith("ivf"):
        extra = dict(candidate_docs=c["candidate_docs"]) if data.multi else {}
        if not data.multi and metal:
            extra["use_metal"] = True
            if "rerank_on_cpu" in c:
                extra["rerank_on_cpu"] = c["rerank_on_cpu"]
        return lambda s: index.search(
            data.q[s],
            top_k=k,
            rerank_k=depth,
            nprobe=c["nprobe"],
            **cpu,
            **filters,
            **extra,
        )[::-1]
    if family == "hybrid":
        from fast_shared.hybrid_retrieval import HybridRetrievalPipeline

        pipeline = HybridRetrievalPipeline(
            dense_index=index[0],
            bm25_index=index[1],
            dense_rerank_top_r=depth,
            dense_use_metal=metal,
            fusion_mode=c["fusion"],
            bm25_weight=c["bm25_weight"],
            rrf_k=c.get("rrf_k", 60),
        )
        texts = [f"topic{t}" for t in data.topics]
        return lambda s: pipeline.search(texts[s], data.q[s], k=k, mode="hybrid", **filters)
    allowed = None if filt == "all" else (mask.tobytes() if filt == "mask" else np.flatnonzero(mask))
    kwargs = dict(top_k=k, min_cosine=c["floor"], rerank_top_r=depth, allowed_rids=allowed)
    if c["batch"] == 1:
        return lambda s: [index.search_rids(data.q[s.start], **kwargs)]
    return lambda s: index.search_rids_batch(data.q[s], **kwargs)


def unpack(result, rid, count, k):
    if rid:
        if len(result) != count:
            raise ValueError("Missing query rows")
        return result
    ids, scores = map(np.asarray, result)
    if ids.shape != (count, k) or ids.shape != scores.shape or ids.dtype.kind not in "iu":
        raise ValueError(f"Bad output shapes or IDs: {ids.shape}, {scores.shape}, {ids.dtype}")
    if (ids < -1).any() or np.any((ids[:, :-1] == -1) & (ids[:, 1:] != -1)):
        raise ValueError("Malformed padding")
    return [[(int(i), float(v)) for i, v in zip(row, sc) if i != -1] for row, sc in zip(ids, scores)]


def check_row(row, k, mask, floor):
    ids = [i for i, _ in row]
    if len(ids) > k or len(set(ids)) != len(ids):
        raise ValueError("Duplicate or excess result IDs")
    if any(
        isinstance(i, (bool, np.bool_))
        or not isinstance(i, (int, np.integer))
        or not 0 <= i < len(mask)
        or not mask[i]
        for i in ids
    ):
        raise ValueError("Out-of-range or forbidden result ID")
    prev = math.inf
    for _, score in row:
        if not math.isfinite(score) or score > prev or score < floor:
            raise ValueError("Nonfinite, unsorted or below-floor score")
        prev = score
    return ids


def measure(data, index, b, c, metal, repeats):
    subset = c["filter"] if c["filter"] in ("all", "empty") else "subset"
    mask = data.masks[subset]
    fn = prepare(data, index, b, c, metal, mask)
    k, width = c["k"], c["batch"]
    nq = len(data.q)
    slices = [slice(j, min(j + width, nq)) for j in range(0, nq, width)]
    hybrid = b["family"] == "hybrid"
    floor = c.get("floor", -math.inf)
    if not hybrid:
        truth, values = data.truth(subset, c.get("negative", "none"), c.get("neg_weight", 0))
    hits = slots = returned = missing = 0
    gaps = []
    digest = hashlib.sha256()
    for s in slices:
        rows = unpack(fn(s), b["family"] == "rid", s.stop - s.start, k)
        for j, row in enumerate(rows, s.start):
            ids = check_row(row, k, mask, floor)
            digest.update(np.asarray([len(ids), *ids], dtype="<i8").tobytes())
            returned += len(ids)
            if hybrid:
                wanted = min(k, int(np.count_nonzero((data.labels == data.topics[j]) & mask)))
                found = sum(int(data.labels[i] == data.topics[j]) for i in ids)
            else:
                expected = truth[j, :k][values[j, :k] >= floor]
                wanted = len(expected)
                found = len(set(ids).intersection(expected))
            if not ids and wanted and floor <= -1:
                raise ValueError("Empty result for an eligible query")
            hits += found
            slots += wanted
            missing += max(0, wanted - len(ids))
            if found < wanted:
                gaps.append([j, wanted - found])
    out = dict(
        hits=hits,
        slots=slots,
        returned=returned,
        shortfall=missing,
        metric="topic_recall" if hybrid else "recall",
        recall=hits / slots if slots else None,
        missed_queries=len(gaps),
        worst_misses=max((gap for _, gap in gaps), default=0),
        first_misses=gaps[:8],
        ordered_ids_sha256=digest.hexdigest(),
    )
    if repeats:
        times = []
        for _ in range(repeats):
            for s in slices:
                start = perf_counter()
                fn(s)
                times.append(perf_counter() - start)
        out.update(
            qps=nq * repeats / sum(times),
            calls=len(times),
            p50_call_us=float(np.median(times) * 1e6),
            p99_call_us=float(np.percentile(times, 99) * 1e6) if len(times) >= 100 else None,
        )
    return out


def run(args, vp):
    from fast_shared import cpu_kernels
    from fast_shared.vpack_compressed import metal_available

    start = perf_counter()
    grid, overrides = domains(args, vp)
    if args.data_dir:
        docs, q = load_real(args.data_dir)
        args.dim = docs.shape[1]
        if args.n_docs is None:
            args.n_docs = len(docs)
        if args.n_queries is None:
            args.n_queries = len(q)
        if args.n_docs > len(docs) or args.n_queries > len(q):
            raise ValueError("Requested prefix exceeds dataset")
    if args.n_docs is None:
        args.n_docs = 640 if args.full else 48
    if args.n_queries is None:
        args.n_queries = max(16 if args.full else 4, max(grid["batch"]))
    if min(args.n_docs, args.n_queries, args.dim) <= 0 or args.dim % 128 or args.seed < 0 or args.repeats < 0:
        raise ValueError("Invalid shape, seed, or repeats. Dimension must be a multiple of 128")
    if max(grid["batch"]) > args.n_queries or max(grid["k"]) > args.n_docs:
        raise ValueError("Batch exceeds queries or k exceeds documents")
    if args.require_batch_parity:
        if 1 not in grid["batch"] or len(grid["batch"]) < 2:
            raise ValueError("Batch parity requires batch 1 and a larger width")
        grid["batch"] = sorted(grid["batch"])
    if args.max_misses_per_query is not None and args.max_misses_per_query < 0:
        raise ValueError("Expected non-negative --max-misses-per-query")
    if args.min_recall is not None and not 0 <= args.min_recall <= 1:
        raise ValueError("Expected 0 <= min-recall <= 1")
    jobs, counts = plan(grid, overrides, args.metal, args.n_docs, args.shard)
    header = dict(
        full=args.full,
        type="plan",
        version=1,
        grid=grid,
        counts=counts,
        cases=sum(counts.values()),
        builds=len(jobs),
        shard=args.shard,
        metal=args.metal,
        real=bool(args.data_dir),
        docs=args.n_docs,
        dim=args.dim,
        queries=args.n_queries,
        seed=args.seed,
        repeats=args.repeats,
        min_recall=args.min_recall,
        max_misses_per_query=args.max_misses_per_query,
        require_batch_parity=args.require_batch_parity,
    )
    print(json.dumps(header, allow_nan=False), flush=True)
    if args.plan:
        return 0
    if args.metal and not metal_available():
        raise ValueError("Metal requested but unavailable")
    vp.assert_zero_mlx(allow_metal=args.metal)
    header["host"] = vp.detect_host_metadata()
    if args.data_dir:
        header["inputs"] = [
            hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()
            for x in (docs[: args.n_docs], q[: args.n_queries])
        ]
    gated = args.min_recall is not None or args.max_misses_per_query is not None
    results = Counter()
    ranges = {}
    fixtures = {}
    comparisons = 0

    @lru_cache(None)
    def backend(name):
        return cpu_kernels.get_cpu_retrieval_lib(cpu_backend=name)[0]

    def emit(row):
        if stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def record(row, status, **extra):
        results[status] += 1
        if extra.get("recall") is not None:
            spans = ranges.setdefault(row["family"], {})
            for key in (extra["metric"], "qps"):
                value = extra.get("recall" if key == extra["metric"] else key)
                if value is not None:
                    lo, hi = spans.get(key, (value, value))
                    spans[key] = [min(lo, value), max(hi, value)]
        emit(dict(row, status=status, **extra))
        if status == "error" and results[status] <= 4:
            print(vp.sanitize_receipt_text(str(dict(row, **extra))), flush=True)

    if args.jsonl_out:
        args.jsonl_out.parent.mkdir(parents=True, exist_ok=True)
    stream = args.jsonl_out.open("x", encoding="utf8") if args.jsonl_out else None
    try:
        emit(header)
        for b, _ in jobs:
            multi = b["family"] in ("maxsim", "ivf_maxsim")
            if multi not in fixtures:
                fixtures[multi] = Fixture(vp, args, multi, max(grid["k"]))
            data = fixtures[multi]
            t = perf_counter()
            built = False
            try:
                need_sigma = any(z is not None for z in grid.get("rescore_width_z", ()))
                with index_for(data, b, args.metal, need_sigma=need_sigma) as (index, nbytes):
                    built = True
                    build_s = perf_counter() - t
                    scalar_ids = {}
                    for c in cases(grid, b, args.metal, data.n):
                        row = dict(type="case", **b, **c, build_s=build_s, index_bytes=nbytes)
                        try:
                            if "backend" in c:
                                actual = backend(c["backend"])
                                row["resolved_backend"] = actual
                                if c["backend"] not in ("auto", actual):
                                    record(
                                        row,
                                        "unavailable",
                                        reason="backend substitution",
                                    )
                                    continue
                            metrics = measure(data, index, b, c, args.metal, args.repeats)
                        except Exception as exc:
                            record(row, "error", reason=vp.sanitize_receipt_text(repr(exc)))
                            continue
                        recall = metrics["recall"]
                        if recall is None:
                            status = "empty_control" if c["filter"] == "empty" else "no_reference"
                        elif gated:
                            bad = (args.min_recall is not None and recall < args.min_recall) or (
                                args.max_misses_per_query is not None
                                and metrics["worst_misses"] > args.max_misses_per_query
                            )
                            status = "below_target" if bad else "pass"
                        else:
                            status = "measured"
                        if args.require_batch_parity and not c.get("split"):
                            key = tuple((k, v) for k, v in c.items() if k not in ("batch", "split"))
                            if c["batch"] == 1:
                                scalar_ids[key] = metrics["ordered_ids_sha256"]
                            else:
                                comparisons += 1
                                metrics["same_as_scalar"] = scalar_ids.get(key) == metrics["ordered_ids_sha256"]
                                if not metrics["same_as_scalar"]:
                                    status = "batch_mismatch"
                        record(row, status, **metrics)
            except Exception as exc:
                if built:
                    raise
                for c in cases(grid, b, args.metal, data.n):
                    record(
                        dict(type="case", **b, **c),
                        "error",
                        reason=vp.sanitize_receipt_text(repr(exc)),
                    )
            if stream:
                stream.flush()
        vp.assert_zero_mlx(allow_metal=args.metal)
        if sum(results.values()) != header["cases"]:
            raise RuntimeError("Incomplete matrix")
        summary = dict(
            type="summary",
            counts=results,
            batch_comparisons=comparisons,
            ranges=ranges,
            elapsed_s=perf_counter() - start,
        )
        emit(summary)
        print(json.dumps(summary))
        return int(
            bool(
                results["error"]
                or results["below_target"]
                or results["batch_mismatch"]
                or (args.require_batch_parity and (not comparisons or results["unavailable"]))
                or (gated and (results["no_reference"] or results["unavailable"] or not results["pass"]))
                or results["unavailable"] == header["cases"]
            )
        )
    finally:
        if stream:
            stream.close()
