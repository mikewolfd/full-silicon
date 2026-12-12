"""M5 Stage-0 paired comparison of complete split-plane and full L5 retrieval."""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp


def top(scores, k):
    return mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]


def paired(full, split, query_count):
    order = np.random.default_rng(64).permutation(query_count)
    for fn in (full, split):
        for i in order[:4]:
            mx.eval(fn(int(i)))
    rounds = []
    for rep in range(5):
        plan = (
            ("full", "split", "split", "full")
            if rep % 2 == 0
            else ("split", "full", "full", "split")
        )
        samples = {"full": [], "split": []}
        for mode in plan:
            fn = full if mode == "full" else split
            for i in np.roll(order, rep):
                start = time.perf_counter_ns()
                ids = np.array(fn(int(i)))
                samples[mode].append((time.perf_counter_ns() - start) / 1e6)
                assert ids.shape[-1] == 10
        ms = {k: statistics.median(v) for k, v in samples.items()}
        rounds.append(dict(order=plan, p50_ms=ms, speedup=ms["full"] / ms["split"]))
    return dict(rounds=rounds, speedup=statistics.median(r["speedup"] for r in rounds))


class Layouts:
    def __init__(self, packed, scale_bias, dim):
        w = dim // 32
        self.dim = dim
        self.words = w
        self.old = mx.array(packed)
        self.bits = mx.array(np.ascontiguousarray(packed[:, w : 2 * w]))
        self.tail = mx.array(
            np.ascontiguousarray(
                np.concatenate((packed[:, :w], packed[:, 2 * w :]), axis=1)
            )
        )
        self.sb = mx.array(scale_bias)
        assert self.bits.nbytes + self.tail.nbytes == self.old.nbytes

    def score(self, rotated, const, ids=None):
        if ids is None:
            codes, sb = self.old, self.sb
        else:
            tail = self.tail[ids]
            codes = mx.concatenate(
                (tail[:, : self.words], self.bits[ids], tail[:, self.words :]), axis=1
            )
            sb = self.sb[ids]
        return vp.l5_r4_dense_batch_score_metal(
            rotated, const, codes, sb, compand_mode="none"
        )

    def norms(self):
        # Reuse the stored FP16 bias. Include materializing this temporary in
        # every search; the candidate carries zero extra per-document bytes.
        return mx.sqrt(-2 * self.sb[:, 1].astype(mx.float32)).astype(mx.float16)


def dense(cache, depths):
    count = 196608
    raw = np.load(cache / "vc72_msmarco_cohere_1m/corpus.npy", mmap_mode="r")[:count]
    assert raw.shape == (count, 1024)
    dim = raw.shape[1]
    mu_sum = np.zeros(dim, dtype=np.float64)
    for start in range(0, count, 4096):
        mu_sum += vp.l2_normalize_f32(raw[start : start + 4096]).sum(
            axis=0, dtype=np.float64
        )
    mu = (mu_sum / count).astype(np.float32)
    rng = vp.make_fwht_signs(dim)
    codes, scale_bias = [], []
    for start in range(0, count, 4096):
        docs = vp.l2_normalize_f32(raw[start : start + 4096])
        rotated = vp.fwht128x2(docs - mu, *rng)
        c, sb = vp.encode_l5_r4(rotated, compand_mode="none", use_metal=True)
        codes.append(c)
        scale_bias.append(sb)
    data = Layouts(np.concatenate(codes), np.concatenate(scale_bias), dim)
    queries = np.load(cache / "msmarco_cohere_v3_100k_dev1k_v1/queries.npy")
    queries = mx.array(vp.l2_normalize_f32(queries[:128]))
    transform = [mx.array(v) for v in (mu, *rng)]
    stats = {}
    for depth in depths:
        stats[str(depth)] = {}
        for batch in (1, 8):

            def search(i, use_split):
                query = queries[i * batch : (i + 1) * batch]
                rot, _, _, const = vp.q_center_fwht_pack_metal(query, *transform)
                if not use_split:
                    return top(data.score(rot, const), 10)
                planes, delta = vp.quantize_query_4bit_planes_mlx(rot)
                scores = vp.gw1b_4bq_dense_batch_score_metal(
                    planes, delta, const, data.bits, data.norms(), dim
                )
                picks = top(scores, depth)
                found = []
                for q in range(batch):
                    rescored = data.score(rot[q : q + 1], const[q : q + 1], picks[q])
                    found.append(picks[q][top(rescored[0], 10)])
                return mx.stack(found)

            # Check the split data round-trips through the existing scorer for
            # arbitrary rows before interpreting the timed shortlist.
            sample = mx.array(
                np.random.default_rng(63)
                .choice(count, depth, replace=False)
                .astype(np.int32)
            )
            rotated, _, _, const = vp.q_center_fwht_pack_metal(
                queries[:batch], *transform
            )
            delta = np.max(
                np.abs(
                    np.array(data.score(rotated, const)[:, sample])
                    - np.array(data.score(rotated, const, sample))
                )
            )
            if not delta <= 1e-5:
                raise ValueError(f"Split L5 payload changed scores by {delta}")
            stats[str(depth)][str(batch)] = paired(
                lambda i: search(i, False), lambda i: search(i, True), 16
            )
            print("dense", batch, stats[str(depth)][str(batch)]["speedup"], flush=True)
    return dict(count=count, dim=dim, rows=stats)


def segment_maxsim(scores, offsets):
    docs = len(offsets) - 1
    q, n = scores.shape
    kern = vp._build_fp16_maxsim_sims_reduce_kernel()
    (result,) = kern(
        inputs=[scores, mx.array(offsets), mx.array([1, q, docs, n], dtype=mx.uint32)],
        output_shapes=[(docs,)],
        output_dtypes=[mx.float32],
        grid=(((docs + 3) // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return result


def maxsim(cache, depths):
    path = cache / "vc72_bge_msmarco_256"
    docs = np.load(path / "maxsim_tokens.npy")
    original = np.load(path / "doc_offsets.npy")
    qs = vp.l2_normalize_f32(np.load(path / "maxsim_queries.npy"))
    index = vp.CompressedVPackIndex.build(
        docs,
        codec="l5_r4",
        l5_compand_mode="none",
        include_rerank_fp16=False,
        use_metal=True,
    )
    repeats = (196608 + len(docs) - 1) // len(docs)
    offsets = np.concatenate(
        ([0], np.cumsum(np.tile(np.diff(original), repeats)))
    ).astype(np.int32)
    gpu_offsets = mx.array(offsets)
    data = Layouts(
        np.tile(index.codes_u32, (repeats, 1)),
        np.tile(index.scale_bias_f16, (repeats, 1)),
        index.dim,
    )
    transform = [
        mx.array(v)
        for v in (index.mu_f32, *vp.make_fwht_signs(index.dim, index.fwht_seed))
    ]
    queries = mx.array(qs)

    results = {}
    for depth in depths:

        def search(i, mode):
            rot, qb, qn, qc = vp.q_center_fwht_pack_metal(queries[i], *transform)
            if mode == "per_token":
                blocks = [
                    data.score(rot[t : t + 1], qc[t : t + 1])
                    for t in range(rot.shape[0])
                ]
                return top(segment_maxsim(mx.concatenate(blocks, axis=0), offsets), 10)
            if mode == "q_tiled":
                return top(segment_maxsim(data.score(rot, qc), offsets), 10)
            scores = vp.gw1b_maxsim_score_metal(
                qb, qn, qc, data.bits, data.norms(), gpu_offsets, index.dim
            )
            selected = np.asarray(top(scores, depth))
            starts = offsets[selected]
            lens = offsets[selected + 1] - starts
            sub_offsets = np.concatenate(([0], np.cumsum(lens))).astype(np.int32)
            token_ids = np.arange(sub_offsets[-1]) + np.repeat(
                starts - sub_offsets[:-1], lens
            )
            exact_scores = segment_maxsim(
                data.score(rot, qc, mx.array(token_ids.astype(np.int32))), sub_offsets
            )
            return mx.array(selected)[top(exact_scores, 10)]

        results[str(depth)] = {}
        for baseline in ("per_token", "q_tiled"):
            result = paired(
                lambda i: search(i, baseline), lambda i: search(i, "split"), len(qs)
            )
            results[str(depth)][baseline] = result
            print("maxsim", depth, baseline, result["speedup"], flush=True)
    return dict(
        tokens=int(offsets[-1]),
        documents=len(offsets) - 1,
        repeats=repeats,
        unique_documents=len(original) - 1,
        query_tokens=qs.shape[1],
        rows=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/fast-silicon"
    )
    parser.add_argument("--out", type=Path, default=Path("speed.json"))
    parser.add_argument("--depth", type=int, nargs="+", default=[256, 512])
    args = parser.parse_args()
    mx.set_memory_limit(5 * 1024**3)
    result = dict(rerank_depth=args.depth, dense=dense(args.cache, args.depth))
    gc.collect()
    mx.clear_cache()
    result["maxsim"] = maxsim(args.cache, args.depth)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
