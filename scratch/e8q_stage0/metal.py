"""Use the production 16-entry PQ lookup/scoring and FP16 refinement with an 8D C4 query LUT."""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp
from screen import C4Index, c4, exact_ids, recall


class MetalC4(vp.CompressedVPackIndex):
    def _score_dense_stage1_metal(self, mx, bufs, q_mx, *, query_bits):
        q, _, _, constants = vp.q_center_fwht_pack_metal(
            q_mx, bufs["mu"], bufs["r1"], bufs["r2"]
        )
        qn = len(q)
        lut = mx.contiguous(q.reshape(qn, -1, 8) @ self.roots.T)
        # Each E8 group has one 4-bit code, so the packed layout matches PQ at D/2.
        layout_dim = self.dim // 2
        if qn == 1:
            kernel, tile = vp._build_pq4d_c16_dense_kernel(
                layout_dim, use_scale_bias=True
            )
            qgroups = 1
        else:
            kernel, tile = vp._build_pq4d_c16_dense_qtiled_kernel(
                layout_dim, q_tile=4, use_fp16_sram=True, use_scale_bias=True
            )
            qgroups = (qn + 3) // 4
        (scores,) = kernel(  # guard: allow-fp32 — retrieval rank scores match the production ABI
            inputs=[lut, constants, bufs["codes"], bufs["scale_bias"]],
            output_shapes=[(qn, self.num_vectors)],
            output_dtypes=[mx.float32],
            grid=(((self.num_vectors + tile - 1) // tile) * 128, qgroups, 1),
            threadgroup=(128, 1, 1),
        )
        return scores


def evaluate(path, n, target=0.99, queries=None):
    docs = vp.l2_normalize_f32(
        np.load(path / "corpus.npy", mmap_mode="r")[:n].astype(np.float32)
    )
    qs = vp.l2_normalize_f32(
        np.load(queries or path / "queries.npy", mmap_mode="r")[:128].astype(np.float32)
    )
    assert len(docs) == n and len(qs) >= 64
    c4index = C4Index(docs, None)
    packed = (
        c4index.packed.transpose(0, 2, 1)
        .copy()
        .reshape(-1, docs.shape[1] // 16)[: len(docs)]
        .view(np.uint32)
    )
    c = MetalC4(
        codec="gw1b_fwht",
        dim=docs.shape[1],
        mu_f32=c4index.mu,
        fwht_seed=vp.DEFAULT_FWHT_SEED,
        codes_u32=packed,
        scale_bias_f16=c4index.sb,
        rerank_fp16=c4index.store,
    )
    c.roots = mx.array(c4())
    pq = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", use_metal=True)
    truth = exact_ids(qs, c4index.store)
    # Check the dispatch against an independent float-LUT implementation.
    qr, _, _, const = vp.prepare_queries_cpu(qs[:4], c4index.mu, *c4index.signs)
    byte = c4index.packed.transpose(0, 2, 1).reshape(-1, docs.shape[1] // 16)[:64]
    nib = np.stack([byte & 15, byte >> 4], axis=-1).reshape(64, -1)
    lut = qr.reshape(4, -1, 8) @ c4().T
    expect = (
        (lut[:, np.arange(nib.shape[1]), nib].sum(-1)) * c4index.scale[:64]
        + c4index.bias[:64]
        + const[:, None]
    )
    got = c.score_dense(qs[:4], use_metal=True)[:, :64]
    error = float(np.max(np.abs(expect - got)))
    assert error < 0.002, error
    result = dict(
        dataset=path.name,
        n=len(docs),
        dimensions=docs.shape[1],
        queries=len(qs),
        target=target,
        metal_score_max_abs_err=error,
    )
    depths = []
    cal = {}
    for idx, name in ((c, "e8q"), (pq, "pq4d")):
        cal[name] = []
        for depth in (10, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            ids = np.concatenate(
                [
                    idx.search_dense(
                        qs[i : i + 16], k=10, rerank_top_r=depth, use_metal=True
                    )[0]
                    for i in range(0, len(qs), 16)
                ]
            )
            r = recall(ids, truth)
            cal[name].append([depth, r])
            if r >= target:
                break
        depths.append(depth)
    result["calibration"] = cal
    times = {}
    for batch in (1, 4, 16):
        rr = []
        for rep in range(3):
            samples = [[], []]
            for arm in (0, 1, 1, 0) if rep % 2 == 0 else (1, 0, 0, 1):
                idx = (c, pq)[arm]
                depth = depths[arm]
                t = time.perf_counter()
                for i in range(0, 64, batch):
                    idx.search_dense(
                        qs[i : i + batch], k=10, rerank_top_r=depth, use_metal=True
                    )
                samples[arm].append((time.perf_counter() - t) / 64)
            e, p = map(statistics.mean, samples)
            rr.append(
                dict(
                    e8q_ms_per_query=e * 1e3,
                    pq4d_ms_per_query=p * 1e3,
                    e8q_throughput_over_pq4d=p / e,
                )
            )
        times[str(batch)] = rr
    result["rounds"] = times
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--queries", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.source, args.n, queries=args.queries), indent=2) + "\n"
    )
