"""Training-free E8Q-FS C4 Stage-0 on held-out queries and real passages."""

import argparse
import ctypes
import hashlib
import itertools
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from fast_shared import cpu_kernels as ck
from fast_shared import vpack_compressed as vp
from scripts.bench_lib.vpack_peers import _vpack_cpu_search_with_threads


def c4():
    # Symmetry-balanced even-sign block on two complementary four-coordinate supports.
    # Source: section 5.1, https://arxiv.org/html/2612.06162v2
    roots = []
    for start in (0, 4):
        for signs in itertools.product((-0.5, 0.5), repeat=4):
            if signs.count(-0.5) % 2:
                continue
            root = np.zeros(8, np.float32)
            root[start : start + 4] = signs
            roots.append(root)
    roots = np.stack(roots)
    assert roots.shape == (16, 8) and np.all(roots.T @ roots == 2 * np.eye(8))
    return roots


class C4Index:
    def __init__(self, docs, library):
        self.lib = library
        self.codebook = c4()
        n, d = docs.shape
        if n == 0 or d % 128 or not 128 <= d <= 2048:
            raise ValueError(
                "C4 needs nonempty rows and a supported FWHT dimension in [128, 2048]"
            )
        self.n = n
        self.groups = d // 8
        self.signs = vp.make_fwht_signs(d)
        self.store = docs.astype(np.float16)
        self.mu = docs.mean(0)
        native = np.zeros(((n + 15) // 16 * 16, d // 16), np.uint8)
        self.sb = np.zeros((n, 2), np.float16)
        for i in range(0, n, 512):
            x = vp.fwht128x2(docs[i : i + 512] - self.mu, *self.signs)
            products = x.reshape(len(x), self.groups, 8) @ self.codebook.T
            codes = products.argmax(2).astype(np.uint8)
            native[i : i + len(x)] = codes[:, ::2] | (codes[:, 1::2] << 4)
            dot = products.max(2).sum(1)
            n2 = (x * x).sum(1)
            self.sb[i : i + len(x), 0] = np.divide(
                n2, dot, out=np.zeros_like(dot), where=dot > 0
            )
            self.sb[i : i + len(x), 1] = -0.5 * n2
        self.packed = native.reshape(-1, 16, d // 16).transpose(0, 2, 1).copy()
        self.scale, self.bias = np.ascontiguousarray(self.sb.T, dtype=np.float32)

    def scores(self, qs):
        if len(qs) == 0:
            return np.empty((0, self.n), np.float32)
        qrot, _, _, qc = vp.prepare_queries_cpu(
            vp.l2_normalize_f32(qs), self.mu, *self.signs
        )
        lut = qrot.reshape(len(qs), self.groups, 8) @ self.codebook.T
        low = lut.min(2, keepdims=True)
        step = np.maximum((lut - low).max((1, 2)) / 255, 1e-20).astype(np.float32)
        table = np.rint((lut - low) / step[:, None, None]).clip(0, 255).astype(np.uint8)
        offset = low.sum(1).ravel()
        out = np.empty((len(qs), self.n), np.float32)
        pointers = [
            x.ctypes.data
            for x in (self.packed, table, self.scale, self.bias, step, offset)
        ]
        self.lib.scan(
            *pointers,
            len(self.packed),
            self.n,
            self.groups,
            len(qs),
            4,
            out.ctypes.data,
        )
        return out + qc[:, None]

    def check_lookup(self, qs):
        qr, _, _, qc = vp.prepare_queries_cpu(qs, self.mu, *self.signs)
        lut = qr.reshape(len(qs), self.groups, 8) @ self.codebook.T
        byte = self.packed.transpose(0, 2, 1).reshape(-1, self.groups // 2)[:64]
        nib = np.stack([byte & 15, byte >> 4], axis=2).reshape(64, -1)
        expected = (
            lut[:, np.arange(self.groups), nib].sum(-1) * self.scale[:64]
            + self.bias[:64]
            + qc[:, None]
        )
        actual = self.scores(qs)[:, :64]
        # Each lookup entry rounds within half a global quantization step.
        steps = (lut.max(2) - lut.min(2)).max(1) / 255
        bound = self.groups * 0.5 * steps[:, None] * self.scale[:64] + 1e-5
        assert np.all(np.abs(expected - actual) <= bound)
        return float(np.abs(expected - actual).max())

    def search(self, qs, depth):
        scores = self.scores(qs)
        ids = np.ascontiguousarray(
            np.argpartition(-scores, depth - 1, axis=1)[:, :depth], dtype=np.int32
        )
        return ck.rerank_dense_fp16_candidates_fast(
            qs, self.store, ids, k=10, max_threads=4
        )[0]


def exact_ids(qs, store):
    return np.argpartition(-(qs @ store.astype(np.float32).T), 9, axis=1)[:, :10]


def recall(ids, gt):
    return sum(len(set(pred) & set(truth)) for pred, truth in zip(ids, gt)) / (
        len(gt) * 10
    )


def run_fixture(
    docs, qs, name, lib, *, index_type=C4Index, bits_per_group=4, peer="pq4d"
):
    docs = vp.l2_normalize_f32(docs)
    qs = vp.l2_normalize_f32(qs)
    exact = exact_ids(qs, docs.astype(np.float16))
    idx = index_type(docs, lib)
    if peer == "pq4d":
        pq = vp.CompressedVPackIndex.build(docs, codec="pq4d_c16", use_metal=False)

        def pq_search(q, depth):
            return _vpack_cpu_search_with_threads(
                pq,
                q,
                k=10,
                rerank_top_r=depth,
                query_bits=4,
                fastscan=True,
                cpu_backend="neon",
                max_threads=4,
                ck_mod=ck,
                vp_mod=vp,
            )[0]

        peer_search = pq_search
        peer_scan_bytes = docs.shape[1] // 8 + 4
    elif peer == "binary_int8":
        from fast_shared.retrieval_index import CompactRetrievalIndex

        compact = CompactRetrievalIndex(
            docs,
            mode="binary_int8",
            include_rerank_fp16=True,
            cpu_backend="neon",
            max_threads=4,
        )

        def peer_search(q, depth):
            return compact.search(
                q, k=10, rerank_top_r=depth, rerank_top_f16=min(64, depth)
            )[0]

        peer_scan_bytes = compact.binary_u8.shape[1] + docs.shape[1] + 2
    else:
        raise ValueError(peer)
    fns = [idx.search, peer_search]
    target = 0.998 if "legalbench" in name else 0.99
    depths = (10, 16, 32, 64, 128, 256, 512, 1024, 2048)
    measurements = {}
    chosen = []
    for label, search in zip(("e8q", peer), fns):
        perf = []
        for depth in depths:
            if depth > len(docs):
                break
            pred = np.concatenate(
                [search(qs[i : i + 16], depth) for i in range(0, len(qs), 16)]
            )
            perf.append([depth, recall(pred, exact)])
            if perf[-1][1] >= target:
                break
        measurements[label] = perf
        chosen.append(perf[-1][0])
    times = {}
    for batch in (1, 4, 16):
        queries = qs[: min(64, (len(qs) // batch) * batch)]
        rounds = []
        for rep in range(3):
            samples = [[], []]
            for arm in (0, 1, 1, 0) if rep % 2 == 0 else (1, 0, 0, 1):
                start = time.perf_counter()
                for i in range(0, len(queries), batch):
                    fns[arm](queries[i : i + batch], chosen[arm])
                samples[arm].append((time.perf_counter() - start) / len(queries))
            e8, pqtime = map(statistics.mean, samples)
            rounds.append(
                {
                    "e8q_ms_per_query": e8 * 1e3,
                    peer + "_ms_per_query": pqtime * 1e3,
                    "e8q_throughput_over_" + peer: pqtime / e8,
                }
            )
        times[str(batch)] = rounds
    return dict(
        dataset=name,
        documents=len(docs),
        queries=len(qs),
        dimensions=docs.shape[1],
        code_and_metadata_bytes_per_vector={
            "e8q": docs.shape[1] * bits_per_group // 64 + 4,
            peer: peer_scan_bytes,
        },
        shared_rerank_bytes_per_vector=docs.shape[1] * 2,
        target=target,
        calibration=measurements,
        rounds=times,
        max_abs_float_lut_error=idx.check_lookup(qs[:4])
        if type(idx) is C4Index
        else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "scan.dylib"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-dynamiclib",
                str(Path(__file__).with_name("scan.cc")),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        lib.scan.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        lib.scan.restype = None
        for model, dim in [("pplx", 1024), ("emb2", 512)]:
            p = args.cache / f"emb_cache_{model}.npz"
            with np.load(p) as data:
                prefix = "emb2_" if model == "emb2" else ""
                for suite, key in [("legalbench_rag", "lb1"), ("nanoscifact", "sf")]:
                    base = prefix + key
                    docs = data[base + "_sub_vecs"][:, :dim].astype(np.float32)
                    qs = data[base + "_q_vecs"][:, :dim].astype(np.float32)
                    row = run_fixture(docs, qs, model + "_" + suite, lib)
                    row["fixture_sha256"] = hashlib.file_digest(
                        p.open("rb"), "sha256"
                    ).hexdigest()
                    rows.append(row)
                    print(row["dataset"], row["calibration"], flush=True)
                    args.output.write_text(json.dumps(rows, indent=2) + "\n")
