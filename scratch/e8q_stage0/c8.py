"""CPU screen for the 1 bit/dimension E8Q-FS codebook (Fig. 3, arXiv:2612.06162v2)."""

import argparse
import ctypes
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from fast_shared import vpack_compressed as vp
from screen import C4Index, run_fixture


# Each of the eight supports and its complement admits all 16 sign patterns.
_SUPPORTS = [
    (0, 1, 2, 4),
    (0, 1, 3, 7),
    (0, 1, 5, 6),
    (0, 2, 3, 5),
    (0, 2, 6, 7),
    (0, 3, 4, 6),
    (0, 4, 5, 7),
    (0, 1, 2, 3),
]
SUPPORT = np.array(
    [indices for s in _SUPPORTS for indices in (s, sorted(set(range(8)).difference(s)))]
)
SIGN = np.array(list(itertools.product((-0.5, 0.5), repeat=2)), dtype=np.float32)


class C8Index(C4Index):
    def __init__(self, docs, library):
        self.lib = library
        n, dim = docs.shape
        # Two uint8 table contributions per group must fit one uint16 accumulator.
        assert dim % 128 == 0 and 2 * (dim // 8) * 255 <= 65535 and n > 0
        self.n, self.groups = n, dim // 8
        self.signs = vp.make_fwht_signs(dim)
        self.store = docs.astype(np.float16)
        self.mu = docs.mean(0)
        codes = np.zeros(((n + 15) // 16 * 16, self.groups), np.uint8)
        sb = np.zeros((n, 2), np.float16)
        masks = np.zeros((16, 8), np.float32)
        masks[np.arange(16)[:, None], SUPPORT] = 1
        for i in range(0, n, 256):
            x = vp.fwht128x2(docs[i : i + 256] - self.mu, *self.signs).reshape(
                -1, self.groups, 8
            )
            support_scores = np.abs(x) @ masks.T
            chosen = support_scores.argmax(axis=-1).astype(np.uint8)
            selected = np.take_along_axis(x, SUPPORT[chosen], axis=-1)
            positive = (selected >= 0).astype(np.uint8)
            code = (positive[:, :, 0] << 7) | (positive[:, :, 1] << 6) | (chosen << 2)
            codes[i : i + len(x)] = code | (positive[:, :, 2] << 1) | positive[:, :, 3]
            dot = 0.5 * np.abs(selected).sum(axis=(1, 2))
            n2 = (x * x).sum(axis=(1, 2))
            sb[i : i + len(x), 0] = np.divide(
                n2, dot, out=np.zeros_like(dot), where=dot > 0
            )
            sb[i : i + len(x), 1] = -0.5 * n2
        self.scale, self.bias = np.ascontiguousarray(sb.T, dtype=np.float32)
        self.packed = codes.reshape(-1, 16, self.groups).transpose(0, 2, 1).copy()

    def scores(self, qs, *, verify=False):
        rot, _, _, qc = vp.prepare_queries_cpu(qs, self.mu, *self.signs)
        q = rot.reshape(len(qs), self.groups, 8)
        pair0 = (q[:, :, SUPPORT[:, :2]] @ SIGN.T).swapaxes(-1, -2)
        pair1 = q[:, :, SUPPORT[:, 2:]] @ SIGN.T
        table = np.stack(
            [
                pair0.reshape(len(q), self.groups, 64),
                pair1.reshape(len(q), self.groups, 64),
            ],
            axis=2,
        )
        low = table.min(3, keepdims=True)
        step = np.maximum((table - low).max((1, 2, 3)) / 255, 1e-20).astype(np.float32)
        quant = np.ascontiguousarray(
            np.rint((table - low) / step[:, None, None, None]).clip(0, 255),
            dtype=np.uint8,
        )
        offset = low.sum((1, 2, 3))
        out = np.empty((len(q), self.n), np.float32)
        args = [
            a.ctypes.data
            for a in (self.packed, quant, self.scale, self.bias, step, offset)
        ]
        self.lib.scan_c8(
            *args, len(self.packed), self.n, self.groups, len(q), 4, out.ctypes.data
        )
        if verify:
            code = self.packed.transpose(0, 2, 1).reshape(-1, self.groups)[: self.n]
            g = np.arange(self.groups)
            for i in range(len(q)):
                total = quant[i, g, 0, code >> 2].sum(1) + quant[
                    i, g, 1, code & 63
                ].sum(1)
                ref = (
                    total.astype(np.float32) * step[i] + offset[i]
                ) * self.scale + self.bias
                np.testing.assert_allclose(out[i], ref, atol=1e-5)
        return out + qc[:, None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fiqa", type=Path, help="Also measure 20K EmbeddingGemma-2 passages"
    )
    args = parser.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "c8.dylib"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-dynamiclib",
                str(Path(__file__).with_name("c8_scan.cc")),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        lib.scan_c8.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        lib.scan_c8.restype = None
        rng = np.random.default_rng(48)
        x = vp.l2_normalize_f32(rng.normal(size=(131, 1024)).astype(np.float32))
        C8Index(x, lib).scores(x[:5], verify=True)
        for model, dim in [("pplx", 1024), ("emb2", 512)]:
            p = args.cache / f"emb_cache_{model}.npz"
            with p.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            with np.load(p) as archive:
                for suite, key in [("legalbench_rag", "lb1"), ("nanoscifact", "sf")]:
                    base = ("emb2_" if model == "emb2" else "") + key
                    docs = archive[base + "_sub_vecs"][:, :dim].astype(np.float32)
                    qs = archive[base + "_q_vecs"][:, :dim].astype(np.float32)
                    row = run_fixture(
                        docs,
                        qs,
                        model + "_" + suite,
                        lib,
                        index_type=C8Index,
                        bits_per_group=8,
                    )
                    row.update(fixture_sha256=sha, variant="E8Q-FS support-sign 1 bpd")
                    rows.append(row)
                    args.output.write_text(json.dumps(rows, indent=2) + "\n")
                    print(row["dataset"], row["calibration"], flush=True)

        if args.fiqa:
            corpus = args.fiqa / "eg2" / "corpus.npy"
            queries = args.fiqa / "eg2" / "queries.npy"
            docs = np.load(corpus, mmap_mode="r")[:20000]
            qs = np.load(queries, mmap_mode="r")[:128]
            assert docs.shape == (20000, 512) and qs.shape == (128, 512)
            result = run_fixture(
                docs, qs, "fiqa_eg2_20k", lib, index_type=C8Index, bits_per_group=8
            )
            for field, file in [("corpus_sha256", corpus), ("queries_sha256", queries)]:
                with file.open("rb") as f:
                    result[field] = hashlib.file_digest(f, "sha256").hexdigest()
            result["variant"] = "E8Q-FS support-sign 1 bpd"
            rows.append(result)
            args.output.write_text(json.dumps(rows, indent=2) + "\n")
            print(result["dataset"], result["calibration"], flush=True)


if __name__ == "__main__":
    main()
