"""Replay frozen application settings against 1,000 disjoint MS MARCO queries."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from bench_vpack_profiles import ROOT, assess, cohere, fingerprint
from fast_shared import vpack_profile


def reference(docs, queries):
    def normalized(x):
        data = np.array(x, dtype="f")
        data /= np.linalg.norm(data, axis=1, keepdims=True)
        return data.astype("d")

    corpus = normalized(docs)
    blocks = []
    for block in np.array_split(normalized(queries), 20):
        scores = block @ corpus.T
        # Stable full sort breaks exact ties by row.
        blocks.append(np.argsort(-scores, axis=1, kind="stable")[:, :10])
    return np.concatenate(blocks)


def main(chip):
    docs, calibration, _ = cohere(ROOT)
    path = Path(__file__).with_name("queries.npy")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "3c193da506b0d01a61cf68733b4048c6f1bb8d28f30b3b401764609fa76220f0"
    q = np.load(path)
    assert len(set(map(fingerprint, q))) == 1000
    assert q.shape == calibration.shape
    assert not set(map(fingerprint, q)).intersection(map(fingerprint, calibration))
    truth = reference(docs, q)
    mask = np.ones(len(docs), dtype=bool)
    result = dict(chip=chip, queries_sha256=digest, truth_sha256=fingerprint(truth), rows={})
    for name in ("general", "local_rag", "interactive", "offline", "high_precision", "agent_memory", "bulk"):
        profile = vpack_profile(name, chip=chip)
        index = profile.build(docs)
        row = dict(codec=profile.codec, precision=profile.precision, depth=profile.depth)
        for width in sorted({1, profile.batch, *([2, 4, 8, 16] if name == "general" else [])}):
            blocks = [profile.search(index, q[i : i + width]) for i in range(0, len(q), width)]
            ids, scores = (np.vstack(values) for values in zip(*blocks, strict=True))
            metrics = assess(ids, scores, truth, mask)
            if width == 1:
                ref_ids = ids
            metrics["changed_order_vs_b1"] = int(np.any(ref_ids != ids, axis=1).sum())
            row[str(width)] = metrics
        result["rows"][name] = row
        print(name, metrics["hits"], flush=True)
        del index
    Path("result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
