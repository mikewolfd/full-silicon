"""Probe compatibility on the original rows plus a fresh seed, then time the real inputs."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from fast_shared import vpack_compressed as vp

from edges import edge_cases
from probe import benches, load_real

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("fixture", type=Path)
    a = ap.parse_args()
    mod = importlib.import_module(a.variant)
    r = {}
    r["edges"] = {}
    for seed in (640, 719, 1635):
        e = edge_cases(mod.encode, seed)
        r["edges"][seed] = e
        print(
            seed,
            [
                (d, v["code_rows_total"], v["scale_rows_total"], v["bias_rows_total"])
                for d, v in e.items()
            ],
            flush=True,
        )
    r["real"] = {}
    for k, x in load_real(a.fixture).items():
        x = vp.fwht128x2(x - x.mean(0), *vp.make_fwht_signs(x.shape[1]))
        resolved = []
        c, s = (
            mod.encode(x, resolved_rows=resolved)
            if a.variant in ("fast_exact", "fast_exact_fma")
            else mod.encode(x)
        )
        b, t = vp.encode_e8_2b(x, use_metal=True)
        record = dict(
            rows_refined=resolved,
            code_words=int((c != b).sum()),
            metadata=int((s.view(np.uint16) != t.view(np.uint16)).sum()),
            rounds=benches(
                lambda: vp.encode_e8_2b(x, use_metal=True), lambda: mod.encode(x), 3
            ),
        )
        print(k, record, flush=True)
        r["real"][k] = record
    Path("result.json").write_text(json.dumps(r, indent=2) + "\n")
