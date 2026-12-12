"""Rerun alternate CVP encoders against the same MLX baseline and edge rows."""

import argparse
import json
from pathlib import Path

from fast_shared import vpack_compressed as vp

import ordered
import resolved
from edges import edge_cases
from probe import audit, benches, load_real

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["ordered", "resolved"])
    ap.add_argument("fixture", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    buffers = None
    if args.variant == "resolved":
        encode = resolved.encode
        source = resolved.resolved_source
        buffers = dict(
            xn="const device float*",
            alphas="const device float*",
            codes="device uint*",
            y="device half*",
        )
    else:
        encode = ordered.encode
        source = ordered.ordered_source
    audits = {
        d: audit(d, "encode", source, buffers) for d in (128, 384, 512, 768, 1024)
    }
    assert all(
        r["status"] == "ok"
        and r["spill_bytes"] == 0
        and not r["const_device_violation"]
        for r in audits.values()
    )
    result = {"audit": audits, "edges": edge_cases(encode), "real": {}}
    for name, x in load_real(args.fixture).items():
        x = vp.fwht128x2(x - x.mean(0), *vp.make_fwht_signs(x.shape[1]))
        codes, sb = encode(x)
        base, base_sb = vp.encode_e8_2b(x, use_metal=True)
        result["real"][name] = dict(
            code_mismatch=int((base != codes).sum()),
            scale_bias_mismatch=int((base_sb != sb).sum()),
            rounds=benches(
                lambda: vp.encode_e8_2b(x, use_metal=True), lambda: encode(x), 2
            ),
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
