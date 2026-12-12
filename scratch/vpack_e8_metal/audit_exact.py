"""Compile the corrected distance and row-selection kernels for the Stage-0 dimensions."""

import json
from pathlib import Path
import fast_exact
import precise_row
import vectorized
import vectorized_fma
import fast_exact_fma
from probe import audit

base = {
    "src": "const device float*",
    "xn": "const device float*",
    "norms": "const device float*",
    "alphas": "const device float*",
    "exponent": "const device float*",
    "codes": "device uint*",
}
cases = {
    "guarded": (fast_exact.source, dict(base, y="device half*", flag="device uint*")),
    "precise_row": (precise_row.source, dict(base, selected="device half*")),
    "vectorized": (
        vectorized.source,
        {
            k: v
            for k, v in dict(base, y="device half*").items()
            if k not in ("src", "norms")
        },
    ),
}
cases["guard_fma"] = (fast_exact_fma.source, cases["guarded"][1])
cases["vector_fma"] = (vectorized_fma.source, cases["vectorized"][1])
if __name__ == "__main__":
    out = {}
    for name, (source, buffers) in cases.items():
        out[name] = {
            d: audit(d, "encode", source, buffers) for d in (128, 384, 512, 768, 1024)
        }
        print(
            name,
            [(d, r["status"], r["spill_bytes"]) for d, r in out[name].items()],
            flush=True,
        )
    Path("audit.json").write_text(json.dumps(out, indent=2) + "\n")
