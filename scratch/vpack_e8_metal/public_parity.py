"""Exercise public fused encoding across adversarial dimensions and compile both kernels."""

from functools import partial
import json
from pathlib import Path

from fast_shared import vpack_compressed as vp
from fast_shared._vpack_e8_encode_metal import kernel_spec
from probe import audit
from edges import edge_cases
from boundaries import check as boundaries


def encode(x):
    return vp.encode_e8_2b(x, use_metal=True, fused=True)


if __name__ == "__main__":
    r = {}
    r["stress"] = {s: edge_cases(encode, s) for s in (640, 719, 1635)}
    r["boundaries"] = boundaries(encoders=(("public", encode),))
    r["audit"] = {}
    for exact in (True, False):
        spec = partial(kernel_spec, exact=exact)
        ptrs = dict(
            xn="const device float*",
            alphas="const device float*",
            codes="device uint*",
            selected="device half*",
        )
        if exact:
            ptrs["exponent"] = "const device float*"
        else:
            ptrs.update(
                src="const device float*",
                norms="const device float*",
                flags="device uint*",
            )
        r["audit"][str(exact)] = {
            d: audit(d, "encode", spec, ptrs) for d in (128, 384, 512, 768, 1024)
        }
    print(
        "field14",
        {
            k: [(d, v["status"], v["spill_bytes"]) for d, v in a.items()]
            for k, a in r["audit"].items()
        },
        flush=True,
    )
    Path("public_parity.json").write_text(json.dumps(r, indent=2) + "\n")
