"""Isolate per-coset parity edits and float distance comparisons on seed-640 ties."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared import _vpack_e8 as vp
from resolved import resolved_source


def probe(v):
    header = resolved_source(128)["header"]
    src = """
    uint row = thread_position_in_grid.x;
    float vv[8], weights[8];
    for(uint i=0;i<8;i++){vv[i]=v[row*8+i];weights[i]=1.f;}
    uint u0[8],u1[8]; float d0,d1;
    nearest_d8_bounded_w(vv,weights,-1.75f,3.f,u0,d0);
    nearest_d8_bounded_w(vv,weights,-1.25f,3.f,u1,d1);
    for(uint i=0;i<8;i++) {u[row*16+i]=u0[i];u[row*16+8+i]=u1[i];}
    ds[row*2]=d0;ds[row*2+1]=d1;
    """
    fn = mx.fast.metal_kernel(
        name="trace_cvp",
        input_names=["v"],
        output_names=["u", "ds"],
        header=header,
        source=src,
    )
    return fn(  # guard: allow-fp32 — inspect last-bit differences in coset distances
        inputs=[v],
        output_shapes=[(len(v), 2, 8), (len(v), 2)],
        output_dtypes=[mx.uint32, mx.float32],
        grid=(len(v), 1, 1),
        threadgroup=(32, 1, 1),
    )


def trace():
    rng = np.random.default_rng(640)
    results = {}
    for dim in (128, 384, 512, 768, 1024):
        g = rng.normal(size=(8193, dim)).astype(np.float32)
        g = g[:64] * np.float32(1 / np.sqrt(dim))
        g[5:12] = np.rint(g[5:12] * 8) / 8
        x = mx.array(g)
        xn = x / (mx.sqrt(mx.sum(x * x, axis=1) / float(dim))[:, None] + 1e-12)
        r = {}
        for alpha in (0.85, 0.95, 1.05, 1.15):
            v = mx.contiguous((xn * alpha).reshape(-1, 8))
            ur = mx.stack(
                [vp._nearest_d8_bounded_mlx(mx, v - s, 3) for s in (-1.75, -1.25)],
                axis=1,
            )
            y = ur.astype(mx.float32) + mx.array([-1.75, -1.25])[None, :, None]
            dr = mx.stack(
                [mx.sum((v - y[:, i, :]) ** 2, axis=1) for i in (0, 1)], axis=1
            )
            ug, dg = probe(v)
            vv, U, D, C, T = map(np.asarray, (v, ur, dr, ug, dg))
            terms = np.asarray((v[:, None, :] - y) ** 2)
            plain = (vv[:, None, :] - np.asarray(y)) ** np.float32(2)
            seq = np.add.accumulate(terms, axis=-1)[..., -1]
            halves = (
                np.add.accumulate(terms[..., :4], axis=-1)[..., -1]
                + np.add.accumulate(terms[..., 4:], axis=-1)[..., -1]
            )
            folded = np.add.accumulate(terms[..., :4] + terms[..., 4:], axis=-1)[
                ..., -1
            ]
            pair = terms.reshape(len(v), 2, 4, 2).sum(-1)
            tree = (pair[:, :, 0] + pair[:, :, 1]) + (pair[:, :, 2] + pair[:, :, 3])
            sums = {
                name: [int((z != D).sum()), int((z != T).sum())]
                for name, z in dict(
                    seq=seq, halves=halves, folded=folded, tree=tree
                ).items()
            }
            sums["squared_element_mismatches"] = int((terms != plain).sum())
            um = np.any(U != C, axis=(1, 2))
            choose = np.flatnonzero((D[:, 1] < D[:, 0]) != (T[:, 1] < T[:, 0]))
            ex = []
            for i in choose[:8]:
                ex.append(
                    dict(
                        row=int(i // (dim // 8)),
                        block=int(i % (dim // 8)),
                        quantized=vv[i].tolist(),
                        ref=D[i].tolist(),
                        trial=T[i].tolist(),
                        same_d8=not bool(um[i]),
                    )
                )
            r[alpha] = dict(
                d8_changes=int(um.sum()),
                coset_changes=len(choose),
                dist_roundoff_fields=int((D != T).sum()),
                examples=ex,
                orders=sums,
            )
        results[dim] = r
        print(
            dim,
            {
                a: (v["d8_changes"], v["coset_changes"], v["dist_roundoff_fields"])
                for a, v in r.items()
            },
            flush=True,
        )
    return results


if __name__ == "__main__":
    Path("ties.json").write_text(json.dumps(trace(), indent=2) + "\n")
