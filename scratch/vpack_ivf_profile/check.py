"""Quick dispatch and score-cutoff witnesses on a small index."""

import json
from pathlib import Path
import sys
import numpy as np
import serve

print(serve.probe_ties())
docs = np.random.default_rng(55).normal(size=(5120, 128)).astype("f")
idx = serve.vpack_ivf.IVFPQ4DIndex.build(docs, nlist=16, max_threads=4)
q = docs[:192]
fns = serve.shared(idx, 4, 64)
for name in ("fp16", "grouped9"):
    index = serve.CompressedVPackIndex.build(docs, codec="pq4d_c16", rerank_precision=name, use_metal=False)
    fns[name] = serve.partial(index.search_dense, k=10, rerank_top_r=64, use_metal=False, max_threads=4)
for name, fn in fns.items():
    print(name, serve.dispatch(fn, name, q[:4]))
old, new = [fns[name](q[:4]) for name in ("old", "native")]
np.testing.assert_array_equal(old[0], new[0])
mask = old[1] > new[1]
i, j = np.argwhere(mask)[0]
witness = dict(
    chip=sys.argv[2],
    row=int(i),
    rank=int(j + 1),
    document=int(old[0][i, j]),
    old=float(old[1][i, j]),
    native=float(new[1][i, j]),
)
print(witness)
print(serve.pair(fns, "old", q, 4)["calls"])
Path("result.json").write_text(json.dumps(witness))
