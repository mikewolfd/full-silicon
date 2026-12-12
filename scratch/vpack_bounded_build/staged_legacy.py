"""Generate old-builder 1M M5 array hashes using disk-backed intermediates."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
from fast_shared import vpack_compressed as vp
from fast_shared._vpack_packed10 import encode_rows


def main():
    folder = Path.home() / ".cache/fast-silicon/vc72_msmarco_cohere_1m"
    raw = np.load(folder / "corpus.npy", mmap_mode="r")
    assert raw.shape == (1_000_000, 1024)
    n, dim = raw.shape
    chunk = 16384
    names = ("refine_fp16", "high", "low", "scales")
    hashes = {name: hashlib.sha256() for name in names}
    with TemporaryDirectory() as tmp:
        if shutil.disk_usage(tmp).free < raw.size * 4 + (1 << 30):
            raise RuntimeError("Staged reference needs 5 GiB of temporary disk space")
        path = Path(tmp) / "rows.f32"
        with path.open("wb") as file:
            for start in range(0, n, chunk):
                rows = vp.l2_normalize_f32(raw[start : start + chunk])
                assert np.all(np.linalg.norm(rows, axis=-1) >= np.float32(1e-6))
                rows.tofile(file)
                parts = (rows.astype(np.float16), *encode_rows(rows))
                for key, arr in zip(names, parts, strict=True):
                    hashes[key].update(memoryview(arr.reshape(-1)).cast("B"))
        staged = np.memmap(path, mode="r", dtype=np.float32, shape=(n, dim))
        mu = np.mean(staged, axis=0, dtype=np.float64).astype(np.float32)
        mu_mx = mx.array(mu)
        signs = tuple(mx.array(a) for a in vp.make_fwht_signs(dim, vp.DEFAULT_FWHT_SEED))
        # Legacy rotation used 16,384 rows at a time. Replace each normalized block
        # in its file after MLX has materialized the block, before the next read.
        with path.open("r+b", buffering=0) as file:
            for start in range(0, n, chunk):
                block = np.array(staged[start : start + chunk])
                rotated = vp.fwht128x2_mlx(mx.array(block) - mu_mx, *signs, chunk_rows=chunk)
                mx.eval(rotated)
                np.array(rotated, dtype=np.float32).tofile(file)
        cb, codes, sb = vp.fit_and_encode_pq4d_c16(
            staged, iters=8, seed=vp.DEFAULT_FWHT_SEED + 1, use_metal=True, return_scale_bias=True
        )
        del staged
    arrays = dict(mu=mu, codebook=cb, codes=codes, scale_bias=sb)
    digests = {k: hashlib.sha256(memoryview(a.reshape(-1)).cast("B")).hexdigest() for k, a in arrays.items()}
    digests.update({k: h.hexdigest() for k, h in hashes.items()})
    result = dict(n=n, dim=dim, sha256=digests, source=json.loads((folder / "sha.json").read_text()))
    Path("result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
