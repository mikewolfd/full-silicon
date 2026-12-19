"""Shared SplitZip test pages: a fixed codebook makes escape counts and positions exact (fs-hgqz)."""

from __future__ import annotations

import numpy as np

from fast_shared import splitzip as sz

# 15 typical-magnitude exponents; deliberately excludes 0x00 (zeros/subnormals) and 0xFF (Inf/NaN) so both escape.
DICT15 = np.arange(0x70, 0x7F, dtype=np.uint8)
_ESC_EXPS = np.array([e for e in range(256) if e not in set(DICT15.tolist())], dtype=np.uint16)

# Escape counts straddling every C / u8 / thread-chunk boundary of the 16,384-element page.
ESC_COUNTS = (0, 1, 2, 31, 32, 33, 63, 64, 65, 95, 96, 97, 255, 256, 257, 512, 1024)


def _word(sign: np.ndarray, exp: np.ndarray, mant: np.ndarray) -> np.ndarray:
    return ((sign.astype(np.uint16) << 15) | (exp.astype(np.uint16) << 7) | mant.astype(np.uint16)).astype(np.uint16)


def normal_page(rng: np.random.Generator) -> np.ndarray:
    n = sz.PAGE_ELEMS
    return _word(rng.integers(0, 2, n), rng.choice(DICT15, n), rng.integers(0, 128, n))


def page_with_escapes(rng: np.random.Generator, positions: np.ndarray) -> np.ndarray:
    """A normal page whose elements at ``positions`` carry a non-codebook exponent (sign/mantissa random)."""
    page = normal_page(rng)
    pos = np.asarray(positions, dtype=np.intp)
    page[pos] = _word(rng.integers(0, 2, pos.size), rng.choice(_ESC_EXPS, pos.size), rng.integers(0, 128, pos.size))
    return page


def position_cases(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Deterministic position sets for ``n`` escapes: spread, head, tail and one-per-64-element-thread-chunk."""
    top = sz.PAGE_ELEMS
    out = {
        "spread": np.sort(rng.choice(top, size=n, replace=False)),
        "head": np.arange(n),
        "tail": np.arange(top - n, top),
        "chunk_stride": np.arange(n) * 64 % top if n <= top // 64 else np.arange(n),
    }
    return {k: np.unique(v) for k, v in out.items()}


def escape_matrix(seed: int = 20261217):
    """Yield ``(name, n_escapes, page)`` over `ESC_COUNTS` x `position_cases`."""
    rng = np.random.default_rng(seed)
    for n in ESC_COUNTS:
        for kind, pos in position_cases(rng, n).items():
            yield f"n{n}_{kind}", int(pos.size), page_with_escapes(rng, pos)


def exhaustive_escape_pages(per_page: int = 64) -> np.ndarray:
    """Pages carrying every BF16 pattern whose exponent is NOT in `DICT15` as a sentinel escape (``per_page`` each)."""
    rng = np.random.default_rng(11)
    pats = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    esc_pats = pats[~np.isin((pats >> 7) & 0xFF, DICT15)]
    n_pages = -(-esc_pats.size // per_page)
    pages = np.stack([normal_page(rng) for _ in range(n_pages)])
    idx = np.arange(esc_pats.size)
    pages[idx // per_page, (idx % per_page) * 251 % sz.PAGE_ELEMS] = esc_pats  # 251 is prime -> distinct positions
    return pages.reshape(-1)


def exhaustive_dense_and_raw_pages() -> np.ndarray:
    """Four pages holding all 65,536 patterns in order (94% sentinels -> every page falls to the RAW backing)."""
    return np.arange(65536, dtype=np.uint32).astype(np.uint16)


def finalize_narrow_u8_first(n_esc: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """MUTANT of `sz.finalize_meta` that narrows the count to u8 BEFORE comparing with C (n_esc=256 wraps to 0)."""
    narrow = np.asarray(n_esc, dtype=np.uint32).astype(np.uint8)
    raw_pages = np.flatnonzero(narrow > np.uint8(cap))
    meta = np.asarray(n_esc, dtype=np.uint32).copy()
    meta[raw_pages] = np.uint32(sz.RAW_BIT) | np.arange(raw_pages.size, dtype=np.uint32)
    return meta, raw_pages
