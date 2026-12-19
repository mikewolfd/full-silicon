"""fs-hgqz SplitZip-Top15-Sentinel: NumPy-oracle ABI, codebook, overflow and negative-control tests (no GPU)."""

from __future__ import annotations

import numpy as np
import pytest

from fast_shared import splitzip as sz
import splitzip_cases as cases


def _roundtrip(page_u16: np.ndarray, cap: int, *, finalize=sz.finalize_meta) -> tuple[np.ndarray, np.ndarray]:
    lo, nib, esc, n_esc = sz.pack_ref(page_u16, cases.DICT15, cap)
    meta, raw_idx = finalize(n_esc, cap)
    raw = page_u16.reshape(-1, sz.PAGE_ELEMS)[raw_idx] if raw_idx.size else None
    return sz.unpack_ref(lo, nib, esc, meta, cases.DICT15, raw, cap).reshape(-1), meta


def _fails_round_trip(page_u16: np.ndarray, cap: int, finalize) -> bool:
    """True when a mutant finalize loses data: a ValueError from the oracle's guard or a bit mismatch both count."""
    try:
        out, _ = _roundtrip(page_u16, cap, finalize=finalize)
    except ValueError:
        return True
    return not np.array_equal(out, page_u16)


@pytest.mark.parametrize(("cap", "expected"), [(64, 1.3194), (96, 1.3126)])
def test_abi_shrink_math_is_the_locked_value(cap: int, expected: float) -> None:
    slot = sz.PAGE_ELEMS + sz.PAGE_ELEMS // 2 + 4 * cap + 4  # lo + nib + esc + meta
    assert sz.PAGE_BYTES == 32768
    assert sz.PAGE_BYTES / slot == pytest.approx(expected, abs=5e-4)


def test_codebook_is_exact_stride1_deterministic_and_selected_purely_by_count() -> None:
    exps = np.repeat(np.arange(20, dtype=np.uint16) + 100, np.arange(20, 0, -1) * 10)  # exp 100 most common
    u = (exps << 7).astype(np.uint16)
    d1, cov1 = sz.build_codebook(u)
    d2, _ = sz.build_codebook(u[::-1].copy())
    assert np.array_equal(d1, d2), "codebook must not depend on element order"
    assert list(d1) == list(range(100, 115)), "top-15 by count, ties toward the smaller exponent"
    assert cov1 == pytest.approx(sum(range(20, 5, -1)) / sum(range(20, 0, -1)))
    few = (np.full(1000, 5, dtype=np.uint16) << 7).astype(np.uint16)
    d4, cov4 = sz.build_codebook(few)
    assert cov4 == 1.0 and len(set(d4.tolist())) == sz.DICT_SIZE, "short codebooks pad with distinct unused exponents"


def test_codebook_does_not_let_a_few_zeros_evict_a_heavy_exponent() -> None:
    """Regression: unconditional 0x00 promotion evicted a 6.6%-mass exponent for one stray zero (spurious gate reject)."""
    exps = np.repeat(np.arange(20, dtype=np.uint16) + 100, np.arange(20, 0, -1) * 10)
    u = np.concatenate([(exps << 7).astype(np.uint16), np.zeros(3, dtype=np.uint16)])
    d, cov = sz.build_codebook(u)
    assert list(d) == list(range(100, 115)) and 0 not in d
    assert cov == pytest.approx((sum(range(20, 5, -1)) * 10) / u.size)


def test_codebook_includes_zero_when_zeros_are_frequent() -> None:
    rng = np.random.default_rng(8)
    page = cases.normal_page(rng)
    page[rng.choice(sz.PAGE_ELEMS, sz.PAGE_ELEMS // 10, replace=False)] = 0  # 10% +0.0
    d, cov = sz.build_codebook(page)
    hist = np.bincount((page >> 7) & 0xFF, minlength=256)
    assert 0 in d, "a 10% zero mass ranks into the top 15 on its own"
    # 16 heavy exponents (15 originals + zero) compete for 15 slots: exactly the lightest one escapes.
    assert cov == pytest.approx(1.0 - np.sort(hist[hist > 0])[0] / page.size)


def test_choose_esc_cap_thresholds() -> None:
    assert sz.choose_esc_cap(0.9999) == 64
    assert sz.choose_esc_cap(0.997) == 96  # mu = 49.15 escapes/page: needs C=96
    assert sz.choose_esc_cap(0.985) == 96


@pytest.mark.parametrize("cap", sz.ESC_CAPS)
def test_oracle_matrix_round_trips_and_raw_iff_overflow(cap: int) -> None:
    for name, n_esc, page in cases.escape_matrix():
        out, meta = _roundtrip(page, cap)
        assert np.array_equal(out, page), name
        is_raw = bool(int(meta[0]) & sz.RAW_BIT)
        assert is_raw == (n_esc > cap), f"{name}: RAW flag must equal (n_esc={n_esc} > C={cap})"
        if not is_raw:
            assert int(meta[0]) == n_esc


@pytest.mark.parametrize("cap", sz.ESC_CAPS)
def test_escape_slots_are_ascending_zero_filled_and_carry_raw_bits(cap: int) -> None:
    rng = np.random.default_rng(3)
    pos = np.sort(rng.choice(sz.PAGE_ELEMS, size=cap - 5, replace=False))
    page = cases.page_with_escapes(rng, pos)
    _, _, esc, n_esc = sz.pack_ref(page, cases.DICT15, cap)
    assert int(n_esc[0]) == pos.size
    assert np.array_equal((esc[0, : pos.size] & 0xFFFF).astype(np.intp), pos), "ascending position order"
    assert np.array_equal((esc[0, : pos.size] >> 16).astype(np.uint16), page[pos]), "slot carries the raw BF16 word"
    assert not esc[0, pos.size :].any(), "unused slots are zero-filled (deterministic output)"


# --- NC1: pre-narrowing overflow check ----------------------------------------------------------------------------


def _finalize_off_by_one(n_esc: np.ndarray, cap: int):
    """MUTANT: treats n_esc == C + 1 as still fitting (``> C + 1``)."""
    n = np.asarray(n_esc, dtype=np.uint32)
    raw_pages = np.flatnonzero(n > np.uint32(cap + 1))
    meta = n.copy()
    meta[raw_pages] = np.uint32(sz.RAW_BIT) | np.arange(raw_pages.size, dtype=np.uint32)
    return meta, raw_pages


@pytest.mark.parametrize("cap", sz.ESC_CAPS)
def test_nc1_u8_wrap_and_c_plus_one_route_to_raw_and_mutants_fail(cap: int) -> None:
    rng = np.random.default_rng(5)
    wrap = cases.page_with_escapes(rng, np.sort(rng.choice(sz.PAGE_ELEMS, 256, replace=False)))
    plus1 = cases.page_with_escapes(rng, np.sort(rng.choice(sz.PAGE_ELEMS, cap + 1, replace=False)))
    for page in (wrap, plus1):
        out, meta = _roundtrip(page, cap)
        assert np.array_equal(out, page) and int(meta[0]) & sz.RAW_BIT, "must route to the dedicated RAW backing"
    assert _fails_round_trip(wrap, cap, cases.finalize_narrow_u8_first), "u8-narrowing mutant must lose a 256-escape page"
    assert _fails_round_trip(plus1, cap, _finalize_off_by_one), "off-by-one mutant must lose a C+1-escape page"
    assert not _fails_round_trip(wrap, cap, sz.finalize_meta), "control sanity: the real finalize passes"


def test_unpack_rejects_overflowed_page_without_raw_bit() -> None:
    rng = np.random.default_rng(6)
    page = cases.page_with_escapes(rng, np.arange(100))
    lo, nib, esc, n_esc = sz.pack_ref(page, cases.DICT15, 64)
    with pytest.raises(ValueError, match="without RAW_BIT"):
        sz.unpack_ref(lo, nib, esc, n_esc, cases.DICT15, None, 64)


# --- NC2: every BF16 bit pattern, RAW backing, bit-flip sensitivity -------------------------------------------------


@pytest.mark.parametrize("cap", sz.ESC_CAPS)
def test_nc2_every_non_codebook_pattern_survives_the_sentinel_path(cap: int) -> None:
    flat = cases.exhaustive_escape_pages(per_page=cap)  # fills each page to exactly C sentinels -> no RAW pages
    out, meta = _roundtrip(flat, cap)
    assert np.array_equal(out, flat)
    assert not any(int(m) & sz.RAW_BIT for m in meta), "every pattern must have gone through the inline sentinel path"
    pats = flat.view(np.uint16)
    for special in (0x0000, 0x8000, 0x0001, 0x007F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1):  # +-0, subnormals, +-Inf, NaNs
        assert (pats == special).any(), f"pattern {special:#06x} missing from the exhaustive set"


def test_nc2_all_65536_patterns_through_raw_backing_with_odd_pages() -> None:
    u16 = cases.exhaustive_dense_and_raw_pages()
    out, meta = _roundtrip(u16, 96)
    assert np.array_equal(out, u16)
    assert all(int(m) & sz.RAW_BIT for m in meta), "94% sentinels per page must land every page in RAW backing"


def test_nc2_mutants_inline_truncation_and_single_bit_flip_fail() -> None:
    u16 = cases.exhaustive_dense_and_raw_pages()

    def finalize_inline_truncate(n_esc: np.ndarray, cap: int):
        """MUTANT: no RAW backing; keeps only the first C escapes inline."""
        return np.minimum(np.asarray(n_esc, dtype=np.uint32), np.uint32(cap)), np.zeros(0, dtype=np.intp)

    assert _fails_round_trip(u16, 96, finalize_inline_truncate), "inline truncation must fail 0.0 ULP"
    good, _ = _roundtrip(u16, 96)
    flipped = good.copy()
    flipped[12345] ^= 1
    assert not np.array_equal(flipped, u16), "the comparator must catch a single-bit (1 ULP) difference"


def test_input_validation_guards_caps_dict15_raw_slots_and_codec_bounds() -> None:
    rng = np.random.default_rng(77)
    page = cases.normal_page(rng)
    with pytest.raises(ValueError, match="esc_cap"):
        sz.pack_ref(page, cases.DICT15, 32)
    with pytest.raises(ValueError, match="esc_cap"):
        sz.finalize_meta(np.array([0], dtype=np.uint32), 256)
    dup_dict = cases.DICT15.copy()
    dup_dict[1] = dup_dict[0]
    with pytest.raises(ValueError, match="distinct"):
        sz.pack_ref(page, dup_dict, 64)
    lo, nib, esc, n_esc = sz.pack_ref(cases.page_with_escapes(rng, np.arange(100)), cases.DICT15, 64)
    meta, _ = sz.finalize_meta(n_esc, 64)
    with pytest.raises(ValueError, match="raw_pages is None"):
        sz.unpack_ref(lo, nib, esc, meta, cases.DICT15, None, 64)
    with pytest.raises(ValueError, match="out of range"):
        sz.unpack_ref(lo, nib, esc, meta, cases.DICT15, np.zeros((0, sz.PAGE_ELEMS), dtype=np.uint16), 64)
    with pytest.raises(ValueError, match="min_cov"):
        sz.SplitZipCodec(min_cov=float("nan"))
    with pytest.raises(ValueError, match="min_shrink"):
        sz.SplitZipCodec(min_shrink=0.0)
