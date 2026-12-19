"""Pure-CPU adversarial witness & live-contract tests for fs-pe4p / fs-l9sl (ml #176).

Demonstrates:
1. On a 4-way set-associative LRU cache (mirroring ``ZipfianPackedPLECache`` with
   ``_splitmix64_u64`` set hashing and ``0xFFFFFFFF`` empty tags), gating *only* full-set
   evictions with a 1-bit doorkeeper (``bypass_doorkeeper_when_empty_way_exists=True``)
   strictly dominates unconditional empty-way gating:
     - For **exact** doorkeepers (``bloom_bits=0``): miss count ``<=`` on 100% (200/200) of
       randomized request sequences, with the exact step-by-step potential invariant
       ``misses_uncond(t) - misses_full_set(t) >= sum_s |U_s(t) \\ F_s(t)| >= 0`` verified at
       every step of all 200 randomized traces, and strictly ``<`` on cold-fill witnesses.
     - For **finite lossy Bloom** doorkeepers (``bloom_bits > 0``): aggregate/statistical
       dominance holds strongly under real hash collisions, while an explicit 9-step Bloom
       false-positive counterexample (``[0, 64, 1, 2, 6, 6, 7, 7, 64]`` on ``S=1, bloom_bits=64``)
       honestly witnesses why pointwise exact-set dominance does not extend to lossy Bloom filters.
2. Unconditional empty-way 1-bit doorkeeper gating inflates misses by ``>= 14%`` on
   cold-fill / medium-working-set Zipfian PLE traces (matching ``ml #176``'s
   ``+14.37%..+18.76%`` regression), whereas full-set-only gating avoids cold-fill tax
   while still providing scan resistance once sets fill.
3. Boot-time hot-seed preloading requires ``bypass_doorkeeper=True`` so single-pass hot
   rows populate empty ways immediately rather than getting silently dropped.
4. Live production ``fast_shared._llm_cpu_kernels`` (zero-MLX) and ``ZipfianPackedPLECache``
   (lazily MLX-guarded for Linux x86_64) freely admit into empty ways and accept
   ``bypass_doorkeeper`` cleanly.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from fast_shared._llm_cpu_kernels import ple_cache_insert_cpu, ple_cache_probe_cpu

_EMPTY_TAG = np.uint32(0xFFFFFFFF)


def _splitmix64_u64(x: np.ndarray) -> np.ndarray:
    """Exact mirror of ``fast_qwen4.ple._splitmix64_u64`` (zero-MLX pure NumPy)."""
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


class _FourWayDoorkeeperCache:
    """Deterministic 4-way set-associative LRU cache with configurable 1-bit doorkeeper."""

    def __init__(
        self,
        n_sets: int,
        *,
        policy: str,
        bloom_bits: int = 0,
    ) -> None:
        if policy not in ("lru", "unconditional_doorkeeper", "full_set_only_doorkeeper"):
            raise ValueError(f"Unknown policy {policy!r}")
        self.n_sets = int(n_sets)
        self.policy = policy
        self.bloom_bits = int(bloom_bits)
        self.tags = np.full((self.n_sets, 4), _EMPTY_TAG, dtype=np.uint32)
        self.age = np.broadcast_to(np.arange(4, dtype=np.uint8), (self.n_sets, 4)).copy()
        self._dk_exact: set[int] = set()
        self._dk_bloom: np.ndarray | None = (
            np.zeros(self.bloom_bits, dtype=bool) if self.bloom_bits > 0 else None
        )
        self.hits = 0
        self.misses = 0
        self.inserts = 0
        self.evictions = 0

    def _dk_seen_and_mark(self, key: int) -> bool:
        if self._dk_bloom is None:
            seen = key in self._dk_exact
            self._dk_exact.add(key)
            return seen
        h = (key * 2654435761) % self.bloom_bits
        seen = bool(self._dk_bloom[h])
        self._dk_bloom[h] = True
        return seen

    def _admit_row(self, set_idx: int, key: int, *, bypass_doorkeeper: bool = False) -> bool:
        row_t = self.tags[set_idx]
        row_a = self.age[set_idx]
        tag = np.uint32(key)
        for w in range(4):
            if row_t[w] == tag:
                old = row_a[w]
                if old:
                    row_a[row_a < old] += 1
                    row_a[w] = 0
                return True

        empty_w = -1
        for w in range(4):
            if row_t[w] == _EMPTY_TAG:
                empty_w = w
                break

        if bypass_doorkeeper or self.policy == "lru":
            if bypass_doorkeeper and self.policy != "lru":
                self._dk_seen_and_mark(key)
            if empty_w >= 0:
                w = empty_w
            else:
                w = int(np.argmax(row_a))
                self.evictions += 1
        elif self.policy == "full_set_only_doorkeeper":
            seen = self._dk_seen_and_mark(key)
            if empty_w >= 0:
                # Strict empty-way bypass: never reject an insertion while an empty way exists.
                w = empty_w
            elif seen:
                w = int(np.argmax(row_a))
                self.evictions += 1
            else:
                return False
        else:
            # Unconditional 1-bit doorkeeper: rejects first miss even into empty ways.
            seen = self._dk_seen_and_mark(key)
            if not seen:
                return False
            if empty_w >= 0:
                w = empty_w
            else:
                w = int(np.argmax(row_a))
                self.evictions += 1

        old = row_a[w]
        row_a[row_a < old] += 1
        row_a[w] = 0
        row_t[w] = tag
        self.inserts += 1
        return True

    def preload_seed(self, row_ids: np.ndarray, *, bypass_doorkeeper: bool) -> int:
        if row_ids.size == 0:
            return 0
        set_ids = (_splitmix64_u64(row_ids) % np.uint64(self.n_sets)).astype(np.int64)
        before = self.inserts
        for s, k in zip(set_ids.tolist(), row_ids.tolist()):
            self._admit_row(s, int(k), bypass_doorkeeper=bypass_doorkeeper)
        return self.inserts - before

    def step_one(self, set_idx: int, key: int) -> None:
        row_t = self.tags[set_idx]
        tag = np.uint32(key)
        hit_w = -1
        for w in range(4):
            if row_t[w] == tag:
                hit_w = w
                break
        if hit_w >= 0:
            row_a = self.age[set_idx]
            old = row_a[hit_w]
            if old:
                row_a[row_a < old] += 1
                row_a[hit_w] = 0
            self.hits += 1
        else:
            self.misses += 1
            self._admit_row(set_idx, key, bypass_doorkeeper=False)

    def replay(self, seq: np.ndarray) -> int:
        set_ids = (_splitmix64_u64(seq) % np.uint64(self.n_sets)).astype(np.int64)
        for s, k in zip(set_ids.tolist(), seq.tolist()):
            self.step_one(s, int(k))
        return self.misses


def _replay_pair_checking_potential(
    c_uncond: _FourWayDoorkeeperCache,
    c_full: _FourWayDoorkeeperCache,
    seq: np.ndarray,
) -> tuple[int, int, int | None]:
    """Step both caches in lockstep, tracking ``misses_uncond(t) - misses_full(t) >= sum_s |U_s \\ F_s|``.

    Returns ``(misses_uncond, misses_full, first_violation_step_0idx_or_None)``.
    """
    assert c_uncond.n_sets == c_full.n_sets
    n_sets = c_uncond.n_sets
    set_ids = (_splitmix64_u64(seq) % np.uint64(n_sets)).astype(np.int64)
    per_set_diff = [0] * n_sets
    total_u_minus_f = 0
    first_violation: int | None = None

    for step_idx, (s, k) in enumerate(zip(set_ids.tolist(), seq.tolist())):
        c_uncond.step_one(s, int(k))
        c_full.step_one(s, int(k))
        set_u = {int(t) for t in c_uncond.tags[s] if t != _EMPTY_TAG}
        set_f = {int(t) for t in c_full.tags[s] if t != _EMPTY_TAG}
        new_diff = len(set_u - set_f)
        total_u_minus_f += new_diff - per_set_diff[s]
        per_set_diff[s] = new_diff
        if first_violation is None and (c_uncond.misses - c_full.misses) < total_u_minus_f:
            first_violation = step_idx

    return c_uncond.misses, c_full.misses, first_violation


def test_full_set_only_doorkeeper_strictly_dominates_200_random_traces_cpu() -> None:
    """Exact doorkeeper achieves <= misses & holds potential invariant on 200/200 random traces."""
    rng = np.random.default_rng(20260404)
    n_traces = 200
    strict_wins = 0

    for idx in range(n_traces):
        # Strict pointwise dominance + step-by-step potential invariant hold provably for
        # exact doorkeepers (bloom_bits=0) across S in {1, 4, 16}, Zipfian and uniform traces.
        n_sets = (1, 4, 16)[idx % 3]
        ws = int(rng.integers(max(4, n_sets * 3), max(9, n_sets * 10)))
        length = int(rng.integers(24, 120))
        if idx % 4 == 0:
            ranks = np.arange(1, ws + 1, dtype=np.float64)
            p = ranks ** (-1.0)
            p /= p.sum()
            seq = rng.choice(ws, size=length, p=p).astype(np.uint64)
        else:
            seq = rng.integers(0, ws, size=length, dtype=np.uint64)

        c_uncond = _FourWayDoorkeeperCache(n_sets, policy="unconditional_doorkeeper", bloom_bits=0)
        c_full = _FourWayDoorkeeperCache(n_sets, policy="full_set_only_doorkeeper", bloom_bits=0)

        m_uncond, m_full, viol_step = _replay_pair_checking_potential(c_uncond, c_full, seq)
        assert viol_step is None, (
            f"Exact trace {idx} (S={n_sets}) violated step potential invariant at step {viol_step}"
        )
        assert m_full <= m_uncond, (
            f"Exact trace {idx} (S={n_sets}): full_set_only={m_full} > uncond={m_uncond}"
        )
        if m_full < m_uncond:
            strict_wins += 1

    # Strict dominance on almost every randomized exact trace (> 90%).
    assert strict_wins >= int(0.90 * n_traces), f"Expected >= 180 strict wins, got {strict_wins}/{n_traces}"

    # Explicit cold-fill witness on a single 4-way set confirming strict < misses.
    cold_fill_seq = np.array([0, 1, 2, 3, 0, 1, 2, 3, 4, 4, 0, 1, 5, 5, 2, 3], dtype=np.uint64)
    c_u = _FourWayDoorkeeperCache(1, policy="unconditional_doorkeeper", bloom_bits=0)
    c_f = _FourWayDoorkeeperCache(1, policy="full_set_only_doorkeeper", bloom_bits=0)
    m_u, m_f, viol_cf = _replay_pair_checking_potential(c_u, c_f, cold_fill_seq)
    assert viol_cf is None
    assert m_f < m_u


def test_finite_bloom_doorkeeper_aggregate_dominance_and_false_positive_counterexample_cpu() -> None:
    """Finite Bloom doorkeeper dominates statistically under collisions, but admits a 9-step pointwise counterexample."""
    # 1. Explicit 9-step Bloom false-positive counterexample (S=1, bloom_bits=64):
    #    Key 64 collides with key 0 in `(key * 2654435761) % 64`, so key 64 enters `uncond` on
    #    its first miss (step 1) without granting `full_set` a +1 hit lead; meanwhile cold
    #    empty-way fills (0, 1, 2) saturate `full_set` so step 7 (2nd access to key 7) evicts
    #    key 64 from `full_set` while `uncond` keeps key 64 -> breaks potential invariant at
    #    step 7 and yields `m_full = 9 > 8 = m_uncond` on step 8 (key 64)!
    cex = np.array([0, 64, 1, 2, 6, 6, 7, 7, 64], dtype=np.uint64)
    c_u_cex = _FourWayDoorkeeperCache(1, policy="unconditional_doorkeeper", bloom_bits=64)
    c_f_cex = _FourWayDoorkeeperCache(1, policy="full_set_only_doorkeeper", bloom_bits=64)
    m_u_cex, m_f_cex, viol_step = _replay_pair_checking_potential(c_u_cex, c_f_cex, cex)
    assert viol_step == 7, f"Expected Bloom potential violation at 0-indexed step 7, got {viol_step}"
    assert m_f_cex == 9 and m_u_cex == 8 and m_f_cex > m_u_cex

    # 2. Statistical / aggregate dominance under real Bloom hash collisions (keys >= bloom_bits):
    rng = np.random.default_rng(20260405)
    n_traces = 120
    bloom_bits = 64
    total_uncond = 0
    total_full = 0
    full_wins_or_ties = 0
    for idx in range(n_traces):
        n_sets = (4, 16)[idx % 2]
        # Working set strictly exceeds bloom_bits so real hash collisions occur on every trace.
        ws = int(rng.integers(bloom_bits * 2, bloom_bits * 5))
        length = int(rng.integers(64, 160))
        ranks = np.arange(1, ws + 1, dtype=np.float64)
        p = ranks ** (-1.0)
        p /= p.sum()
        seq = rng.choice(ws, size=length, p=p).astype(np.uint64)

        m_u = _FourWayDoorkeeperCache(n_sets, policy="unconditional_doorkeeper", bloom_bits=bloom_bits).replay(seq)
        m_f = _FourWayDoorkeeperCache(n_sets, policy="full_set_only_doorkeeper", bloom_bits=bloom_bits).replay(seq)
        total_uncond += m_u
        total_full += m_f
        if m_f <= m_u:
            full_wins_or_ties += 1

    assert total_full < total_uncond * 0.90, (
        f"Expected >10% aggregate miss cut under colliding Bloom DK: full={total_full}, uncond={total_uncond}"
    )
    assert full_wins_or_ties >= int(0.95 * n_traces), (
        f"Expected >=95% win/tie rate under colliding Bloom DK, got {full_wins_or_ties}/{n_traces}"
    )


def test_unconditional_empty_way_doorkeeper_inflates_cold_fill_zipf_misses_ge_14pct_cpu() -> None:
    """Unconditional empty-way gating inflates cold-fill Zipf misses >= 14% (ml #176)."""
    rng = np.random.default_rng(2026)
    n_sets = 256  # 1,024 4-way slots
    vocab = 2048
    ranks = np.arange(1, vocab + 1, dtype=np.float64)
    probs = ranks ** (-1.05)
    probs /= probs.sum()
    zipf_trace = rng.choice(vocab, size=4000, p=probs).astype(np.uint64)

    m_lru = _FourWayDoorkeeperCache(n_sets, policy="lru").replay(zipf_trace)
    m_full = _FourWayDoorkeeperCache(n_sets, policy="full_set_only_doorkeeper").replay(zipf_trace)
    m_uncond = _FourWayDoorkeeperCache(n_sets, policy="unconditional_doorkeeper").replay(zipf_trace)

    infl_vs_lru = (m_uncond - m_lru) / float(m_lru)
    infl_vs_full = (m_uncond - m_full) / float(m_full)
    assert infl_vs_lru >= 0.14, f"Expected >= 14% miss inflation vs LRU, got {infl_vs_lru:.4f}"
    assert infl_vs_full >= 0.14, f"Expected >= 14% miss inflation vs full-set-only DK, got {infl_vs_full:.4f}"
    assert m_full <= m_lru, f"Full-set-only DK ({m_full}) regressed vs plain LRU ({m_lru}) on Zipf trace"

    # Scan-polluted full-cache regime: once sets fill, full-set-only doorkeeper strictly beats
    # BOTH plain LRU (which evicts hot rows on one-shot scans) AND unconditional doorkeeper.
    hot_probs = (np.arange(1, 701, dtype=np.float64) ** (-1.0))
    hot_probs /= hot_probs.sum()
    hot_ws = rng.choice(700, size=3500, p=hot_probs).astype(np.uint64)
    cold_scan = np.arange(10_000, 12_000, dtype=np.uint64)
    scan_trace = np.concatenate([
        hot_ws[:1500],
        np.column_stack([hot_ws[1500:3500], cold_scan]).ravel(),
    ])
    m_scan_lru = _FourWayDoorkeeperCache(n_sets, policy="lru").replay(scan_trace)
    m_scan_full = _FourWayDoorkeeperCache(n_sets, policy="full_set_only_doorkeeper").replay(scan_trace)
    m_scan_uncond = _FourWayDoorkeeperCache(n_sets, policy="unconditional_doorkeeper").replay(scan_trace)
    assert m_scan_full < m_scan_lru
    assert m_scan_full < m_scan_uncond


def test_hot_seed_preload_requires_bypass_doorkeeper_cpu() -> None:
    """Omitting bypass_doorkeeper=True during hot-seed preload drops seeded rows & Turn-1 savings."""
    rng = np.random.default_rng(176)
    n_sets = 256
    vocab = 2048
    ranks = np.arange(1, vocab + 1, dtype=np.float64)
    probs = ranks ** (-1.05)
    probs /= probs.sum()
    turn1 = rng.choice(vocab, size=2000, p=probs).astype(np.uint64)
    hot_seed = np.arange(256, dtype=np.uint64)

    c_nobypass = _FourWayDoorkeeperCache(n_sets, policy="unconditional_doorkeeper")
    seeded_nobypass = c_nobypass.preload_seed(hot_seed, bypass_doorkeeper=False)
    m_nobypass = c_nobypass.replay(turn1)

    c_bypass_full = _FourWayDoorkeeperCache(n_sets, policy="full_set_only_doorkeeper")
    seeded_bypass = c_bypass_full.preload_seed(hot_seed, bypass_doorkeeper=True)
    m_bypass_full = c_bypass_full.replay(turn1)

    assert seeded_nobypass == 0, f"Unconditional doorkeeper without bypass should admit 0 seeds, got {seeded_nobypass}"
    assert seeded_bypass == int(hot_seed.size)
    miss_cut = (m_nobypass - m_bypass_full) / float(m_nobypass)
    assert miss_cut >= 0.25, f"Expected >= 25% Turn-1 miss reduction with bypass+empty-way fill, got {miss_cut:.4f}"


def test_live_ple_cpu_kernels_zero_mlx_admit_empty_ways_freely_cpu() -> None:
    """Verify live zero-MLX C++ PLE cache kernels admit into empty ways on first miss (Linux-safe)."""
    n_sets = 16
    row_stride = 80
    tags = np.full((n_sets, 4), _EMPTY_TAG, dtype=np.uint32)
    age = np.broadcast_to(np.arange(4, dtype=np.uint8), (n_sets, 4)).copy()
    payload = np.zeros((n_sets, 4, row_stride), dtype=np.uint8)

    cold_ids = np.arange(1, 17, dtype=np.int64)
    cold_rows = np.broadcast_to(
        np.arange(1, 17, dtype=np.uint8)[:, None], (16, row_stride)
    ).copy()
    ins_res = ple_cache_insert_cpu(cold_ids, cold_rows, tags, age, payload)
    if ins_res is not None:
        n_ins, n_ev = ins_res
        assert n_ins == 16 and n_ev == 0
        out = np.zeros_like(cold_rows)
        probe_res = ple_cache_probe_cpu(cold_ids, tags, age, payload, out)
        assert probe_res is not None
        miss_pos, n_hits = probe_res
        assert miss_pos.size == 0 and n_hits == 16
        np.testing.assert_array_equal(out, cold_rows)

    assert "fast_codecs" not in sys.modules


def test_live_zipfian_packed_ple_cache_admits_empty_ways_freely_cpu() -> None:
    """Verify live ZipfianPackedPLECache (MLX-guarded for Linux x86_64) admits empty ways freely."""
    pytest.importorskip("mlx.core")
    from fast_qwen4.ple import ZipfianPackedPLECache

    row_stride = 80
    rng = np.random.default_rng(4242)
    n_sets_live = 64
    budget = 4096 + n_sets_live * 4 * (row_stride + 5)
    cache = ZipfianPackedPLECache(
        budget_bytes=budget,
        row_stride=row_stride,
        table_fingerprint=b"p" * 32,
        row_count=4096,
    )
    actual_sets = int(cache.sets)
    assert actual_sets >= 60, f"Expected >= 60 live 4-way sets for budget={budget}, got {actual_sets}"

    # Cold-fill into empty ways must succeed on FIRST insert regardless of bypass_doorkeeper flag.
    seed_ids = np.arange(32, dtype=np.int64)
    seed_raw = rng.integers(0, 256, size=(32, row_stride), dtype=np.uint8)
    cache.insert_many(seed_ids, seed_raw, bypass_doorkeeper=True)
    assert cache.inserts == 32 and cache.evictions == 0

    out_seed = np.zeros_like(seed_raw)
    miss_seed = cache.probe_into(seed_ids, out_seed)
    assert miss_seed.size == 0
    np.testing.assert_array_equal(out_seed, seed_raw)

    # Clear and replay a cold-fill Zipf batch verifying 0% miss inflation vs plain 4-way LRU
    # (and strictly fewer misses than unconditional empty-way gating).
    cache.clear()
    assert cache.hits == 0 and cache.misses == 0 and cache.inserts == 0
    ranks = np.arange(1, 513, dtype=np.float64)
    probs = ranks ** (-1.05)
    probs /= probs.sum()
    trace_u64 = rng.choice(512, size=1200, p=probs).astype(np.uint64)
    table_raw = rng.integers(0, 256, size=(512, row_stride), dtype=np.uint8)

    out_one = np.empty((1, row_stride), dtype=np.uint8)
    for k in trace_u64.tolist():
        k_arr = np.array([k], dtype=np.int64)
        miss_pos = cache.probe_into(k_arr, out_one)
        if miss_pos.size:
            cache.insert_many(k_arr, table_raw[k : k + 1], bypass_doorkeeper=False)
        else:
            np.testing.assert_array_equal(out_one[0], table_raw[k])

    m_uncond_ref = _FourWayDoorkeeperCache(actual_sets, policy="unconditional_doorkeeper").replay(trace_u64)
    m_lru_ref = _FourWayDoorkeeperCache(actual_sets, policy="lru").replay(trace_u64)
    # Use <= (not ==) so fs-pe4p Part B full-set-only doorkeeper improvements (< m_lru_ref) pass cleanly.
    assert cache.misses <= m_lru_ref
    assert cache.misses < m_uncond_ref
    assert (m_uncond_ref - cache.misses) / float(cache.misses) >= 0.14
