"""Portable C++17 JIT Block-Max MaxScore (Lucene 10 Windowed L1-TAAT) BM25 kernels.

Implements the verified Stage-0 winner for ``fs-p12t`` Part A and ``fs-s2ho`` Part A:
  - L1D-sized Windowed TAAT ``MaxScoreBulkScorer`` (``W = 4096`` on ARM64 /
    ``W = 2048`` on x86_64 & portable)
  - Density-gated zero-mask exact ``double[W]`` scatter + 4-vector SIMD scan
    (NEON ``vcgeq_f64`` / AVX2 ``_mm256_cmp_pd``) with sparse ``win_mask`` fallback
    and scatter-cost-matched ``part_thr`` floor tuning
  - Zero-duplicate, 100%-exact single-term block threshold priming (``tau_seed``)
  - Filtered bitset word-skipping across arbitrary ``uint64`` allow bitsets
  - Multi-window doc-aligned block-max scoring for ``maxsim``, ``hybrid``,
    ``top2_mean``, and ``mean`` aggregations
  - Cross-platform threading via ``cpu_kernels._COMMON_RUNTIME_CPP``
    (macOS GCD ``dispatch_apply_f`` + Linux fork-safe ``std::thread`` pool)
"""

from __future__ import annotations

import ctypes
import threading
from typing import TYPE_CHECKING

from fast_search.backends.cpu import (
    CpuBackendMode,
    _COMMON_RUNTIME_CPP,
    _compile_shared_kernel,
    detect_cpu_isa,
    resolve_cpu_backend,
)

if TYPE_CHECKING:
    import numpy as np

_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}
_LIB_LOCK = threading.Lock()

_BM25_MAXSCORE_CPP_HEAD = r"""
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <vector>

#if (defined(__aarch64__) || defined(_M_ARM64)) && ((defined(FS_ENABLE_DOTPROD) && FS_ENABLE_DOTPROD) || (!defined(FS_ENABLE_DOTPROD) && defined(__ARM_NEON)))
#include <arm_neon.h>
#define FS_BM25_USE_NEON 1
#else
#define FS_BM25_USE_NEON 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && ((defined(FS_ENABLE_AVX2) && FS_ENABLE_AVX2) || (!defined(FS_ENABLE_AVX2) && defined(__AVX2__)))
#include <immintrin.h>
#define FS_BM25_USE_AVX2 1
#else
#define FS_BM25_USE_AVX2 0
#endif
"""

_BM25_MAXSCORE_CPP_BODY = r"""
namespace {

// ---------------------------------------------------------------------------
// Bitset & Top-K helpers (exact (-score, doc_id) tie-breaking)
// ---------------------------------------------------------------------------
static inline bool bm25_ms_bitset_allows_doc(
    const uint64_t* __restrict__ allow_bitset, int bitset_words, int32_t doc_id
) {
    if (allow_bitset == nullptr) return true;
    const int w = doc_id >> 6;
    if (w < 0 || w >= bitset_words) return false;
    return ((allow_bitset[w] >> (doc_id & 63)) & 1ULL) != 0ULL;
}

static inline int32_t bm25_ms_next_allowed_doc(
    const uint64_t* __restrict__ allow_bitset, int bitset_words, int32_t d, int32_t sentinel
) {
    if (allow_bitset == nullptr) return d;
    if (d < 0) d = 0;
    if (d >= sentinel) return sentinel;
    int w = d >> 6;
    if (w >= bitset_words) return sentinel;
    uint64_t word = allow_bitset[w] & (~0ULL << (d & 63));
    while (word == 0ULL) {
        ++w;
        if (w >= bitset_words) return sentinel;
        word = allow_bitset[w];
    }
    const int32_t res = (w << 6) + __builtin_ctzll(word);
    return (res < sentinel) ? res : sentinel;
}

struct Bm25MsHit {
    float score;
    int32_t id;
};

static inline bool bm25_ms_is_better(float sa, int32_t ia, float sb, int32_t ib) {
    if (sa != sb) return sa > sb;
    return ia < ib;
}

struct Bm25MsHitWorse {
    bool operator()(const Bm25MsHit& a, const Bm25MsHit& b) const {
        return bm25_ms_is_better(a.score, a.id, b.score, b.id);
    }
};

static inline void bm25_ms_topk_push(
    std::vector<Bm25MsHit>& heap, int eff_k, float score, int32_t id
) {
    if (eff_k <= 0) return;
    if (static_cast<int>(heap.size()) < eff_k) {
        heap.push_back(Bm25MsHit{score, id});
        std::push_heap(heap.begin(), heap.end(), Bm25MsHitWorse{});
    } else if (bm25_ms_is_better(score, id, heap[0].score, heap[0].id)) {
        std::pop_heap(heap.begin(), heap.end(), Bm25MsHitWorse{});
        heap.back() = Bm25MsHit{score, id};
        std::push_heap(heap.begin(), heap.end(), Bm25MsHitWorse{});
    }
}

static inline void bm25_ms_finalize_topk(
    std::vector<Bm25MsHit>& heap,
    int eff_k,
    int top_k,
    int32_t* out_idx,
    float* out_sc
) {
    std::sort(heap.begin(), heap.end(), [](const Bm25MsHit& a, const Bm25MsHit& b) {
        return bm25_ms_is_better(a.score, a.id, b.score, b.id);
    });
    const int n_fill = std::min(eff_k, static_cast<int>(heap.size()));
    for (int i = 0; i < n_fill; ++i) {
        out_idx[i] = heap[static_cast<size_t>(i)].id;
        out_sc[i] = heap[static_cast<size_t>(i)].score;
    }
    for (int i = n_fill; i < top_k; ++i) {
        out_idx[i] = -1;
        out_sc[i] = -1e30f;
    }
}

// alpha * max + (1 - alpha) * mean with one rounding for the alpha * max product, as
// ARM builds produced by contracting this expression. Spelled as std::fma so every
// build (including x86 without -mfma) returns the same hybrid scores.
static inline float bm25_ms_hybrid_mix(float alpha, float mx, float sum, int32_t nw) {
    return std::fma(alpha, mx, (1.0f - alpha) * (sum / static_cast<float>(nw)));
}

static inline float bm25_ms_reduce_windows_stamped(
    const float* __restrict__ acc,
    const uint32_t* __restrict__ stamp,
    uint32_t gen,
    int32_t w0,
    int32_t w1,
    int agg_mode,
    float hybrid_alpha
) {
    const int32_t nw = w1 - w0;
    if (nw <= 0) return -1e30f;
    auto val_at = [&](int32_t wi) -> float {
        return (stamp[wi] == gen) ? acc[wi] : 0.0f;
    };
    if (agg_mode == 0) {
        float mx = val_at(w0);
        for (int32_t wi = w0 + 1; wi < w1; ++wi) {
            const float v = val_at(wi);
            if (v > mx) mx = v;
        }
        return mx;
    }
    if (agg_mode == 3) {
        float sum = 0.0f;
        for (int32_t wi = w0; wi < w1; ++wi) sum += val_at(wi);
        return sum / static_cast<float>(nw);
    }
    if (agg_mode == 1) {
        const float v0 = val_at(w0);
        float mx = v0, sum = v0;
        for (int32_t wi = w0 + 1; wi < w1; ++wi) {
            const float v = val_at(wi);
            if (v > mx) mx = v;
            sum += v;
        }
        return bm25_ms_hybrid_mix(hybrid_alpha, mx, sum, nw);
    }
    if (nw == 1) return val_at(w0);
    float m1 = val_at(w0), m2 = val_at(w0 + 1);
    if (m2 > m1) std::swap(m1, m2);
    for (int32_t wi = w0 + 2; wi < w1; ++wi) {
        const float v = val_at(wi);
        if (v > m1) { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    return 0.5f * (m1 + m2);
}

// ---------------------------------------------------------------------------
// BMMS Cursor & 2-Level Block-Aware Advance (Branchless Inner Search)
// ---------------------------------------------------------------------------
struct BmmsCursor {
    const int32_t* docs;       // posting_doc_ids + s0
    const float* scores;       // posting_scores + s0
    const int32_t* blk_docs;   // blk_max_doc + blk0
    const float* blk_scores;   // blk_max_score + blk0
    int32_t len;               // s1 - s0
    int32_t pos;               // current posting index in [0, len]
    int32_t n_blks;            // blk1 - blk0
    int32_t blk;               // current block index in [0, n_blks]
    int32_t blk_end_pos;       // min(len, (blk + 1) * block_size)
    int32_t cur_doc;           // docs[pos] or sentinel (lazy for non-essential)
    int32_t cur_blk_start_doc; // lower bound on docs[blk * block_size]
    int32_t cur_blk_end_doc;   // blk_docs[blk] or sentinel
    float tf_weight;           // q_tf
    float cur_blk_max;         // tf_weight * blk_scores[blk] (0 if blk >= n_blks)
    float max_term_score;      // tf_weight * term_max_score[tid]
};

static inline void cursor_set_block(
    BmmsCursor& c, int32_t new_blk, int32_t block_size, int32_t sentinel
) {
    c.blk = new_blk;
    if (new_blk < c.n_blks) {
        const int32_t end_p = (new_blk + 1) * block_size;
        c.blk_end_pos = (end_p < c.len) ? end_p : c.len;
        c.cur_blk_end_doc = c.blk_docs[new_blk];
        c.cur_blk_max = c.tf_weight * c.blk_scores[new_blk];
        if (new_blk == 0) {
            c.cur_blk_start_doc = c.docs[0];
        } else {
            const int32_t prev_end = c.blk_docs[new_blk - 1];
            if (c.cur_blk_end_doc - prev_end > block_size + 16) {
                c.cur_blk_start_doc = c.docs[new_blk * block_size];
            } else {
                c.cur_blk_start_doc = prev_end + 1;
            }
        }
    } else {
        c.blk_end_pos = c.len;
        c.cur_blk_start_doc = sentinel;
        c.cur_blk_end_doc = sentinel;
        c.cur_blk_max = 0.0f;
    }
}

// Shallow block advance: touches L1-resident blk_docs[] only (never scores[])
static inline void shallow_next_geq(
    BmmsCursor& c, int32_t target, int32_t block_size, int32_t sentinel
) {
    if (c.cur_blk_end_doc >= target) return;
    const int32_t b = c.blk + 1;
    const int32_t nb = c.n_blks;
    if (b >= nb) {
        cursor_set_block(c, nb, block_size, sentinel);
        return;
    }
    const int32_t* bd = c.blk_docs;
    if (bd[b] >= target) {
        cursor_set_block(c, b, block_size, sentinel);
        return;
    }
    int32_t step = 1;
    const int32_t rem_all = nb - b;
    while (step < rem_all && bd[b + step] < target) {
        step <<= 1;
    }
    const int32_t lo = b + (step >> 1);
    const int32_t hi = (step < rem_all) ? (b + step + 1) : nb;
    const int32_t* base = bd + lo;
    int32_t rem = hi - lo;
    while (rem > 1) {
        const int32_t half = rem >> 1;
        base += (base[half] < target) ? half : 0;
        rem -= half;
    }
    base += (*base < target);
    const int32_t new_b = static_cast<int32_t>(base - bd);
    cursor_set_block(c, new_b, block_size, sentinel);
}

// Exact posting advance using block pointer as a 2-level skip table
static inline void next_geq(
    BmmsCursor& c, int32_t target, int32_t block_size, int32_t sentinel
) {
    if (c.cur_doc >= target) return;
    if (target > c.cur_blk_end_doc) {
        shallow_next_geq(c, target, block_size, sentinel);
    }
    if (c.blk >= c.n_blks) {
        c.pos = c.len;
        c.cur_doc = sentinel;
        return;
    }
    const int32_t blk_start = c.blk * block_size;
    if (c.pos < blk_start) {
        c.pos = blk_start;
    } else {
        ++c.pos;
    }
    const int32_t hi = c.blk_end_pos;
    const int32_t lo = c.pos;
    if (lo >= hi) {
        c.pos = c.len;
        c.cur_doc = sentinel;
        return;
    }
    if (c.docs[lo] >= target) {
        c.cur_doc = c.docs[lo];
        return;
    }
    const int32_t* base = c.docs + lo;
    int32_t rem = hi - lo;
    while (rem > 1) {
        const int32_t half = rem >> 1;
        base += (base[half] < target) ? half : 0;
        rem -= half;
    }
    base += (*base < target);
    c.pos = static_cast<int32_t>(base - c.docs);
    c.cur_doc = (c.pos < c.len) ? c.docs[c.pos] : sentinel;
}

static inline void sync_cursor_from_pos(
    BmmsCursor& c, int32_t block_size, int32_t sentinel
) {
    if (c.pos < c.len) {
        c.cur_doc = c.docs[c.pos];
        const int32_t new_b = (block_size == 128) ? (c.pos >> 7) : (c.pos / block_size);
        if (new_b != c.blk) {
            cursor_set_block(c, new_b, block_size, sentinel);
        }
    } else {
        c.cur_doc = sentinel;
        cursor_set_block(c, c.n_blks, block_size, sentinel);
    }
}

// Exact posting score lookup for arbitrary wid (multi-window non-maxsim sibling windows)
static inline float lookup_posting_score(
    const BmmsCursor& c, int32_t target, int32_t block_size
) {
    if (c.len <= 0 || c.n_blks <= 0) return 0.0f;
    if (c.pos < c.len && c.docs[c.pos] == target) return c.tf_weight * c.scores[c.pos];
    const int32_t* bd = c.blk_docs;
    int32_t rem_b = c.n_blks;
    const int32_t* b_base = bd;
    while (rem_b > 1) {
        const int32_t half = rem_b >> 1;
        b_base += (b_base[half] < target) ? half : 0;
        rem_b -= half;
    }
    b_base += (*b_base < target);
    const int32_t blk = static_cast<int32_t>(b_base - bd);
    if (blk >= c.n_blks) return 0.0f;
    const int32_t lo = blk * block_size;
    const int32_t hi = std::min(c.len, (blk + 1) * block_size);
    const int32_t* base = c.docs + lo;
    int32_t rem = hi - lo;
    while (rem > 1) {
        const int32_t half = rem >> 1;
        base += (base[half] < target) ? half : 0;
        rem -= half;
    }
    base += (*base < target);
    const int32_t p = static_cast<int32_t>(base - c.docs);
    if (p < hi && c.docs[p] == target) {
        return c.tf_weight * c.scores[p];
    }
    return 0.0f;
}

// ---------------------------------------------------------------------------
// Thread-local scratch buffer
// ---------------------------------------------------------------------------
struct Bm25MsTlsScratch {
#if defined(__aarch64__) || defined(_M_ARM64)
    static constexpr int32_t kWinSize = 4096;  // 32 KiB double[4096] (25% of Apple Silicon 128 KiB L1D)
#else
    static constexpr int32_t kWinSize = 2048;  // 16 KiB double[2048] (50% of 32 KiB x86 L1D)
#endif
    static constexpr int32_t kWinWords = kWinSize / 64;
    std::vector<float> acc;
    std::vector<uint32_t> stamp;
    uint32_t gen = 0u;
    std::vector<uint32_t> doc_stamp;
    uint32_t doc_gen = 0u;
    std::vector<int32_t> touched;
    std::vector<int32_t> cand_docs;
    std::vector<Bm25MsHit> heap;
    std::vector<BmmsCursor> cursors;
    std::vector<double> prefix_max;
    std::vector<double> u_win;
    std::vector<int32_t> win_ord;
    std::vector<float> seed_buf;
    std::vector<float> win_tmp;
    alignas(32) double win_acc[kWinSize] = {0.0};
    uint64_t win_mask[kWinWords] = {0ULL};
    uint64_t mask_prev[kWinWords] = {0ULL};

    inline uint32_t next_win_gen(size_t n_win) {
        if (stamp.size() < n_win) {
            acc.resize(n_win);
            stamp.assign(n_win, 0u);
            gen = 1u;
            return gen;
        }
        if (gen == UINT32_MAX) {
            std::fill(stamp.begin(), stamp.end(), 0u);
            gen = 1u;
            return gen;
        }
        return ++gen;
    }

    inline uint32_t next_doc_gen(size_t n_docs) {
        if (doc_stamp.size() < n_docs) {
            doc_stamp.assign(n_docs, 0u);
            doc_gen = 1u;
            return doc_gen;
        }
        if (doc_gen == UINT32_MAX) {
            std::fill(doc_stamp.begin(), doc_stamp.end(), 0u);
            doc_gen = 1u;
            return doc_gen;
        }
        return ++doc_gen;
    }

    inline void trim_if_huge() {
        if (stamp.size() > 2000000u) {
            std::vector<float>().swap(acc);
            std::vector<uint32_t>().swap(stamp);
            gen = 0u;
        }
        if (doc_stamp.size() > 2000000u) {
            std::vector<uint32_t>().swap(doc_stamp);
            doc_gen = 0u;
        }
    }
};

static inline Bm25MsTlsScratch& get_bm25_ms_tls_scratch() {
    thread_local Bm25MsTlsScratch scratch;
    return scratch;
}

// ---------------------------------------------------------------------------
// Window scatter of one essential term (fs-en0f)
// ---------------------------------------------------------------------------
// Returns v when keep != 0, else +0.0, without a data-dependent branch.
static inline double bm25_ms_keep_or_zero(double v, uint64_t keep) {
    uint64_t u;
    std::memcpy(&u, &v, sizeof(u));
    u &= (keep != 0ULL) ? ~0ULL : 0ULL;
    double r;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}

// Scatters postings in [pos, w1) into sc.win_acc / sc.win_mask and returns the first
// unconsumed position. Leaves both exactly as `prev = (mask & bit) ? acc : 0.0;
// mask |= bit; acc = prev + double(tf * score)` would (kFirst: assignment into a zeroed
// mask), but keeps the current 64-doc mask word in a register and reads the pre-term
// mask from sc.mask_prev. Dense windows then neither mispredict on "already touched?"
// nor wait on the previous posting's mask store. kFilter: 0 none, 1 doc bitset,
// 2 window_to_doc bitset. Requires ascending doc ids, like every cursor here.
template <int kFilter, bool kFirst>
static inline int32_t bm25_ms_scatter_term(
    const int32_t* __restrict__ edocs,
    const float* __restrict__ escores,
    int32_t pos,
    int32_t len,
    float e_tf,
    int32_t w0,
    int32_t w1,
    int32_t active_words,
    Bm25MsTlsScratch& sc,
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    const int32_t* __restrict__ window_to_doc
) {
    if (pos >= len || edocs[pos] >= w1) return pos;
    double* const win_acc = sc.win_acc;
    uint64_t* const win_mask = sc.win_mask;
    const uint64_t* const mask_prev = sc.mask_prev;
    if constexpr (!kFirst) {
        std::memcpy(sc.mask_prev, sc.win_mask, static_cast<size_t>(active_words) * sizeof(uint64_t));
    } else {
        (void)active_words;
        (void)mask_prev;
    }
    if constexpr (kFilter == 0) {
        (void)allow_bitset;
        (void)bitset_words;
        (void)window_to_doc;
    } else if constexpr (kFilter == 1) {
        (void)window_to_doc;
    }
    int32_t run_w = -1;
    uint64_t run_bits = 0ULL;
    while (pos < len) {
        const int32_t cd = edocs[pos];
        if (cd >= w1) break;
        if constexpr (kFilter != 0) {
            const int32_t chk = (kFilter == 1) ? cd : window_to_doc[cd];
            if (!bm25_ms_bitset_allows_doc(allow_bitset, bitset_words, chk)) {
                ++pos;
                continue;
            }
        }
        const int32_t off = cd - w0;
        const int32_t wi = off >> 6;
        const uint64_t bit = 1ULL << (off & 63);
        const uint64_t same = 0ULL - static_cast<uint64_t>(wi == run_w);
        const float prod_f = e_tf * escores[pos];
        const double prod = static_cast<double>(prod_f);
        if constexpr (kFirst) {
            run_bits = (run_bits & same) | bit;
            win_acc[off] = prod;
        } else {
            const uint64_t cur = (run_bits & same) | (mask_prev[wi] & ~same);
            run_bits = cur | bit;
            win_acc[off] = bm25_ms_keep_or_zero(win_acc[off], cur & bit) + prod;
        }
        run_w = wi;
        win_mask[wi] = run_bits;
        ++pos;
    }
    return pos;
}

// Zero-mask exact double[W] scatter for dense windows (fs-s2ho Part A).
// Relies on win_acc[0..w1-w0) zeroed to +0.0 before the first essential term;
// IEEE-754 binary64 guarantees +0.0 + x == x bit-identically with zero re-scoring.
template <int kFilter, bool kFirst>
static inline int32_t bm25_ms_scatter_term_zm(
    const int32_t* __restrict__ edocs,
    const float* __restrict__ escores,
    int32_t pos,
    int32_t len,
    float e_tf,
    int32_t w0,
    int32_t w1,
    double* __restrict__ win_acc,
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    const int32_t* __restrict__ window_to_doc
) {
    if constexpr (kFilter == 0) {
        (void)allow_bitset;
        (void)bitset_words;
        (void)window_to_doc;
    } else if constexpr (kFilter == 1) {
        (void)window_to_doc;
    }
    while (pos < len) {
        const int32_t cd = edocs[pos];
        if (cd >= w1) break;
        if constexpr (kFilter != 0) {
            const int32_t chk = (kFilter == 1) ? cd : window_to_doc[cd];
            if (!bm25_ms_bitset_allows_doc(allow_bitset, bitset_words, chk)) {
                ++pos;
                continue;
            }
        }
        const float prod_f = e_tf * escores[pos];
        if constexpr (kFirst) {
            win_acc[cd - w0] = static_cast<double>(prod_f);
        } else {
            win_acc[cd - w0] += static_cast<double>(prod_f);
        }
        ++pos;
    }
    return pos;
}

// ---------------------------------------------------------------------------
// Zero-duplicate, 100%-exact Single-Term Block Threshold Priming (tau_seed)
// ---------------------------------------------------------------------------
static float compute_tau_seed(
    const std::vector<BmmsCursor>& cursors,
    int eff_k,
    int block_size,
    const int32_t* __restrict__ doc_offsets,
    const int32_t* __restrict__ window_to_doc,
    int agg_mode,
    float hybrid_alpha,
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    std::vector<float>& seed_buf
) {
    const int m = static_cast<int>(cursors.size());
    if (m <= 0 || eff_k <= 0) return 0.0f;
    float best_tau = 0.0f;
    const int try_cnt = std::min(m, 3);
    const int max_cap = (allow_bitset != nullptr) ? 16 : 4;
    for (int t_off = 0; t_off < try_cnt; ++t_off) {
        const BmmsCursor& c = cursors[static_cast<size_t>(m - 1 - t_off)];
        if (c.len < eff_k) continue;
        const int base_need = (allow_bitset != nullptr)
            ? std::max(8, (eff_k * 12 + block_size - 1) / block_size)
            : std::max(2, (eff_k * 2 + block_size - 1) / block_size + 1);
        const int cap_blks = std::min(c.n_blks, std::min(base_need, max_cap));
        int32_t top_blks[16];
        int n_sel = 0;
        if (c.n_blks <= cap_blks) {
            for (int b = 0; b < c.n_blks; ++b) top_blks[n_sel++] = b;
        } else {
            for (int b = 0; b < c.n_blks; ++b) {
                const float bs = c.blk_scores[b];
                if (n_sel < cap_blks) {
                    top_blks[n_sel++] = b;
                    int j = n_sel - 1;
                    while (j > 0 && c.blk_scores[top_blks[j]] > c.blk_scores[top_blks[j - 1]]) {
                        std::swap(top_blks[j], top_blks[j - 1]);
                        --j;
                    }
                } else if (bs > c.blk_scores[top_blks[cap_blks - 1]]) {
                    top_blks[cap_blks - 1] = b;
                    int j = cap_blks - 1;
                    while (j > 0 && c.blk_scores[top_blks[j]] > c.blk_scores[top_blks[j - 1]]) {
                        std::swap(top_blks[j], top_blks[j - 1]);
                        --j;
                    }
                }
            }
            // Sort selected block indices ascending so window_to_doc dedup stays contiguous
            std::sort(top_blks, top_blks + n_sel);
        }

        seed_buf.clear();
        int32_t prev_doc = -1;
        for (int bi = 0; bi < n_sel; ++bi) {
            const int32_t b = top_blks[bi];
            const int32_t p0 = b * block_size;
            const int32_t p1 = std::min(c.len, p0 + block_size);
            if (doc_offsets == nullptr) {
                for (int32_t p = p0; p < p1; ++p) {
                    const int32_t d = c.docs[p];
                    if (allow_bitset != nullptr && !bm25_ms_bitset_allows_doc(allow_bitset, bitset_words, d)) {
                        continue;
                    }
                    seed_buf.push_back(c.tf_weight * c.scores[p]);
                }
            } else {
                for (int32_t p = p0; p < p1; ++p) {
                    const int32_t wid = c.docs[p];
                    const int32_t d = window_to_doc[wid];
                    if (allow_bitset != nullptr && !bm25_ms_bitset_allows_doc(allow_bitset, bitset_words, d)) {
                        continue;
                    }
                    float lb = c.tf_weight * c.scores[p];
                    if (agg_mode != 0) {
                        const int32_t nw = doc_offsets[d + 1] - doc_offsets[d];
                        if (nw <= 0) continue;
                        if (agg_mode == 3) {
                            lb /= static_cast<float>(nw);
                        } else if (agg_mode == 1) {
                            lb *= (hybrid_alpha + (1.0f - hybrid_alpha) / static_cast<float>(nw));
                        } else if (agg_mode == 2 && nw >= 2) {
                            lb *= 0.5f;
                        }
                    }
                    if (d == prev_doc) {
                        if (lb > seed_buf.back()) seed_buf.back() = lb;
                    } else {
                        seed_buf.push_back(lb);
                        prev_doc = d;
                    }
                }
            }
        }
        if (static_cast<int>(seed_buf.size()) >= eff_k) {
            std::nth_element(
                seed_buf.begin(),
                seed_buf.begin() + (eff_k - 1),
                seed_buf.end(),
                std::greater<float>()
            );
            const float tau = seed_buf[static_cast<size_t>(eff_k - 1)];
            if (tau > best_tau) best_tau = tau;
        }
    }
    return best_tau;
}

// ---------------------------------------------------------------------------
// Core query solver: Windowed L1-TAAT Block-Max MaxScore (flat, filtered, multi-window)
// ---------------------------------------------------------------------------
static void solve_one_query_bmms(
    int qi,
    Bm25MsTlsScratch& sc,
    const int64_t* __restrict__ term_offsets,
    const int32_t* __restrict__ posting_doc_ids,
    const float* __restrict__ posting_scores,
    const int64_t* __restrict__ term_blk_offsets,
    const int32_t* __restrict__ blk_max_doc,
    const float* __restrict__ blk_max_score,
    const float* __restrict__ term_max_score,
    const int32_t* __restrict__ doc_offsets,
    const int32_t* __restrict__ window_to_doc,
    int num_windows,
    int num_docs,
    int block_size,
    int agg_mode,
    float hybrid_alpha,
    int positive_only,
    const int64_t* __restrict__ q_offsets,
    const int32_t* __restrict__ q_tids,
    const float* __restrict__ q_tfs,
    int eff_k,
    int top_k,
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    const int64_t qt0 = q_offsets[qi], qt1 = q_offsets[qi + 1];
    const int n_terms = static_cast<int>(qt1 - qt0);
    auto& heap = sc.heap;
    heap.clear();
    if (static_cast<int>(heap.capacity()) < eff_k) heap.reserve(static_cast<size_t>(eff_k));

    int32_t* const qi_out_idx = out_indices + static_cast<size_t>(qi) * top_k;
    float* const qi_out_sc = out_scores + static_cast<size_t>(qi) * top_k;

    // Fast path: 0-hit filter check on bitset
    if (allow_bitset != nullptr) {
        if (bm25_ms_next_allowed_doc(allow_bitset, bitset_words, 0, num_docs) >= num_docs) {
            bm25_ms_finalize_topk(heap, eff_k, top_k, qi_out_idx, qi_out_sc);
            return;
        }
    }

    auto backfill_zero_and_finalize = [&](bool used_doc_stamp, uint32_t dgen) {
        if (!positive_only && static_cast<int>(heap.size()) < eff_k) {
            if (used_doc_stamp) {
                const uint32_t* const dst = sc.doc_stamp.data();
                if (doc_offsets == nullptr) {
                    for (int32_t d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, 0, num_docs);
                         d < num_docs && static_cast<int>(heap.size()) < eff_k;
                         d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, d + 1, num_docs)) {
                        if (dst[d] != dgen) bm25_ms_topk_push(heap, eff_k, 0.0f, d);
                    }
                } else {
                    for (int32_t d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, 0, num_docs);
                         d < num_docs && static_cast<int>(heap.size()) < eff_k;
                         d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, d + 1, num_docs)) {
                        if (dst[d] != dgen && (doc_offsets[d + 1] > doc_offsets[d])) {
                            bm25_ms_topk_push(heap, eff_k, 0.0f, d);
                        }
                    }
                    for (int32_t d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, 0, num_docs);
                         d < num_docs && static_cast<int>(heap.size()) < eff_k;
                         d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, d + 1, num_docs)) {
                        if (dst[d] != dgen && (doc_offsets[d + 1] <= doc_offsets[d])) {
                            bm25_ms_topk_push(heap, eff_k, -1e30f, d);
                        }
                    }
                }
            } else {
                auto& existing = sc.touched;
                existing.clear();
                for (const auto& h : heap) existing.push_back(h.id);
                std::sort(existing.begin(), existing.end());
                auto in_heap_fn = [&](int32_t d) -> bool {
                    return std::binary_search(existing.begin(), existing.end(), d);
                };
                if (doc_offsets == nullptr) {
                    for (int32_t d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, 0, num_docs);
                         d < num_docs && static_cast<int>(heap.size()) < eff_k;
                         d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, d + 1, num_docs)) {
                        if (!in_heap_fn(d)) bm25_ms_topk_push(heap, eff_k, 0.0f, d);
                    }
                } else {
                    for (int32_t d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, 0, num_docs);
                         d < num_docs && static_cast<int>(heap.size()) < eff_k;
                         d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, d + 1, num_docs)) {
                        if (!in_heap_fn(d) && (doc_offsets[d + 1] > doc_offsets[d])) {
                            bm25_ms_topk_push(heap, eff_k, 0.0f, d);
                        }
                    }
                    for (int32_t d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, 0, num_docs);
                         d < num_docs && static_cast<int>(heap.size()) < eff_k;
                         d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, d + 1, num_docs)) {
                        if (!in_heap_fn(d) && (doc_offsets[d + 1] <= doc_offsets[d])) {
                            bm25_ms_topk_push(heap, eff_k, -1e30f, d);
                        }
                    }
                }
            }
        }
        bm25_ms_finalize_topk(heap, eff_k, top_k, qi_out_idx, qi_out_sc);
    };

    if (n_terms == 0) {
        backfill_zero_and_finalize(false, 0u);
        return;
    }

    const bool has_blocks = (
        term_blk_offsets != nullptr
        && blk_max_doc != nullptr
        && blk_max_score != nullptr
        && term_max_score != nullptr
        && block_size > 0
    );
    const bool agg_ok = (
        doc_offsets == nullptr
        || agg_mode == 0
        || agg_mode == 2
        || agg_mode == 3
        || (agg_mode == 1 && hybrid_alpha >= 0.0f && hybrid_alpha <= 1.0f)
    );

    int64_t total_postings = 0;
    bool all_pos_tf = true;
    for (int64_t p = qt0; p < qt1; ++p) {
        const int32_t tid = q_tids[p];
        const float w = q_tfs[p];
        if (w <= 0.0f) all_pos_tf = false;
        total_postings += (term_offsets[tid + 1] - term_offsets[tid]);
    }

    const bool use_bmms = (
        has_blocks
        && agg_ok
        && all_pos_tf
        && eff_k <= 512
        && total_postings > 64
    );

    if (use_bmms) {
        auto& cursors = sc.cursors;
        cursors.clear();
        const int32_t sentinel = num_windows;
        for (int64_t p = qt0; p < qt1; ++p) {
            const int32_t tid = q_tids[p];
            const int64_t s0 = term_offsets[tid];
            const int64_t s1 = term_offsets[tid + 1];
            if (s1 <= s0) continue;
            const float qtf = q_tfs[p];
            bool merged = false;
            const int32_t* dptr = posting_doc_ids + s0;
            for (auto& existing : cursors) {
                if (existing.docs == dptr) {
                    existing.tf_weight += qtf;
                    existing.max_term_score = existing.tf_weight * term_max_score[tid];
                    existing.cur_blk_max = existing.tf_weight * existing.blk_scores[0];
                    merged = true;
                    break;
                }
            }
            if (merged) continue;
            const int64_t b0 = term_blk_offsets[tid];
            const int64_t b1 = term_blk_offsets[tid + 1];
            const int32_t len = static_cast<int32_t>(s1 - s0);
            const int32_t n_blks = static_cast<int32_t>(b1 - b0);
            BmmsCursor c;
            c.docs = posting_doc_ids + s0;
            c.scores = posting_scores + s0;
            c.blk_docs = blk_max_doc + b0;
            c.blk_scores = blk_max_score + b0;
            c.len = len;
            c.pos = 0;
            c.n_blks = n_blks;
            c.blk = 0;
            c.blk_end_pos = (block_size < len) ? block_size : len;
            c.cur_doc = c.docs[0];
            c.cur_blk_start_doc = c.docs[0];
            c.cur_blk_end_doc = c.blk_docs[0];
            c.tf_weight = qtf;
            c.cur_blk_max = qtf * c.blk_scores[0];
            c.max_term_score = qtf * term_max_score[tid];
            cursors.push_back(c);
        }

        if (cursors.empty()) {
            backfill_zero_and_finalize(false, 0u);
            return;
        }

        const int m = static_cast<int>(cursors.size());
        // Sort ascending by max_term_score (stopwords first -> non-essential; discriminating terms last -> essential)
        std::sort(cursors.begin(), cursors.end(), [](const BmmsCursor& a, const BmmsCursor& b) {
            if (a.max_term_score != b.max_term_score) return a.max_term_score < b.max_term_score;
            return a.len > b.len;
        });

        auto& prefix_max = sc.prefix_max;
        prefix_max.resize(static_cast<size_t>(m));
        double psum = 0.0;
        for (int i = 0; i < m; ++i) {
            psum += static_cast<double>(cursors[static_cast<size_t>(i)].max_term_score);
            prefix_max[static_cast<size_t>(i)] = psum;
        }

        const float tau_seed = compute_tau_seed(
            cursors, eff_k, block_size, doc_offsets, window_to_doc,
            agg_mode, hybrid_alpha, allow_bitset, bitset_words, sc.seed_buf
        );

        float threshold = tau_seed;
        auto eps_for = [](float thr) -> double {
            return 1e-5 + 1e-6 * static_cast<double>(thr);
        };
        double cur_eps = eps_for(threshold);

        int first_essential = 0;
        auto update_essential = [&]() {
            if (static_cast<int>(heap.size()) == eff_k && heap[0].score > threshold) {
                threshold = heap[0].score;
                cur_eps = eps_for(threshold);
            }
            if (threshold > 0.0f) {
                while (first_essential < m
                       && prefix_max[static_cast<size_t>(first_essential)] + cur_eps < static_cast<double>(threshold)) {
                    ++first_essential;
                }
            }
        };
        update_essential();

        auto next_allowed_win = [&](int32_t w) -> int32_t {
            if (allow_bitset == nullptr || w >= sentinel) return w;
            if (doc_offsets == nullptr) {
                return bm25_ms_next_allowed_doc(allow_bitset, bitset_words, w, sentinel);
            }
            const int32_t d = window_to_doc[w];
            if (bm25_ms_bitset_allows_doc(allow_bitset, bitset_words, d)) return w;
            const int32_t next_d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, d + 1, num_docs);
            if (next_d >= num_docs) return sentinel;
            return doc_offsets[next_d];
        };

        // For multi-window maxsim (agg_mode == 0): 2-register contiguous doc deduplication
        int32_t pending_doc = -1;
        float pending_score = -1e30f;
        int32_t last_non_maxsim_doc = -1;

        auto flush_pending = [&]() {
            if (pending_doc >= 0) {
                if (pending_score > 0.0f) {
                    bm25_ms_topk_push(heap, eff_k, pending_score, pending_doc);
                    update_essential();
                }
                pending_doc = -1;
                pending_score = -1e30f;
            }
        };

        auto emit_window_hit = [&](int32_t wid, float exact_sc) {
            if (doc_offsets == nullptr) {
                if (exact_sc > 0.0f) {
                    bm25_ms_topk_push(heap, eff_k, exact_sc, wid);
                    update_essential();
                }
                return;
            }
            const int32_t d = window_to_doc[wid];
            if (agg_mode == 0) {
                if (d == pending_doc) {
                    if (exact_sc > pending_score) pending_score = exact_sc;
                } else {
                    flush_pending();
                    pending_doc = d;
                    pending_score = exact_sc;
                }
            } else {
                // Non-maxsim multi-window (mean / hybrid / top2_mean): score all windows [w0, w1) of doc d once
                if (d == last_non_maxsim_doc) return;
                last_non_maxsim_doc = d;
                const int32_t w0 = doc_offsets[d];
                const int32_t w1 = doc_offsets[d + 1];
                const int32_t nw = w1 - w0;
                if (nw <= 0) return;
                auto& wtmp = sc.win_tmp;
                wtmp.resize(static_cast<size_t>(nw));
                for (int32_t wi = w0; wi < w1; ++wi) {
                    if (wi == wid) {
                        wtmp[static_cast<size_t>(wi - w0)] = exact_sc;
                    } else {
                        double ws = 0.0;
                        for (int j = 0; j < m; ++j) {
                            ws += static_cast<double>(lookup_posting_score(cursors[static_cast<size_t>(j)], wi, block_size));
                        }
                        wtmp[static_cast<size_t>(wi - w0)] = static_cast<float>(ws);
                    }
                }
                float doc_sc = 0.0f;
                if (agg_mode == 3) {
                    float sum = 0.0f;
                    for (int32_t k = 0; k < nw; ++k) sum += wtmp[static_cast<size_t>(k)];
                    doc_sc = sum / static_cast<float>(nw);
                } else if (agg_mode == 1) {
                    float mx = wtmp[0], sum = wtmp[0];
                    for (int32_t k = 1; k < nw; ++k) {
                        const float v = wtmp[static_cast<size_t>(k)];
                        if (v > mx) mx = v;
                        sum += v;
                    }
                    doc_sc = bm25_ms_hybrid_mix(hybrid_alpha, mx, sum, nw);
                } else {
                    if (nw == 1) {
                        doc_sc = wtmp[0];
                    } else {
                        float m1 = wtmp[0], m2 = wtmp[1];
                        if (m2 > m1) std::swap(m1, m2);
                        for (int32_t k = 2; k < nw; ++k) {
                            const float v = wtmp[static_cast<size_t>(k)];
                            if (v > m1) { m2 = m1; m1 = v; }
                            else if (v > m2) { m2 = v; }
                        }
                        doc_sc = 0.5f * (m1 + m2);
                    }
                }
                if (doc_sc > 0.0f) {
                    bm25_ms_topk_push(heap, eff_k, doc_sc, d);
                    update_essential();
                }
            }
        };

        auto& u_win = sc.u_win;
        auto& win_ord = sc.win_ord;
        u_win.resize(static_cast<size_t>(m));
        win_ord.resize(static_cast<size_t>(m));

        // -------------------------------------------------------------------
        // Windowed L1-TAAT Block-Max MaxScore (Lucene 10 MaxScoreBulkScorer)
        // W = 4096 on ARM64 (32 KiB L1D) / W = 2048 on x86_64 & portable (16 KiB L1D)
        // -------------------------------------------------------------------
        static constexpr int32_t kWinSize = Bm25MsTlsScratch::kWinSize;
        double* const win_acc = sc.win_acc;
        uint64_t* const win_mask = sc.win_mask;

        int32_t w0 = 0;
        while (first_essential < m && w0 < sentinel) {
            // Fast 1-essential-term coarse block skip
            if (first_essential == m - 1 && threshold > 0.0f) {
                BmmsCursor& e = cursors[static_cast<size_t>(m - 1)];
                if (e.cur_doc < w0) next_geq(e, w0, block_size, sentinel);
                const double ne_g = (m > 1) ? prefix_max[static_cast<size_t>(m - 2)] : 0.0;
                while (e.blk < e.n_blks
                       && static_cast<double>(e.cur_blk_max) + ne_g + cur_eps < static_cast<double>(threshold)) {
                    const int32_t nb = e.blk + 1;
                    cursor_set_block(e, nb, block_size, sentinel);
                    if (nb < e.n_blks) {
                        e.pos = nb * block_size;
                        e.cur_doc = e.docs[e.pos];
                    } else {
                        e.pos = e.len;
                        e.cur_doc = sentinel;
                    }
                }
                if (e.cur_doc >= sentinel) break;
            }

            // Step A: Advance globally essential cursors to >= w0 and jump w0 to earliest essential posting
            int32_t min_ess_doc = sentinel;
            for (int i = first_essential; i < m; ++i) {
                BmmsCursor& c = cursors[static_cast<size_t>(i)];
                if (c.cur_doc < w0) next_geq(c, w0, block_size, sentinel);
                if (c.cur_doc < min_ess_doc) min_ess_doc = c.cur_doc;
            }
            if (min_ess_doc >= sentinel) break;

            // Skip empty bitset spans before opening window
            if (allow_bitset != nullptr) {
                const int32_t ok = next_allowed_win(min_ess_doc);
                if (ok >= sentinel) break;
                if (ok > min_ess_doc) {
                    w0 = ok;
                    continue;
                }
            }

            w0 = min_ess_doc;
            const int32_t w1 = (w0 + kWinSize < sentinel) ? (w0 + kWinSize) : sentinel;

            // Step B: Compute tight window-local block-max upper bounds u_win[i] over [w0, w1)
            double sum_all_win = 0.0;
            int64_t sum_active_len = 0;
            int n_active = 0;
            for (int i = 0; i < m; ++i) {
                BmmsCursor& c = cursors[static_cast<size_t>(i)];
                double ub_i = 0.0;
                if (i >= first_essential) {
                    if (c.cur_doc < w1) {
                        float mx = 0.0f;
                        int32_t b = c.blk;
                        const int32_t nb = c.n_blks;
                        while (b < nb) {
                            int32_t b_start;
                            if (b == c.blk) {
                                b_start = c.cur_doc;
                            } else {
                                const int32_t prev_end = c.blk_docs[b - 1];
                                b_start = (c.blk_docs[b] - prev_end > block_size + 16)
                                    ? c.docs[b * block_size]
                                    : (prev_end + 1);
                            }
                            if (b_start >= w1) break;
                            if (c.blk_scores[b] > mx) mx = c.blk_scores[b];
                            if (c.blk_docs[b] >= w1 - 1) break;
                            ++b;
                        }
                        ub_i = static_cast<double>(c.tf_weight * mx);
                    }
                } else {
                    if (c.cur_doc < w1) {
                        if (c.cur_blk_end_doc < w0) {
                            shallow_next_geq(c, w0, block_size, sentinel);
                        }
                        if (c.blk < c.n_blks && c.cur_blk_start_doc < w1) {
                            float mx = 0.0f;
                            int32_t b = c.blk;
                            const int32_t nb = c.n_blks;
                            while (b < nb) {
                                int32_t b_start;
                                if (b == c.blk) {
                                    b_start = c.cur_blk_start_doc;
                                } else {
                                    const int32_t prev_end = c.blk_docs[b - 1];
                                    b_start = (c.blk_docs[b] - prev_end > block_size + 16)
                                        ? c.docs[b * block_size]
                                        : (prev_end + 1);
                                }
                                if (b_start >= w1) break;
                                if (c.blk_scores[b] > mx) mx = c.blk_scores[b];
                                if (c.blk_docs[b] >= w1 - 1) break;
                                ++b;
                            }
                            ub_i = static_cast<double>(c.tf_weight * mx);
                        }
                    }
                }
                u_win[static_cast<size_t>(i)] = ub_i;
                if (ub_i > 0.0) {
                    sum_all_win += ub_i;
                    sum_active_len += static_cast<int64_t>(c.len);
                    win_ord[static_cast<size_t>(n_active++)] = i;
                }
            }

            // Step C: Whole-window skip
            if (n_active == 0 || (threshold > 0.0f && sum_all_win + cur_eps < static_cast<double>(threshold))) {
                w0 = w1;
                continue;
            }

            // Step D: Window-local essential / non-essential partition
            for (int a = 1; a < n_active; ++a) {
                const int32_t key = win_ord[static_cast<size_t>(a)];
                const double kv = u_win[static_cast<size_t>(key)];
                int b = a - 1;
                while (b >= 0 && u_win[static_cast<size_t>(win_ord[static_cast<size_t>(b)])] > kv) {
                    win_ord[static_cast<size_t>(b + 1)] = win_ord[static_cast<size_t>(b)];
                    --b;
                }
                win_ord[static_cast<size_t>(b + 1)] = key;
            }

            // Lowered partition bound (fs-en0f + fs-s2ho Part A): with 4+ active terms,
            // partition against tau = thr * clamp(thr / window_bound + offset, floor, 1).
            // Any tau <= thr preserves exact MaxScore semantics (survivors are checked
            // against thr). On dense windows eligible for zero-mask double[W] scatter,
            // lower scatter cost shifts (floor, offset) from (0.40, 0.25) to (0.20, 0.15)
            // to replace expensive random-access non-essential probes while keeping sparse
            // windows on the conservative (0.40, 0.25) schedule.
            const bool dense_active = (
                allow_bitset == nullptr
                && threshold > 0.0f
                && n_active >= 4
                && (sum_active_len * 10 >= static_cast<int64_t>(num_windows))
            );
            double part_thr = static_cast<double>(threshold);
            if (n_active >= 4) {
                const double p_floor = dense_active ? 0.20 : 0.40;
                const double p_off = dense_active ? 0.15 : 0.25;
                part_thr *= std::min(1.0, std::max(p_floor, part_thr / sum_all_win + p_off));
            }
            int win_fe = 0;
            double ne_win_sum = 0.0;
            if (threshold > 0.0f) {
                while (win_fe < n_active
                       && ne_win_sum + u_win[static_cast<size_t>(win_ord[static_cast<size_t>(win_fe)])] + cur_eps
                              < part_thr) {
                    ne_win_sum += u_win[static_cast<size_t>(win_ord[static_cast<size_t>(win_fe)])];
                    ++win_fe;
                }
            }
            if (win_fe >= n_active) {
                w0 = w1;
                continue;
            }

            const int n_win_ess = n_active - win_fe;

            // Step E: Execute window [w0, w1)
            if (n_win_ess == 1) {
                // Specialized 1-essential-term streaming path (zero win_acc / win_mask cost)
                BmmsCursor& ec = cursors[static_cast<size_t>(win_ord[static_cast<size_t>(win_fe)])];
                if (ec.cur_doc < w0) next_geq(ec, w0, block_size, sentinel);
                const float e_tf = ec.tf_weight;
                const int32_t* const edocs = ec.docs;
                const float* const escores = ec.scores;
                int32_t pos = ec.pos;
                const int32_t len = ec.len;
                while (pos < len) {
                    const int32_t cd = edocs[pos];
                    if (cd >= w1) break;
                    const int32_t p = pos++;
                    if (allow_bitset != nullptr) {
                        const int32_t chk_doc = (doc_offsets == nullptr) ? cd : window_to_doc[cd];
                        if (!bm25_ms_bitset_allows_doc(allow_bitset, bitset_words, chk_doc)) continue;
                    }
                    const double ess_sc = static_cast<double>(e_tf * escores[p]);
                    if (threshold > 0.0f && ess_sc + ne_win_sum + cur_eps < static_cast<double>(threshold)) {
                        continue;
                    }
                    double exact_sc = ess_sc;
                    double rem_ub = ne_win_sum;
                    bool survived = true;
                    for (int j = win_fe - 1; j >= 0; --j) {
                        const int32_t cj = win_ord[static_cast<size_t>(j)];
                        rem_ub -= u_win[static_cast<size_t>(cj)];
                        BmmsCursor& nc = cursors[static_cast<size_t>(cj)];
                        if (nc.cur_doc < cd) next_geq(nc, cd, block_size, sentinel);
                        if (nc.cur_doc == cd) {
                            exact_sc += static_cast<double>(nc.tf_weight * nc.scores[nc.pos]);
                        }
                        if (threshold > 0.0f && exact_sc + rem_ub + cur_eps < static_cast<double>(threshold)) {
                            survived = false;
                            break;
                        }
                    }
                    if (survived) {
                        emit_window_hit(cd, static_cast<float>(exact_sc));
                        if (first_essential >= m) break;
                    }
                }
                ec.pos = pos;
                sync_cursor_from_pos(ec, block_size, sentinel);
            } else {
                const int32_t win_len = w1 - w0;
                const int32_t active_words = (win_len + 63) >> 6;
                // Safe zero-false-negative lower bound for 1-compare SIMD prefilter in zero-mask
                // mode. Requiring t_vec > 0.0 guarantees untouched +0.0 slots are never visited,
                // while 16*u*thr_d margin guarantees every doc passing exact scalar check passes
                // win_acc[off] >= t_vec. Rare hits always run the exact scalar check below.
                constexpr double kFp64Eps = 1.1102230246251565e-16;
                const double thr_d = static_cast<double>(threshold);
                double t_vec = (threshold > 0.0f)
                    ? ((thr_d - (ne_win_sum + cur_eps)) - 16.0 * kFp64Eps * thr_d)
                    : 0.0;
                bool use_zm = (t_vec > 0.0);
                if (use_zm) {
                    int64_t sum_ess_len = 0;
                    for (int ei = win_fe; ei < n_active; ++ei) {
                        sum_ess_len += static_cast<int64_t>(
                            cursors[static_cast<size_t>(win_ord[static_cast<size_t>(ei)])].len
                        );
                    }
                    // O(1) expected window posting density gate: keeps sparse windows
                    // (e.g. Zipf ~3.5% density) on win_mask while routing dense windows
                    // (>= 10% postings/doc) to zero-mask exact double[W] + 4-vector SIMD scan.
                    if (allow_bitset == nullptr) {
                        use_zm = (sum_ess_len * 10 >= static_cast<int64_t>(num_windows));
                    } else if (doc_offsets == nullptr) {
                        const int32_t bw0 = w0 >> 6;
                        const int32_t bw1 = std::min(bitset_words, ((w1 - 1) >> 6) + 1);
                        int32_t allowed_in_win = 0;
                        for (int32_t bw = bw0; bw < bw1; ++bw) {
                            allowed_in_win += __builtin_popcountll(allow_bitset[bw]);
                        }
                        use_zm = (
                            sum_ess_len * static_cast<int64_t>(allowed_in_win) * 10
                            >= static_cast<int64_t>(num_windows) * static_cast<int64_t>(win_len)
                        );
                    } else {
                        use_zm = (sum_ess_len * 4 >= static_cast<int64_t>(num_windows));
                    }
                }

                if (use_zm) {
                    std::memset(win_acc, 0, static_cast<size_t>(win_len) * sizeof(double));
                    for (int ei = win_fe; ei < n_active; ++ei) {
                        BmmsCursor& ec = cursors[static_cast<size_t>(win_ord[static_cast<size_t>(ei)])];
                        if (ec.cur_doc < w0) next_geq(ec, w0, block_size, sentinel);
                        const bool first = (ei == win_fe);
                        int32_t pos;
                        if (allow_bitset == nullptr) {
                            pos = first
                                ? bm25_ms_scatter_term_zm<0, true>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      win_acc, nullptr, 0, nullptr)
                                : bm25_ms_scatter_term_zm<0, false>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      win_acc, nullptr, 0, nullptr);
                        } else if (doc_offsets == nullptr) {
                            pos = first
                                ? bm25_ms_scatter_term_zm<1, true>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      win_acc, allow_bitset, bitset_words, nullptr)
                                : bm25_ms_scatter_term_zm<1, false>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      win_acc, allow_bitset, bitset_words, nullptr);
                        } else {
                            pos = first
                                ? bm25_ms_scatter_term_zm<2, true>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      win_acc, allow_bitset, bitset_words, window_to_doc)
                                : bm25_ms_scatter_term_zm<2, false>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      win_acc, allow_bitset, bitset_words, window_to_doc);
                        }
                        ec.pos = pos;
                        sync_cursor_from_pos(ec, block_size, sentinel);
                    }

                    float cur_scan_thr = threshold;
                    auto handle_zm_cand = [&](int32_t off) -> bool {
                        const double ess_sc = win_acc[off];
                        if (ess_sc + ne_win_sum + cur_eps < static_cast<double>(threshold)) {
                            return false;
                        }
                        const int32_t cd = w0 + off;
                        double exact_sc = ess_sc;
                        double rem_ub = ne_win_sum;
                        bool survived = true;
                        for (int j = win_fe - 1; j >= 0; --j) {
                            const int32_t cj = win_ord[static_cast<size_t>(j)];
                            rem_ub -= u_win[static_cast<size_t>(cj)];
                            BmmsCursor& nc = cursors[static_cast<size_t>(cj)];
                            if (nc.cur_doc < cd) next_geq(nc, cd, block_size, sentinel);
                            if (nc.cur_doc == cd) {
                                const float n_prod = nc.tf_weight * nc.scores[nc.pos];
                                exact_sc += static_cast<double>(n_prod);
                            }
                            if (threshold > 0.0f && exact_sc + rem_ub + cur_eps < static_cast<double>(threshold)) {
                                survived = false;
                                break;
                            }
                        }
                        if (survived) {
                            emit_window_hit(cd, static_cast<float>(exact_sc));
                            if (first_essential >= m) return true;
                        }
                        return false;
                    };

                    auto tighten_t_vec = [&]() -> bool {
                        if (threshold > cur_scan_thr) {
                            cur_scan_thr = threshold;
                            const double nt = static_cast<double>(threshold);
                            const double cand_t = (nt - (ne_win_sum + cur_eps)) - 16.0 * kFp64Eps * nt;
                            if (cand_t > t_vec) {
                                t_vec = cand_t;
                                return true;
                            }
                        }
                        return false;
                    };

#if FS_BM25_USE_NEON
                    float64x2_t vt = vdupq_n_f64(t_vec);
                    int32_t off = 0;
                    for (; off + 8 <= win_len; off += 8) {
                        const uint64x2_t m0 = vcgeq_f64(vld1q_f64(win_acc + off + 0), vt);
                        const uint64x2_t m1 = vcgeq_f64(vld1q_f64(win_acc + off + 2), vt);
                        const uint64x2_t m2 = vcgeq_f64(vld1q_f64(win_acc + off + 4), vt);
                        const uint64x2_t m3 = vcgeq_f64(vld1q_f64(win_acc + off + 6), vt);
                        const uint64x2_t any = vorrq_u64(vorrq_u64(m0, m1), vorrq_u64(m2, m3));
                        if (vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0u) {
                            bool stop = false;
                            for (int32_t u = 0; u < 8; ++u) {
                                if (win_acc[off + u] >= t_vec) {
                                    if (handle_zm_cand(off + u)) { stop = true; break; }
                                }
                            }
                            if (stop) break;
                            if (tighten_t_vec()) vt = vdupq_n_f64(t_vec);
                        }
                    }
                    if (first_essential < m) {
                        for (; off < win_len; ++off) {
                            if (win_acc[off] >= t_vec) {
                                if (handle_zm_cand(off)) break;
                                tighten_t_vec();
                            }
                        }
                    }
#elif FS_BM25_USE_AVX2
                    __m256d vt = _mm256_set1_pd(t_vec);
                    int32_t off = 0;
                    for (; off + 16 <= win_len; off += 16) {
                        const __m256d m0 = _mm256_cmp_pd(_mm256_loadu_pd(win_acc + off + 0), vt, _CMP_GE_OQ);
                        const __m256d m1 = _mm256_cmp_pd(_mm256_loadu_pd(win_acc + off + 4), vt, _CMP_GE_OQ);
                        const __m256d m2 = _mm256_cmp_pd(_mm256_loadu_pd(win_acc + off + 8), vt, _CMP_GE_OQ);
                        const __m256d m3 = _mm256_cmp_pd(_mm256_loadu_pd(win_acc + off + 12), vt, _CMP_GE_OQ);
                        const __m256d any = _mm256_or_pd(_mm256_or_pd(m0, m1), _mm256_or_pd(m2, m3));
                        if (_mm256_movemask_pd(any) != 0) {
                            bool stop = false;
                            for (int32_t u = 0; u < 16; ++u) {
                                if (win_acc[off + u] >= t_vec) {
                                    if (handle_zm_cand(off + u)) { stop = true; break; }
                                }
                            }
                            if (stop) break;
                            if (tighten_t_vec()) vt = _mm256_set1_pd(t_vec);
                        }
                    }
                    if (first_essential < m) {
                        for (; off < win_len; ++off) {
                            if (win_acc[off] >= t_vec) {
                                if (handle_zm_cand(off)) break;
                                tighten_t_vec();
                            }
                        }
                    }
#else
                    for (int32_t off = 0; off < win_len; ++off) {
                        if (win_acc[off] >= t_vec) {
                            if (handle_zm_cand(off)) break;
                            tighten_t_vec();
                        }
                    }
#endif
                } else {
                    // Sparse / zero-threshold fallback: L1-resident bulk scatter with win_mask
                    std::memset(win_mask, 0, static_cast<size_t>(active_words) * sizeof(uint64_t));
                    for (int ei = win_fe; ei < n_active; ++ei) {
                        BmmsCursor& ec = cursors[static_cast<size_t>(win_ord[static_cast<size_t>(ei)])];
                        if (ec.cur_doc < w0) next_geq(ec, w0, block_size, sentinel);
                        const bool first = (ei == win_fe);
                        int32_t pos;
                        if (allow_bitset == nullptr) {
                            pos = first
                                ? bm25_ms_scatter_term<0, true>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      active_words, sc, nullptr, 0, nullptr)
                                : bm25_ms_scatter_term<0, false>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      active_words, sc, nullptr, 0, nullptr);
                        } else if (doc_offsets == nullptr) {
                            pos = first
                                ? bm25_ms_scatter_term<1, true>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      active_words, sc, allow_bitset, bitset_words, nullptr)
                                : bm25_ms_scatter_term<1, false>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      active_words, sc, allow_bitset, bitset_words, nullptr);
                        } else {
                            pos = first
                                ? bm25_ms_scatter_term<2, true>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      active_words, sc, allow_bitset, bitset_words, window_to_doc)
                                : bm25_ms_scatter_term<2, false>(
                                      ec.docs, ec.scores, ec.pos, ec.len, ec.tf_weight, w0, w1,
                                      active_words, sc, allow_bitset, bitset_words, window_to_doc);
                        }
                        ec.pos = pos;
                        sync_cursor_from_pos(ec, block_size, sentinel);
                    }

                    // Scan set bits of win_mask[0..active_words) in strictly ascending doc/window order
                    for (int wi = 0; wi < active_words; ++wi) {
                        uint64_t bits = win_mask[wi];
                        while (bits != 0ULL) {
                            const int b = __builtin_ctzll(bits);
                            bits &= (bits - 1ULL);
                            const int32_t off = (wi << 6) + b;
                            const double ess_sc = win_acc[off];
                            if (threshold > 0.0f && ess_sc + ne_win_sum + cur_eps < static_cast<double>(threshold)) {
                                continue;
                            }
                            const int32_t cd = w0 + off;
                            double exact_sc = ess_sc;
                            double rem_ub = ne_win_sum;
                            bool survived = true;
                            for (int j = win_fe - 1; j >= 0; --j) {
                                const int32_t cj = win_ord[static_cast<size_t>(j)];
                                rem_ub -= u_win[static_cast<size_t>(cj)];
                                BmmsCursor& nc = cursors[static_cast<size_t>(cj)];
                                if (nc.cur_doc < cd) next_geq(nc, cd, block_size, sentinel);
                                if (nc.cur_doc == cd) {
                                    const float n_prod = nc.tf_weight * nc.scores[nc.pos];
                                    exact_sc += static_cast<double>(n_prod);
                                }
                                if (threshold > 0.0f && exact_sc + rem_ub + cur_eps < static_cast<double>(threshold)) {
                                    survived = false;
                                    break;
                                }
                            }
                            if (survived) {
                                emit_window_hit(cd, static_cast<float>(exact_sc));
                                if (first_essential >= m) break;
                            }
                        }
                        if (first_essential >= m) break;
                    }
                }
            }

            w0 = w1;
        }

        flush_pending();
        backfill_zero_and_finalize(false, 0u);
        return;
    }

    // -----------------------------------------------------------------------
    // Fallback: Lazy generational TAAT accumulator (tiny queries, huge eff_k, or no blocks)
    // -----------------------------------------------------------------------
    const uint32_t gen = sc.next_win_gen(static_cast<size_t>(num_windows));
    float* const acc_ptr = sc.acc.data();
    uint32_t* const stamp_ptr = sc.stamp.data();
    auto& touched = sc.touched;
    touched.clear();

    for (int64_t p = qt0; p < qt1; ++p) {
        const int32_t tid = q_tids[p];
        const float w = q_tfs[p];
        const int64_t s0 = term_offsets[tid], s1 = term_offsets[tid + 1];
        for (int64_t idx = s0; idx < s1; ++idx) {
            const int32_t wid = posting_doc_ids[idx];
            if (allow_bitset != nullptr && doc_offsets == nullptr) {
                if (!bm25_ms_bitset_allows_doc(allow_bitset, bitset_words, wid)) continue;
            }
            // Rounded float32 multiply then add, like score_all: the kernel is built with
            // -ffp-contract=off, so FMA-capable builds cannot fuse this into one rounding.
            if (stamp_ptr[wid] != gen) {
                stamp_ptr[wid] = gen;
                touched.push_back(wid);
                acc_ptr[wid] = w * posting_scores[idx];
            } else {
                acc_ptr[wid] += w * posting_scores[idx];
            }
        }
    }

    if (doc_offsets == nullptr) {
        if (all_pos_tf) {
            for (int32_t doc : touched) {
                const float score = acc_ptr[doc];
                if (score > 0.0f) bm25_ms_topk_push(heap, eff_k, score, doc);
            }
            backfill_zero_and_finalize(false, 0u);
        } else {
            for (int32_t doc : touched) {
                const float score = acc_ptr[doc];
                if (!positive_only || score > 0.0f) bm25_ms_topk_push(heap, eff_k, score, doc);
            }
            if (!positive_only && static_cast<int>(heap.size()) < eff_k) {
                for (int32_t d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, 0, num_docs);
                     d < num_docs && static_cast<int>(heap.size()) < eff_k;
                     d = bm25_ms_next_allowed_doc(allow_bitset, bitset_words, d + 1, num_docs)) {
                    if (stamp_ptr[d] != gen) bm25_ms_topk_push(heap, eff_k, 0.0f, d);
                }
            }
            bm25_ms_finalize_topk(heap, eff_k, top_k, qi_out_idx, qi_out_sc);
        }
        return;
    }

    const uint32_t dgen = sc.next_doc_gen(static_cast<size_t>(num_docs));
    uint32_t* const doc_stamp_ptr = sc.doc_stamp.data();
    auto& cand_docs = sc.cand_docs;
    cand_docs.clear();
    if (cand_docs.capacity() < touched.size()) cand_docs.reserve(touched.size());
    for (int32_t wid : touched) {
        const int32_t doc = window_to_doc[wid];
        if (doc >= 0 && doc < num_docs && doc_stamp_ptr[doc] != dgen) {
            if (bm25_ms_bitset_allows_doc(allow_bitset, bitset_words, doc)) {
                doc_stamp_ptr[doc] = dgen;
                cand_docs.push_back(doc);
            }
        }
    }
    for (int32_t doc : cand_docs) {
        const float score = bm25_ms_reduce_windows_stamped(
            acc_ptr, stamp_ptr, gen, doc_offsets[doc], doc_offsets[doc + 1], agg_mode, hybrid_alpha
        );
        if (score > 0.0f) {
            bm25_ms_topk_push(heap, eff_k, score, doc);
        } else if (score == 0.0f) {
            doc_stamp_ptr[doc] = 0u;
        } else if (!positive_only) {
            bm25_ms_topk_push(heap, eff_k, score, doc);
        }
    }
    backfill_zero_and_finalize(true, dgen);
}

} // namespace

extern "C" {

void fast_cpu_bm25_maxscore_build_blocks(
    const int64_t* __restrict__ term_offsets,
    const int32_t* __restrict__ posting_doc_ids,
    const float* __restrict__ posting_scores,
    int vocab_size,
    int block_size,
    int64_t* __restrict__ term_blk_offsets,
    int32_t* __restrict__ blk_max_doc,
    float* __restrict__ blk_max_score,
    float* __restrict__ term_max_score
) {
    if (term_blk_offsets == nullptr || block_size <= 0) return;
    term_blk_offsets[0] = 0;
    if (vocab_size <= 0) return;
    int64_t b_acc = 0;
    for (int tid = 0; tid < vocab_size; ++tid) {
        const int64_t s0 = term_offsets[tid], s1 = term_offsets[tid + 1];
        float t_mx = 0.0f;
        for (int64_t p = s0; p < s1; p += block_size) {
            const int64_t pe = std::min(s1, p + block_size);
            float b_mx = 0.0f;
            for (int64_t x = p; x < pe; ++x) {
                if (posting_scores[x] > b_mx) b_mx = posting_scores[x];
            }
            blk_max_doc[b_acc] = posting_doc_ids[pe - 1];
            blk_max_score[b_acc] = b_mx;
            if (b_mx > t_mx) t_mx = b_mx;
            ++b_acc;
        }
        term_max_score[tid] = t_mx;
        term_blk_offsets[tid + 1] = b_acc;
    }
}

void fast_cpu_bm25_maxscore_topk_filtered(
    const int64_t* __restrict__ term_offsets,
    const int32_t* __restrict__ posting_doc_ids,
    const float* __restrict__ posting_scores,
    const int64_t* __restrict__ term_blk_offsets,
    const int32_t* __restrict__ blk_max_doc,
    const float* __restrict__ blk_max_score,
    const float* __restrict__ term_max_score,
    const int32_t* __restrict__ doc_offsets,
    const int32_t* __restrict__ window_to_doc,
    int num_windows,
    int num_docs,
    int block_size,
    int agg_mode,
    float hybrid_alpha,
    int positive_only,
    int Q,
    const int64_t* __restrict__ q_offsets,
    const int32_t* __restrict__ q_tids,
    const float* __restrict__ q_tfs,
    int top_k,
    int max_threads,
    const uint64_t* __restrict__ allow_bitset,
    int bitset_words,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    if (Q <= 0 || top_k <= 0) return;
    auto fill_empty = [&]() {
        for (int qi = 0; qi < Q; ++qi) {
            for (int k = 0; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
        }
    };
    if (num_docs <= 0 || num_windows <= 0) { fill_empty(); return; }
    if (allow_bitset != nullptr && bitset_words <= 0) { fill_empty(); return; }

    const int eff_k = std::min(top_k, num_docs);
    const int workers = detect_worker_threads(max_threads);

    if (workers <= 1 || Q < 2 || num_windows < 2048) {
        Bm25MsTlsScratch& sc = get_bm25_ms_tls_scratch();
        for (int qi = 0; qi < Q; ++qi) {
            solve_one_query_bmms(
                qi, sc,
                term_offsets, posting_doc_ids, posting_scores,
                term_blk_offsets, blk_max_doc, blk_max_score, term_max_score,
                doc_offsets, window_to_doc, num_windows, num_docs, block_size,
                agg_mode, hybrid_alpha, positive_only,
                q_offsets, q_tids, q_tfs, eff_k, top_k,
                allow_bitset, bitset_words, out_indices, out_scores
            );
        }
        sc.trim_if_huge();
        return;
    }

    const int n_tasks = std::min(workers, Q);
    std::atomic<int> next_q{0};
    parallel_for_chunks(n_tasks, [&](int /*tid*/) {
        Bm25MsTlsScratch& sc = get_bm25_ms_tls_scratch();
        while (true) {
            const int qi = next_q.fetch_add(1, std::memory_order_relaxed);
            if (qi >= Q) break;
            solve_one_query_bmms(
                qi, sc,
                term_offsets, posting_doc_ids, posting_scores,
                term_blk_offsets, blk_max_doc, blk_max_score, term_max_score,
                doc_offsets, window_to_doc, num_windows, num_docs, block_size,
                agg_mode, hybrid_alpha, positive_only,
                q_offsets, q_tids, q_tfs, eff_k, top_k,
                allow_bitset, bitset_words, out_indices, out_scores
            );
        }
        sc.trim_if_huge();
    });
}

void fast_cpu_bm25_maxscore_topk(
    const int64_t* __restrict__ term_offsets,
    const int32_t* __restrict__ posting_doc_ids,
    const float* __restrict__ posting_scores,
    const int64_t* __restrict__ term_blk_offsets,
    const int32_t* __restrict__ blk_max_doc,
    const float* __restrict__ blk_max_score,
    const float* __restrict__ term_max_score,
    const int32_t* __restrict__ doc_offsets,
    const int32_t* __restrict__ window_to_doc,
    int num_windows,
    int num_docs,
    int block_size,
    int agg_mode,
    float hybrid_alpha,
    int positive_only,
    int Q,
    const int64_t* __restrict__ q_offsets,
    const int32_t* __restrict__ q_tids,
    const float* __restrict__ q_tfs,
    int top_k,
    int max_threads,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores
) {
    fast_cpu_bm25_maxscore_topk_filtered(
        term_offsets, posting_doc_ids, posting_scores,
        term_blk_offsets, blk_max_doc, blk_max_score, term_max_score,
        doc_offsets, window_to_doc, num_windows, num_docs, block_size,
        agg_mode, hybrid_alpha, positive_only,
        Q, q_offsets, q_tids, q_tfs, top_k, max_threads,
        nullptr, 0, out_indices, out_scores
    );
}

} // extern "C"
"""

_BM25_MAXSCORE_CPP_SOURCE = (
    _BM25_MAXSCORE_CPP_HEAD + _COMMON_RUNTIME_CPP + _BM25_MAXSCORE_CPP_BODY
)
# No implicit contraction: FMA-capable builds (ARM64, x86 -mfma) used to fuse whatever
# multiply-adds the compiler chose (e.g. the fallback accumulate), so scores and tie
# order depended on the ISA and the fallback disagreed with score_all. Deliberate
# fusion is spelled std::fma (bm25_ms_hybrid_mix), which rounds the same everywhere.
_BM25_MAXSCORE_CXX_FLAGS = ("-ffp-contract=off",)


def _bind_bm25_maxscore_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fast_cpu_bm25_maxscore_build_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_bm25_maxscore_build_blocks.restype = None

    lib.fast_cpu_bm25_maxscore_topk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_bm25_maxscore_topk.restype = None

    lib.fast_cpu_bm25_maxscore_topk_filtered.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fast_cpu_bm25_maxscore_topk_filtered.restype = None
    return lib


def get_bm25_maxscore_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return ``(resolved_backend, loaded_cdll_or_none)`` for Block-Max MaxScore BM25."""
    isa_info = detect_cpu_isa()
    resolved = resolve_cpu_backend(cpu_backend, use_neon=use_neon, isa_info=isa_info)
    if resolved == "numpy":
        return "numpy", None

    candidates = [resolved] if resolved == "portable_cpp" else [resolved, "portable_cpp"]
    for cand in candidates:
        with _LIB_LOCK:
            if cand in _LIB_CACHE:
                cached = _LIB_CACHE[cand]
                if cached is not None:
                    return cand, cached
                continue
        try:
            lib = _compile_shared_kernel(
                "bm25_maxscore",
                _BM25_MAXSCORE_CPP_SOURCE,
                cand,
                isa_info=isa_info,
                extra_flags=_BM25_MAXSCORE_CXX_FLAGS,
            )
            bound = _bind_bm25_maxscore_argtypes(lib) if lib is not None else None
        except Exception:
            bound = None
        with _LIB_LOCK:
            _LIB_CACHE[cand] = bound
        if bound is not None:
            return cand, bound
    return "numpy", None


def build_bm25_maxscore_blocks(
    lib: ctypes.CDLL,
    term_offsets: "np.ndarray",
    posting_doc_ids: "np.ndarray",
    posting_scores: "np.ndarray",
    *,
    block_size: int = 128,
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray", "np.ndarray"]:
    """Build CSR posting block-max metadata for flat or multi-window BM25 indexes."""
    import numpy as np

    vocab_size = int(term_offsets.size) - 1
    dfs = np.diff(term_offsets).astype(np.int64, copy=False)
    n_blocks = int(np.sum((dfs + block_size - 1) // block_size)) if vocab_size > 0 else 0
    term_blk_offsets = np.empty((vocab_size + 1,), dtype=np.int64)
    blk_max_doc = np.empty((max(1, n_blocks),), dtype=np.int32)
    blk_max_score = np.empty((max(1, n_blocks),), dtype=np.float32)
    term_max_score = np.empty((vocab_size,), dtype=np.float32)
    lib.fast_cpu_bm25_maxscore_build_blocks(
        term_offsets.ctypes.data,
        posting_doc_ids.ctypes.data if posting_doc_ids.size else 0,
        posting_scores.ctypes.data if posting_scores.size else 0,
        int(vocab_size),
        int(block_size),
        term_blk_offsets.ctypes.data,
        blk_max_doc.ctypes.data,
        blk_max_score.ctypes.data,
        term_max_score.ctypes.data,
    )
    return term_blk_offsets, blk_max_doc, blk_max_score, term_max_score


__all__ = [
    "build_bm25_maxscore_blocks",
    "get_bm25_maxscore_lib",
]
