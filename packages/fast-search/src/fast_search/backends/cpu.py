"""Native BM25 kernels and CPU support shared by the embedding engines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
from typing import Any, Literal

import numpy as np

from .isa import (
    CpuBackendMode,
    VALID_CPU_BACKEND_MODES,
    X86_MULTI_ISA_TIERS,
    _COMMON_RUNTIME_CPP,
    _CXX_FINGERPRINT_CACHE,
    _CXX_FINGERPRINT_LOCK,
    _FsX86ProbeResult,
    _ISA_CACHE,
    _ISA_LOCK,
    _LIB_CACHE,
    _LIB_LOCK,
    _X86_CPUID_PROBE_CPP,
    _compile_shared_kernel,
    _compiler_fingerprint,
    _compute_x86_avx512_downclock_risk,
    _default_cache_dir,
    _find_cxx_compiler,
    _parse_cgroup_v1_quota_text,
    _parse_cgroup_v2_cpu_max_text,
    _parse_proc_cpuinfo_first_scalar,
    _parse_proc_cpuinfo_tokens,
    _probe_x86_cpuid_xcr0,
    _recommend_x86_backend,
    _sysctl_int,
    _sysctl_str,
    cpu_compile_flags,
    detect_cgroup_cpu_limit,
    detect_cpu_isa,
    get_or_compile_kernel,
    parse_linux_x86_cpuinfo,
    resolve_cpu_backend,
)

_BM25_CPP_HEAD = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
"""

_BM25_CPP_BODY = r"""
namespace {

static inline bool bm25_bitset_allows_doc(
    const uint64_t* __restrict__ allow_bitset, int bitset_words, int doc_id
) {
    if (allow_bitset == nullptr) return true;
    const int w = doc_id >> 6;
    if (w < 0 || w >= bitset_words) return false;
    return ((allow_bitset[w] >> (doc_id & 63)) & 1ULL) != 0ULL;
}

struct Hit { float score; int32_t id; };

static inline bool is_better(float sa, int32_t ia, float sb, int32_t ib) {
    if (sa != sb) return sa > sb;
    return ia < ib;
}

struct HitWorse {
    bool operator()(const Hit& a, const Hit& b) const {
        return is_better(a.score, a.id, b.score, b.id);
    }
};

static inline void topk_push(std::vector<Hit>& heap, int eff_k, float score, int32_t id) {
    if (eff_k <= 0) return;
    if (static_cast<int>(heap.size()) < eff_k) {
        heap.push_back(Hit{score, id});
        std::push_heap(heap.begin(), heap.end(), HitWorse{});
    } else if (is_better(score, id, heap[0].score, heap[0].id)) {
        std::pop_heap(heap.begin(), heap.end(), HitWorse{});
        heap.back() = Hit{score, id};
        std::push_heap(heap.begin(), heap.end(), HitWorse{});
    }
}

static inline float reduce_windows_stamped(
    const float* __restrict__ acc,
    const uint32_t* __restrict__ stamp,
    uint32_t gen,
    int w0,
    int w1,
    int agg_mode,
    float hybrid_alpha
) {
    const int nw = w1 - w0;
    if (nw <= 0) return -1e30f;
    auto val_at = [&](int wi) -> float {
        return (stamp[wi] == gen) ? acc[wi] : 0.0f;
    };
    if (agg_mode == 0) {
        float mx = val_at(w0);
        for (int wi = w0 + 1; wi < w1; ++wi) {
            const float v = val_at(wi);
            if (v > mx) mx = v;
        }
        return mx;
    }
    if (agg_mode == 3) {
        float sum = 0.0f;
        for (int wi = w0; wi < w1; ++wi) sum += val_at(wi);
        return sum / static_cast<float>(nw);
    }
    if (agg_mode == 1) {
        const float v0 = val_at(w0);
        float mx = v0, sum = v0;
        for (int wi = w0 + 1; wi < w1; ++wi) {
            const float v = val_at(wi);
            if (v > mx) mx = v;
            sum += v;
        }
        return hybrid_alpha * mx + (1.0f - hybrid_alpha) * (sum / static_cast<float>(nw));
    }
    if (nw == 1) return val_at(w0);
    float m1 = val_at(w0), m2 = val_at(w0 + 1);
    if (m2 > m1) std::swap(m1, m2);
    for (int wi = w0 + 2; wi < w1; ++wi) {
        const float v = val_at(wi);
        if (v > m1) { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    return 0.5f * (m1 + m2);
}

static inline void finalize_topk(
    std::vector<Hit>& heap,
    int eff_k,
    int top_k,
    int32_t* out_idx,
    float* out_sc
) {
    std::sort(heap.begin(), heap.end(), [](const Hit& a, const Hit& b) {
        return is_better(a.score, a.id, b.score, b.id);
    });
    const int n_fill = std::min(eff_k, static_cast<int>(heap.size()));
    for (int i = 0; i < n_fill; ++i) {
        out_idx[i] = heap[i].id;
        out_sc[i] = heap[i].score;
    }
    for (int i = n_fill; i < top_k; ++i) {
        out_idx[i] = -1;
        out_sc[i] = -1e30f;
    }
}

struct PostingCursor {
    const int32_t* docs;
    const float* scores;
    int64_t pos;
    int64_t end;
    int64_t blk_pos;
    int64_t blk_end;
    float tf_weight;
    float max_term_score;
    int32_t cur_doc;
};

static inline void cursor_advance_to(PostingCursor& c, int32_t target, int32_t sentinel_doc) {
    const int32_t* p = c.docs + c.pos;
    const int32_t* e = c.docs + c.end;
    if (p >= e) {
        c.cur_doc = sentinel_doc;
        return;
    }
    if (*p >= target) {
        c.cur_doc = *p;
        return;
    }
    // Exponential galloping stays L1-local on block-sized skips (O(log(jump)) vs O(log(rem)))
    const int64_t rem = e - p;
    int64_t step = 1;
    while (step < rem && p[step] < target) {
        step <<= 1;
    }
    const int32_t* lo = p + (step >> 1);
    const int32_t* hi = (step < rem) ? (p + step + 1) : e;
    p = std::lower_bound(lo, hi, target);
    c.pos = static_cast<int64_t>(p - c.docs);
    c.cur_doc = (c.pos < c.end) ? c.docs[c.pos] : sentinel_doc;
}

struct Bm25TlsScratch {
    std::vector<float> acc;
    std::vector<uint32_t> stamp;
    uint32_t gen = 0u;
    std::vector<uint32_t> doc_stamp;
    uint32_t doc_gen = 0u;
    std::vector<int32_t> touched;
    std::vector<int32_t> cand_docs;
    std::vector<Hit> heap;
    std::vector<PostingCursor> cursors;
    std::vector<int> order;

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

static inline Bm25TlsScratch& get_bm25_tls_scratch() {
    thread_local Bm25TlsScratch scratch;
    return scratch;
}

} // namespace

extern "C" {

void fast_cpu_bm25_build_blocks(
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
    term_blk_offsets[0] = 0;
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

void fast_cpu_bm25_topk_filtered(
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
    (void)block_size;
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
    const bool has_blocks = (
        allow_bitset == nullptr
        && term_blk_offsets != nullptr
        && blk_max_doc != nullptr
        && blk_max_score != nullptr
        && term_max_score != nullptr
        && doc_offsets == nullptr
    );
    const int workers = detect_worker_threads(max_threads);

    auto solve_one_query = [&](int qi, Bm25TlsScratch& sc) {
        const int64_t qt0 = q_offsets[qi], qt1 = q_offsets[qi + 1];
        const int n_terms = static_cast<int>(qt1 - qt0);
        auto& heap = sc.heap;
        auto& cursors = sc.cursors;
        auto& order = sc.order;
        heap.clear();
        if (static_cast<int>(heap.capacity()) < eff_k) heap.reserve(static_cast<size_t>(eff_k));

        if (n_terms == 0) {
            int filled = 0;
            if (!positive_only) {
                if (doc_offsets == nullptr) {
                    for (int d = 0; d < num_docs && filled < eff_k; ++d) {
                        if (!bm25_bitset_allows_doc(allow_bitset, bitset_words, d)) continue;
                        out_indices[static_cast<size_t>(qi) * top_k + filled] = d;
                        out_scores[static_cast<size_t>(qi) * top_k + filled] = 0.0f;
                        ++filled;
                    }
                } else {
                    for (int d = 0; d < num_docs && filled < eff_k; ++d) {
                        if (!bm25_bitset_allows_doc(allow_bitset, bitset_words, d)) continue;
                        if (doc_offsets[d + 1] > doc_offsets[d]) {
                            out_indices[static_cast<size_t>(qi) * top_k + filled] = d;
                            out_scores[static_cast<size_t>(qi) * top_k + filled] = 0.0f;
                            ++filled;
                        }
                    }
                    for (int d = 0; d < num_docs && filled < eff_k; ++d) {
                        if (!bm25_bitset_allows_doc(allow_bitset, bitset_words, d)) continue;
                        if (doc_offsets[d + 1] <= doc_offsets[d]) {
                            out_indices[static_cast<size_t>(qi) * top_k + filled] = d;
                            out_scores[static_cast<size_t>(qi) * top_k + filled] = -1e30f;
                            ++filled;
                        }
                    }
                }
            }
            for (int k = filled; k < top_k; ++k) {
                out_indices[static_cast<size_t>(qi) * top_k + k] = -1;
                out_scores[static_cast<size_t>(qi) * top_k + k] = -1e30f;
            }
            return;
        }

        int64_t total_postings = 0;
        int64_t min_term_postings = static_cast<int64_t>(num_windows) + 1;
        for (int64_t p = qt0; p < qt1; ++p) {
            int32_t tid = q_tids[p];
            int64_t tp = (term_offsets[tid + 1] - term_offsets[tid]);
            total_postings += tp;
            if (tp > 0 && tp < min_term_postings) min_term_postings = tp;
        }

        if (
            has_blocks
            && n_terms >= 2
            && eff_k <= 256
            && total_postings > static_cast<int64_t>(eff_k) * 8
            && min_term_postings <= std::max<int64_t>(1024, num_docs / 16)
            && total_postings <= (static_cast<int64_t>(num_docs) * 3) / 4
        ) {
            cursors.clear();
            const int32_t sentinel = num_windows;
            for (int64_t p = qt0; p < qt1; ++p) {
                int32_t tid = q_tids[p];
                int64_t s0 = term_offsets[tid], s1 = term_offsets[tid + 1];
                if (s1 <= s0) continue;
                float qtf = q_tfs[p];
                PostingCursor c{posting_doc_ids, posting_scores, s0, s1, term_blk_offsets[tid], term_blk_offsets[tid + 1], qtf, qtf * term_max_score[tid], posting_doc_ids[s0]};
                cursors.push_back(c);
            }
            if (cursors.empty()) {
                finalize_topk(heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
                return;
            }
            const int m = static_cast<int>(cursors.size());
            order.resize(static_cast<size_t>(m));
            for (int i = 0; i < m; ++i) order[i] = i;
            for (int i = 1; i < m; ++i) {
                const int key = order[i];
                const int32_t key_doc = cursors[key].cur_doc;
                int j = i - 1;
                while (j >= 0 && cursors[order[j]].cur_doc > key_doc) {
                    order[j + 1] = order[j];
                    --j;
                }
                order[j + 1] = key;
            }
            auto sift_order_right = [&](int idx) {
                const int key = order[idx];
                const int32_t key_doc = cursors[key].cur_doc;
                int j = idx;
                while (j + 1 < m && cursors[order[j + 1]].cur_doc < key_doc) {
                    order[j] = order[j + 1];
                    ++j;
                }
                order[j] = key;
            };

            while (true) {
                if (cursors[order[0]].cur_doc >= sentinel) break;

                const float threshold = (static_cast<int>(heap.size()) == eff_k && heap[0].score > 0.0f) ? heap[0].score : 0.0f;
                double upper = 0.0;
                int pivot_idx = -1;
                int32_t pivot_doc = sentinel;
                if (threshold == 0.0f) {
                    pivot_idx = 0;
                    pivot_doc = cursors[order[0]].cur_doc;
                } else {
                    for (int i = 0; i < m; ++i) {
                        const auto& c = cursors[order[i]];
                        if (c.cur_doc >= sentinel) break;
                        upper += static_cast<double>(c.max_term_score);
                        if (upper + 1e-5 >= static_cast<double>(threshold)) {
                            pivot_idx = i;
                            pivot_doc = c.cur_doc;
                            break;
                        }
                    }
                }
                if (pivot_idx < 0 || pivot_doc >= sentinel) break;
                while (pivot_idx + 1 < m && cursors[order[pivot_idx + 1]].cur_doc == pivot_doc) ++pivot_idx;

                if (cursors[order[0]].cur_doc == pivot_doc) {
                    if (threshold > 0.0f) {
                        double bm_upper = 0.0;
                        for (int i = 0; i <= pivot_idx; ++i) {
                            PostingCursor& c = cursors[order[i]];
                            while (c.blk_pos < c.blk_end && blk_max_doc[c.blk_pos] < pivot_doc) ++c.blk_pos;
                            if (c.blk_pos < c.blk_end) bm_upper += static_cast<double>(c.tf_weight * blk_max_score[c.blk_pos]);
                        }
                        if (bm_upper + 1e-5 < static_cast<double>(threshold)) {
                            int32_t next_blk_jump = sentinel;
                            for (int i = 0; i <= pivot_idx; ++i) {
                                const auto& c = cursors[order[i]];
                                if (c.blk_pos < c.blk_end && blk_max_doc[c.blk_pos] + 1 < next_blk_jump) next_blk_jump = blk_max_doc[c.blk_pos] + 1;
                            }
                            if (pivot_idx + 1 < m && cursors[order[pivot_idx + 1]].cur_doc < next_blk_jump) next_blk_jump = cursors[order[pivot_idx + 1]].cur_doc;
                            if (next_blk_jump <= pivot_doc) next_blk_jump = pivot_doc + 1;
                            cursor_advance_to(cursors[order[0]], next_blk_jump, sentinel);
                            sift_order_right(0);
                            continue;
                        }
                    }
                    float exact_sc = 0.0f;
                    for (int i = 0; i <= pivot_idx; ++i) {
                        PostingCursor& c = cursors[order[i]];
                        exact_sc += c.tf_weight * c.scores[c.pos];
                        ++c.pos;
                        c.cur_doc = (c.pos < c.end) ? c.docs[c.pos] : sentinel;
                    }
                    for (int i = pivot_idx; i >= 0; --i) {
                        sift_order_right(i);
                    }
                    if (!positive_only || exact_sc > 0.0f) topk_push(heap, eff_k, exact_sc, pivot_doc);
                } else {
                    cursor_advance_to(cursors[order[0]], pivot_doc, sentinel);
                    sift_order_right(0);
                }
            }

            if (!positive_only && static_cast<int>(heap.size()) < eff_k) {
                std::vector<uint8_t> in_heap(static_cast<size_t>(std::min(num_docs, eff_k + static_cast<int>(heap.size()) + 16)), 0u);
                std::vector<int32_t> pos_seen;
                for (const auto& h : heap) {
                    if (h.id < static_cast<int32_t>(in_heap.size())) in_heap[h.id] = 1u;
                    else pos_seen.push_back(h.id);
                }
                for (int32_t d = 0; d < num_docs && static_cast<int>(heap.size()) < eff_k; ++d) {
                    if (d < static_cast<int32_t>(in_heap.size())) {
                        if (!in_heap[d]) topk_push(heap, eff_k, 0.0f, d);
                    } else if (std::find(pos_seen.begin(), pos_seen.end(), d) == pos_seen.end()) {
                        topk_push(heap, eff_k, 0.0f, d);
                    }
                }
            }
            finalize_topk(heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
            return;
        }

        // Lazy generational stamp accumulator (O(1) clear; never allocated on BMW queries!)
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
                if (allow_bitset != nullptr && doc_offsets == nullptr && !bm25_bitset_allows_doc(allow_bitset, bitset_words, wid)) continue;
                if (stamp_ptr[wid] != gen) {
                    stamp_ptr[wid] = gen;
                    touched.push_back(wid);
                    acc_ptr[wid] = w * posting_scores[idx];
                } else if (allow_bitset && !doc_offsets && w != 1.0f) {
                    // Match score_all's float32 multiply then add, even on FMA-capable CPUs.
                    const volatile float weighted = w * posting_scores[idx];
                    acc_ptr[wid] += weighted;
                } else {
                    acc_ptr[wid] += w * posting_scores[idx];
                }
            }
        }

        if (doc_offsets == nullptr) {
            if (positive_only || static_cast<int>(touched.size()) >= eff_k) {
                for (int32_t doc : touched) {
                    const float score = acc_ptr[doc];
                    if (!positive_only || score > 0.0f) topk_push(heap, eff_k, score, doc);
                }
            }
            if (!positive_only && static_cast<int>(heap.size()) < eff_k) {
                if (heap.empty()) {
                    for (int32_t doc : touched) topk_push(heap, eff_k, acc_ptr[doc], doc);
                }
                for (int32_t doc = 0; doc < num_docs && static_cast<int>(heap.size()) < eff_k; ++doc) {
                    if (stamp_ptr[doc] != gen && bm25_bitset_allows_doc(allow_bitset, bitset_words, doc)) topk_push(heap, eff_k, 0.0f, doc);
                }
            }
            finalize_topk(heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
            return;
        }

        const uint32_t dgen = sc.next_doc_gen(static_cast<size_t>(num_docs));
        uint32_t* const doc_stamp_ptr = sc.doc_stamp.data();
        auto& cand_docs = sc.cand_docs;
        cand_docs.clear();
        if (cand_docs.capacity() < touched.size()) cand_docs.reserve(touched.size());
        for (int32_t wid : touched) {
            const int32_t doc = window_to_doc[wid];
            if (doc >= 0 && doc < num_docs && doc_stamp_ptr[doc] != dgen && bm25_bitset_allows_doc(allow_bitset, bitset_words, doc)) {
                doc_stamp_ptr[doc] = dgen;
                cand_docs.push_back(doc);
            }
        }
        for (int32_t doc : cand_docs) {
            const float score = reduce_windows_stamped(acc_ptr, stamp_ptr, gen, doc_offsets[doc], doc_offsets[doc + 1], agg_mode, hybrid_alpha);
            if (!positive_only || score > 0.0f) topk_push(heap, eff_k, score, doc);
        }
        if (!positive_only && static_cast<int>(heap.size()) < eff_k) {
            for (int32_t doc = 0; doc < num_docs && static_cast<int>(heap.size()) < eff_k; ++doc) {
                if (doc_stamp_ptr[doc] != dgen && bm25_bitset_allows_doc(allow_bitset, bitset_words, doc) && (doc_offsets[doc + 1] > doc_offsets[doc])) topk_push(heap, eff_k, 0.0f, doc);
            }
            for (int32_t doc = 0; doc < num_docs && static_cast<int>(heap.size()) < eff_k; ++doc) {
                if (doc_stamp_ptr[doc] != dgen && bm25_bitset_allows_doc(allow_bitset, bitset_words, doc) && (doc_offsets[doc + 1] <= doc_offsets[doc])) topk_push(heap, eff_k, -1e30f, doc);
            }
        }
        finalize_topk(heap, eff_k, top_k, out_indices + static_cast<size_t>(qi) * top_k, out_scores + static_cast<size_t>(qi) * top_k);
    };

    if (workers <= 1 || Q < 2 || num_windows < 2048) {
        Bm25TlsScratch& sc = get_bm25_tls_scratch();
        for (int qi = 0; qi < Q; ++qi) solve_one_query(qi, sc);
        sc.trim_if_huge();
        return;
    }

    const int n_tasks = std::min(workers, Q);
    parallel_for_chunks(n_tasks, [&](int tid) {
        const int q0 = (tid * Q) / n_tasks;
        const int q1 = ((tid + 1) * Q) / n_tasks;
        Bm25TlsScratch& sc = get_bm25_tls_scratch();
        for (int qi = q0; qi < q1; ++qi) solve_one_query(qi, sc);
        sc.trim_if_huge();
    });
}

void fast_cpu_bm25_topk(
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
    fast_cpu_bm25_topk_filtered(
        term_offsets, posting_doc_ids, posting_scores, term_blk_offsets, blk_max_doc, blk_max_score, term_max_score,
        doc_offsets, window_to_doc, num_windows, num_docs, block_size, agg_mode, hybrid_alpha, positive_only,
        Q, q_offsets, q_tids, q_tfs, top_k, max_threads, nullptr, 0, out_indices, out_scores
    );
}

} // extern "C"
"""

_BM25_CPP_SOURCE = _BM25_CPP_HEAD + _COMMON_RUNTIME_CPP + _BM25_CPP_BODY


def _bind_bm25_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.fast_cpu_bm25_build_blocks.argtypes = [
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
    lib.fast_cpu_bm25_build_blocks.restype = None
    lib.fast_cpu_bm25_topk.argtypes = [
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
    lib.fast_cpu_bm25_topk.restype = None
    lib.fast_cpu_bm25_topk_filtered.argtypes = [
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
    lib.fast_cpu_bm25_topk_filtered.restype = None
    return lib


def get_cpu_bm25_lib(
    cpu_backend: CpuBackendMode = "auto",
    *,
    use_neon: bool = True,
) -> tuple[str, ctypes.CDLL | None]:
    """Return `(resolved_backend, loaded_cdll_or_none)` for native CSR / Block-Max WAND BM25."""
    return get_or_compile_kernel(
        "bm25",
        _BM25_CPP_SOURCE,
        _bind_bm25_argtypes,
        cpu_backend=cpu_backend,
        use_neon=use_neon,
    )


def pack_allow_bitset(
    allowed: "np.ndarray | Sequence[int]", num_items: int
) -> "np.ndarray":
    """Pack a boolean mask (`[N]`) or integer doc-ID list into a little-endian `uint64` bitset.

    Bit `i` is set iff `(bitset[i >> 6] >> (i & 63)) & 1 == 1`.
    """
    import numpy as np

    n = int(num_items)
    if n < 0:
        raise ValueError(f"num_items must be non-negative, got {num_items}")
    n_words = (n + 63) // 64
    if n == 0:
        return np.zeros((0,), dtype=np.uint64)
    arr = np.asarray(allowed)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or int(arr.size) != n:
            raise ValueError(
                f"boolean allow mask must have shape ({n},), got {arr.shape}"
            )
        padded_bits = n_words * 64
        if n == padded_bits:
            packed_u8 = np.packbits(arr, bitorder="little")
        else:
            buf = np.zeros((padded_bits,), dtype=np.bool_)
            buf[:n] = arr
            packed_u8 = np.packbits(buf, bitorder="little")
        return np.ascontiguousarray(
            packed_u8.view(np.dtype("<u8")).astype(np.uint64, copy=False)
        )
    if np.issubdtype(arr.dtype, np.integer):
        ids = arr.reshape(-1).astype(np.int64, copy=False)
        out = np.zeros((n_words,), dtype=np.uint64)
        valid_pos = np.flatnonzero((ids >= 0) & (ids < n))
        if valid_pos.size > 0:
            v_ids = ids[valid_pos]
            np.bitwise_or.at(
                out, v_ids >> 6, np.uint64(1) << (v_ids & 63).astype(np.uint64)
            )
        return out
    raise ValueError(f"allowed must be bool mask or integer IDs, got dtype {arr.dtype}")
