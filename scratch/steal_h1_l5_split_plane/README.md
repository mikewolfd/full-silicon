# L5 split-plane Stage-0 screen (fs-l4w5)

**KILL the proposed layout change.** At both depths that met the three-model quality target, the dense search improvement on M5 fell below the required 1.80× at Q=1 and Q=8. The best measured MaxSim improvement against per-token L5 was 4.92×, below the 5.00× gate. The timing run added zero swap.

| Shortlist | Dense Q=1 speedup | Dense Q=8 speedup | MaxSim vs per-token L5 | MaxSim vs Q-tiled L5 |
|---|---:|---:|---:|---:|
| 256 | 1.28× | 1.42× | 4.92× | 2.30× |
| 512 | 1.25× | 1.42× | 4.44× | 2.04× |

| Real fixture | Sign flips | Full L5 raw recall@10 | Raw recall loss at R256 / R512 (pp) | FP16 rerank@50 recall at R256 / R512 | Mean uncapped calibrated candidates |
|---|---:|---:|---:|---:|---:|
| [BGE-small](quality_bge.json) | 5.42% | 87.03% | 0.052 / 0.000 | 99.84% / 99.95% | 1474 |
| [EmbeddingGemma-2](quality_eg2.json) | 5.44% | 89.79% | 0.000 / 0.000 | 99.87% / 99.90% | 888 |
| [FastPplx](quality_pplx.json) | 5.42% | 91.93% | 0.000 / 0.000 | 100.00% / 100.00% | 345 |

R128 missed the 99.5% rerank recall floor on BGE-small (98.83%). R512 preserved the full-scan raw recall@10 on all three models. The score bound required more than 256 candidates on average for all three models. All 35 zero embeddings from FastPplx remained in the rankings with the production zero-vector sentinel. The sign-flip denominator excludes these rows because their direction is undefined.

The candidate reads the existing sign plane of the uniform L5 codec, shortlists passages, and restores the full L5 code for those candidates. It uses four-bit queries for dense retrieval and one-bit queries for MaxSim.

## Quality method

[prepare_fiqa.py](prepare_fiqa.py) selects real FiQA passages and queries from a pinned dataset revision, runs each named encoder with a 96-token ceiling and saves the vectors and hashes. BGE-small uses 20,000 passages at 384 dimensions, EmbeddingGemma-2 uses 50,000 at 512 MRL dimensions, and FastPplx uses 50,000 at its full 1,024 dimensions. These are fresh fixtures. Exact brute-force FP32 top tens define recall. A result counts embedding-neighbor agreement. [FiQA dataset](https://huggingface.co/datasets/BeIR/fiqa/tree/12dc171a9d06c5d67745ad2bdc96a38b0910682a)

[quality.py](quality.py) builds each index with the production B2_4x2 encoder, uniform grid and single alpha. It checks the extracted sign word against the dequantized coordinates for every passage and measures flips against the original centered and rotated embeddings. The fixed candidates are the top 128, 256 or 512 four-bit-query scores. Full L5 scoring reorders these candidates, and the optional rerank step scores the top 50 against the FP16 vectors. Ties favor the lower passage row.

The probabilistic screen calibrates a score threshold on 128 randomly selected queries. For each query it measures the gap between the 50th coarse score and the smallest coarse score among the exhaustive L5 top 50. The 128th order statistic supplies a one-sided 99% split-conformal margin under exchangeability. The other 384 queries measure coverage, candidate count and recall independently. The receipt includes both the full variable-size shortlist and its capped 512-candidate version. The cap can reduce coverage. This is an empirical score bound inspired by probabilistic pruning, with no guarantee against a change of corpus or query distribution.

## M5 timing method

[speed.py](speed.py) runs five paired ABBA/BAAB rounds per comparison, with warm-up and identical query order for both arms. Latencies include transforming queries, scoring, selecting candidates, rescoring and returning the top ten rows to the host. Index construction and warm-up are outside the timer. Each round uses 16 query samples twice per arm, and its speedup is the ratio of median latencies. The reported speedup is the median of those five ratios. The worker reserved four threads and used headroom. [M5 worker receipt and per-round latencies](m5_speed.json)

Dense timing uses the first 196,608 distinct Cohere MS MARCO embeddings from the existing 1M-passage fixture at 1,024 dimensions. Both layouts use one global center. The split index holds the same number of bytes as the packed index. At search time it derives a temporary norm vector from the stored FP16 bias, gathers shortlisted sign and tail words, and reconstructs the original L5 rows. An independent sample checks the reconstructed-row scores against the original layout. The reference and candidate share the production Metal scoring kernels.

MaxSim timing uses the ragged 256-passage contextual MS MARCO fixture and 16 real queries with eight contextual tokens each. Repeating its original 6,141 tokens 33 times produces 202,653 tokens in 8,448 documents. This measures throughput at the target working-set size. The tiled rows are duplicates and cannot establish ranking quality on 8,448 unique passages. The one-bit shortlist uses the production register-resident MaxSim kernel. The selected documents receive full L5 scoring and ragged aggregation. The ticket's full-scan reference scores each query token individually, and a second reference scores all eight together.
