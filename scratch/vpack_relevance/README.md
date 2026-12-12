# FiQA passage retrieval against human judgments

The dense study compares the nearest passages to an exhaustive FP32 search and checks how highly each codec ranks passages judged relevant by people. The hybrid study compares keyword search (BM25), compressed dense search (PQ4D), and both public fusion modes. Both studies join passage and query IDs to the same version of FiQA and verify embedding-file hashes before evaluating the sampled corpus. [Pinned relevance judgments](https://huggingface.co/datasets/BeIR/fiqa-qrels/tree/252958f2d646e22cab6d0c72dd3f0d5de6d0655a)

On the M5 EmbeddingGemma 2 sample, 52 of the 56 held-out questions had a judged relevant passage among the 50,000 indexed passages. On those 52, exhaustive search scored 0.3354 on nDCG@10, a measure that gives more credit for relevant passages near the top. All three codecs scored 0.3366, while PQ4D, E8Q C4 and GW1B recovered 558, 556 and 560 of the 560 reference neighbors respectively. Across all 56 questions, exhaustive search scored 0.3114. This sample measures ranking quality for one embedding model and corpus slice. [Measured results](../../docs/benchmarks/vpack_fiqa_judged_relevance.json)

Run the following commands from the repository root with the FiQA parquet files and model inputs in the existing fixture cache. The first command verifies the sampled IDs and writes the label map. Include that map in the worker bundle. Run the evaluations with four threads and headroom.

```sh
python scratch/vpack_relevance/fiqa.py scratch/vpack_relevance/labels.json --prepare
python scratch/vpack_relevance/fiqa.py scratch/vpack_relevance/labels.json --model eg2 --metal
python scratch/vpack_relevance/hybrid_fiqa.py scratch/vpack_relevance/labels.json eg2 bge pplx
```

The dense study selects rerank depth on the development queries and applies it to held-out test queries. The hybrid study uses the shipped defaults with both fusion options and no relevance tuning. BM25 reads full passage text. The dense embeddings use the existing 96-token input limit. Each evaluation writes its own `result.json` in the worker directory.

## What keyword search adds

The M5 CPU run used the ordinary hybrid pipeline on the same 56 held-out FiQA questions, with PQ4D for dense search and full passage text for BM25. The table shows nDCG@10 for questions with a relevant passage present. Both fusion methods used their shipped settings.

| Embedding model | Evaluable questions | Dense | BM25 | Default hybrid | Reciprocal-rank fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE-small | 36 | 0.4870 | 0.2831 | 0.5059 | 0.4818 |
| EmbeddingGemma 2 | 52 | 0.3366 | 0.2463 | 0.3744 | 0.3833 |
| FastPplx | 52 | 0.5541 | 0.2463 | 0.5550 | 0.5167 |

Adding keywords helped EmbeddingGemma 2 most. Default fusion improved 15 questions, tied 34 and worsened seven compared with dense search. The change for FastPplx was small, with nine improvements and nine losses. BGE used a 20K-passage slice. The other two used 50K, so the scores compare modes within a row. [Per-model results and all-query means](../../docs/benchmarks/vpack_bm25_fiqa_judged_relevance.json)
