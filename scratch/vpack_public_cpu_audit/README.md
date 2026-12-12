# Public vpack CPU and writer comparisons

These probes use the cached Cohere MS MARCO corpus in `$HOME/.cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1`. From the repository root, run `python scratch/vpack_public_cpu_audit/prepare_references.py` to extract the older implementations from their recorded Git revisions before creating a worker bundle. Include the generated `old_packing.py`, `previous.py` and `old_writer.txt` in the bundle.

Use the benchmark profile with four cores, four threads and headroom. Set `PYTHONPATH=packages/fast-shared/src:.` and cap BLAS and OpenMP at four threads. Each command writes `result.json` to the worker's current directory.

| Command under `scratch/vpack_public_cpu_audit/` | Measurement |
| --- | --- |
| `python check.py` | Public PQ4D R64 and previous benchmark helper on 100K passages, with exact ID and score checks at batch sizes 1, 16 and 1,000. |
| `python faiss_matched.py run` | Public PQ4D R64 and FAISS PQ FastScan with FP32 refinement at identical aggregate top-ten recall. FAISS uses the existing peer benchmark environment. |
| `python pack_check.py` | Query preparation and bit packing on 4,096 real passages. It checks strided inputs, empty batches, and exact search outputs before reporting paired timing. |
| `python write_probe.py` | V3 writer bytes, elapsed time and temporary allocations for FP16 and packed10, inline and external. Allocation tracing and uninstrumented timing use separate passes. |

## Public CPU search and writer results

At batch 1,000 on the 100K-passage corpus, the public CPU search recovered 9,951 of 10,000 reference neighbors. Median throughput across five rounds was 5,941 queries/s for vpack and 5,373 for FAISS. The median of the five within-round speed ratios was 1.090×. Batch size matters when applying this result to interactive requests. [Public CPU and FAISS receipts](../../docs/benchmarks/vpack_public_cpu_headroom.json)

On M4 Pro, the same 100K-passage comparison produced 9,938 queries/s for vpack and 9,315 for FAISS at 99.51% recall. Vpack won all five paired rounds on each Mac. The median within-round M4 Pro ratio was 1.067×. [Per-round results](../../docs/benchmarks/vpack_public_cpu_headroom.json)

On M5, writing the 100K × 1,024 index with inline FP16 refinement took a median 130.1 ms, down from 170.3 ms. Temporary allocations during the write fell from 221.3 MiB to 2.4 MiB. Inline packed10 writes fell from 181.5 to 146.2 ms and from 148.2 to 2.4 MiB. The probes compared the entire output file by SHA-256 and reopened it. Timing and allocation tracing ran in separate passes. [V3 writer receipts](../../docs/benchmarks/vpack_writer_memory_headroom.json)

On M4 Pro the inline FP16 write fell from 135.5 to 111.2 ms, and inline packed10 fell from 169.0 to 145.2 ms. Temporary allocations fell to 2.4 MiB for both formats on both Macs. [Writer results](../../docs/benchmarks/vpack_writer_memory_headroom.json)
