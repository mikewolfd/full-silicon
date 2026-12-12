# Public vpack CPU and writer comparisons

These probes use the cached Cohere MS MARCO corpus in `$HOME/.cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1`. From the repository root, run `python scratch/vpack_public_cpu_audit/prepare_references.py` to extract the older implementations from their recorded Git revisions before creating a worker bundle. Include the generated `old_packing.py`, `previous.py` and `old_writer.txt` in the bundle.

Use the benchmark profile with four cores, four threads and headroom. Set `PYTHONPATH=packages/fast-shared/src:.` and cap BLAS and OpenMP at four threads. Each command writes `result.json` to the worker's current directory.

| Command under `scratch/vpack_public_cpu_audit/` | Measurement |
| --- | --- |
| `python check.py` | Public PQ4D R64 and previous benchmark helper on 100K passages, with exact ID and score checks at batch sizes 1, 16 and 1,000. |
| `python faiss_matched.py run` | Public PQ4D R64 and FAISS PQ FastScan with FP32 refinement at identical aggregate top-ten recall. FAISS uses the existing peer benchmark environment. |
| `python pack_check.py` | Query preparation and bit packing on 4,096 real passages. It checks strided inputs, empty batches, and exact search outputs before reporting paired timing. |
| `python write_probe.py` | V3 writer bytes, elapsed time and temporary allocations for FP16 and packed10, inline and external. Allocation tracing and uninstrumented timing use separate passes. |
