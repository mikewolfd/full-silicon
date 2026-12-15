# Full Silicon

**Your Mac is the cloud you've been renting.**

Stock MLX runs the Metal GPU and leaves the 16-core Apple Neural Engine asleep. Core ML runs the Neural Engine and leaves the GPU idle. Most local runners are built for single-user `B=1` chat and fall off a swap cliff the moment you hand them real batch work.

**Full Silicon** turns the whole chip on—Metal GPU, 16-core ANE, CPU SIMD/AMX, and unified memory working concurrently—so the Mac already on your desk runs bulk embeddings, document OCR, schema-locked JSON extraction, decision scoring, 100K hybrid search, and 35B MoE pipelines 100% offline, with zero telemetry and a $0.00 API bill.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme_ocr_dark.svg">
  <img alt="Blind test on 2,490 pages: Full Silicon's modified Ovis 0.8B scores 57 out of 100 at 6.1 pages a minute, against 43 to 46 and 1.4 to 3.2 pages a minute for five rival models" src="docs/assets/readme_ocr_light.svg">
</picture>

From the pre-registered blind study in [Paper 8](research/08-gated-vlms-attention-hallucination/main.pdf). Every other result, losses included, is in the [benchmark ledger](docs/BENCHMARKS.md) and the [full showcase chart](docs/benchmarks/pareto_showcase.svg).

## Requirements

- **Supported:** Apple Silicon Macs (verified on 48 GB M4 Pro macOS 26.6 and 24 GB base M5 macOS 27.2.1), macOS 15+ for Core ML ANE bundles and native runners (`macOS 14+` for GPU-only MLX), Python 3.12+, and `uv`.
- **Memory sizing (`<= 80%` wired UMA guard):** **`24 GB`** unified memory is the minimum recommended tier for the full verified single-workload stack (encoders, OCR, decision models, 2B–9B LLMs, `fast-gpt-oss` 20B at `B=16`, and local `QLoRA`/`GRPO`). Step up to **`36–48 GB+`** for `fast-qwen4` (`35B-A3B` MoE), large `B=64–128` 20B sweeps, or multi-model co-residency. `16 GB` is unverified in hardware CI and fits lighter stacks (embeddings, OCR, decision scoring, and 2B–4B extraction).
- **Unsupported:** Windows, Linux, and Intel Macs for Metal GPU / Core ML ANE / Apple Vision execution (`fast-shared` CPU vector & BM25 retrieval via `cpu_kernels`, `CompactRetrievalIndex`, and `BM25Index`, and `fast-worker` multi-machine job scheduling, also run cross-platform on Linux/x86_64/ARM64; `fast-worker` needs only Python 3.12+ stdlib with zero MLX or third-party dependencies). Xcode Command Line Tools are required to compile native ANE `.dylib` runners (`make -C packages/fast-bge-small native`, optional when passing `default_mode="gpu"`); inference needs neither `torch` nor `transformers`.

## Quickstart (`fast-bge-small`, ~0.15-0.35 GB prebuilt download)

From the repository root, run `make build && make serve` to install BGE-small and start the [unified local server](#unified-local-server-full-silicon-serve). The default model provides embeddings at `http://127.0.0.1:8080/v1/embeddings`. For chat as well, run `make build PACKAGES=bge-small,gemma4` before starting the server.

To set up BGE-small manually for Python, run the following commands.

```bash
git clone https://github.com/mikewolfd/full-silicon
cd full-silicon
uv sync --python 3.13 --package fast-bge-small --inexact
make -C packages/fast-bge-small native
.venv/bin/bge-small setup-weights
```

```python
from fast_bge_small import FastBgeSmall

passages = [
    "Ocean currents carry heat from the tropics toward the poles.",
    "A piano has 88 keys.",
]
engine = FastBgeSmall(default_mode="hetero")
query = engine.encode_texts("How does heat move through the ocean?", add_query_prefix=True)
vectors = engine.encode_texts(passages)
print(passages[int((vectors @ query).argmax())])
```

To install multiple packages or build tools, run `uv sync --extra dev --extra extract --extra build` and preview weight downloads (~58.4 GB full across all 9 model packages including `fast-qwen4`, or ~45.6 GB with `--skip-test-extras`) with `.venv/bin/python scripts/setup_all.py --dry-run`.

## How it works

You didn't hit the limit of your Mac when stock local runners crawled or hit swap—you hit the limit of software that only fires one engine at a time and pads every batch like interactive chat.

```text
  Variable-length batch (sorted by token count)
     ├── longest sequences ──▶ Metal GPU (packed varlen / custom kernels) ──┐
     │                                                                      ├──▶ merged outputs in input order
     └── shortest sequences ◀─ 16-core ANE (multifunction Core ML ring)  ───┘
```

Pair that dual-accelerator scheduler with zero-padding sequence packing, shared system-prompt KV caches (`PrefixTree` / `Hydragen v2`), INT8/binary vector indexes, and schema-enforced fast-forward decoding, and throughput scales cleanly inside unified memory.

## Packages

Individual workspace packages retain their stable `fast-*` Python package and import names under the `Full Silicon` monorepo. For the complete package-by-package catalog of architectural designs, custom Metal / Metal 4 NAX / Core ML ANE / C++17 SIMD kernels, codecs, CLI flags, environment variables, and hardware auto-triggers, see [`docs/INVENTORY.md`](docs/INVENTORY.md).

| Workload | Package | What you get | Prebuilt download |
| --- | --- | --- | --- |
| Search short English passages | [`fast-bge-small`](packages/fast-bge-small) | 384d vectors; **0.49 ms** warm query (M4 Pro; `0.79 ms` M5); real-corpus Showcase W1 **`763.1 docs/s`** (`236.1k tok/s`, `0.8280` nDCG@10, **`9.50x`** vanilla / **`7.93x`** length-sorted stock MLX on M5) and **`706.1 docs/s`** (`218.5k tok/s`, **`6.24x`** / **`5.31x`** on M4 Pro). | ~0.15 GB |
| Index 2K passages & page images | [`fast-embeddinggemma-2`](packages/fast-embeddinggemma-2) | Up to 2,048 tokens (128-768d); Showcase W1 matched `@ 2048` on M4 Pro (**`141.6 docs/s`** / `43.8k tok/s`, **`0.9430`** nDCG@10, **`4.44x`** vanilla / **`3.68x`** sorted), Base M5 **`178.1 docs/s`** (`55.1k tok/s`, `0.9430` nDCG@10, **`3.87x`** / **`3.12x`**), `16.2 img/s` lazy vision. | ~0.65 GB |
| Contextual passage & 32K search | [`fast-pplx`](packages/fast-pplx) | Contextual 4K chunking lifts legal nDCG from `0.359` (isolated) to `0.703` (`4.4x` stock), `w512_ov64` `MaxSim` **`0.7569`** (`+7.17 pp` legal), Showcase W1 LongEmbed **`1.0000`** nDCG@10 (**`2.24x`** M5 / **`1.44x`** M4 Pro vs unpatched `public-pplx`), and clean W4 **`B=128 / 32K`** capacity. | ~1.80 GB |
| Check groundedness, choose labels, and compare answers | [`fast-decision-models`](packages/fast-decision-models) | GenRM for groundedness (`0.8993` RAGTruth AUROC), Laya on the Neural Engine for label choice (`119.1` ANE / `228.6 q/s` hetero), and optional Skywork for preference. Fitted profiles can answer `uncertain`. [Decision measurements](docs/benchmarks/decision-stack-close-20261130.md) | ~1.60 GB |
| High-throughput JSON & tools (2B) | [`fast-gemma4`](packages/fast-gemma4) | Clean Showcase W4 **`B=128 / 32K`** capacity (vs `public-gemma4` `B=64` `SWAP_CLIFF`), **`300/300`** Cat-4 (`0.8836`, `63.5 s`), **`60.6 s`** M4 Pro Tri-Modal Dev-Loop (`PASS`) / **`32.4 s`** M5 (`Layer A+B PASS`), bounded `<\|channel>` thinking (**`0.7404`** `MMLU-Redux`, `+25.96 pp`), GPU top-k sampling, and packed `QLoRA`. | ~4.20 GB (~17.0 GB with test extras) |
| Reasoning, tools & 16K JSON (4B/9B) | [`fast-qwen3`](packages/fast-qwen3) | Hybrid GDN + slot-indexed Flash-Decode/GDN rolling; Showcase W4 clean **`B=128 / 16K`** (**`2x`** batch capacity over `public-qwen3.5` `B=64` `SWAP_CLIFF`), 4-bit QuaRot KV, **`300/300`** `4B` Cat-4 (`0.8925`), `K=4` self-consistency (**`0.86`** `MATH-500`), and `9B-OptiQ` Tier-1 (`0.6805` Cat-3). | ~2.60 GB |
| Sparse 35B-A3B MoE JSON, tools & SSE | [`fast-qwen4`](packages/fast-qwen4) | Native Qwen4-Exp (`35B-A3B` `oQ4e`) with schema-constrained JSON, rolling batch extraction, bounded thinking, `B=1` Lightning MTP, mapped PLE sidecars, and OpenAI-compatible SSE serving. M4 Pro `qwen4-hard` **`5/5`** outcome suites **`PASS`** in `1,038 s` (`984 s` Cat 3+4+6; vs unpatched `public-qwen4` `1,800 s` timeout); fits 24 GB M5 at `B=1` (`18.91 GB`, `0 MiB` swap). | ~20.00 GB |
| Extract Markdown & tables from PDFs | [`fast-ocr`](packages/fast-ocr) | Standing 63-PDF Showcase W3 (`42` olmOCR + `21` US-Gov): `fast_ocr_auto` hits **`0.18 pp/s`**, **`0.8233`** combined, **`8.31 GB`** on M4 Pro (**`4.12x`** faster, **`-4.15 GB`**, **`+4.86 pp`** vs weight-matched `public-ovis-mlx-vlm`) and **`0.22 pp/s`**, **`0.8119`**, **`7.94 GB`** on M5 (**`3.06x`**, **`-4.09 GB`**, **`+7.49 pp`**), plus pre-reflow H/F stripping and clean 2-col prose bypass. | ~2.60 GB (~1.10 GB w/ staged Ovis3) |
| Batch 20B MXFP4 MoE generation | [`fast-gpt-oss`](packages/fast-gpt-oss) | `gpt-oss-20b` across **24-48 GB+ Macs**: Cat-4 **`300/300`** (`0.8287`, `12.67 GB` on M4 Pro), auto-clamped `B=16` fit in `13.8 GB` on 24 GB Base M5, and `PrefixDiskStore` + rolling SSE HTTP serving. | ~12.00 GB |
| Compressed vector, IVF & hybrid search | [`fast-search`](packages/fast-search) | Standalone cross-platform `numpy`-only retrieval core (`.vpack v3`, `OSQ-2b/4b`, `PQ4D-C16`, `GW1B`, `E8-2b`, `L5-R4`, `Packed10`, `Grouped9`, `IVFPQ4D`, `IVFMaxSim`, `BM25`, `PoTAS`, `HybridRetrievalPipeline`, C++17 SIMD `NEON`/`AVX2`/`AVX-512`, optional Metal acceleration, `examples/vpack-webgpu/`, planned `crates/` Rust/WASM). | - |
| Shared runtime & gateway | [`fast-shared`](packages/fast-shared) | Unified `hw_check`, cross-platform C++17 SIMD retrieval (`neon`/`avx512`/`avx2`/`portable_cpp`), standing `100K x 1024D` CPU search (`0.0 GB` GPU): `compact_binary_int8_fp16` **`1.0000` R@10** at **`0.109 ms/q`** (`9,167 QPS` NEON) / **`0.092 ms/q`** (`10,928 QPS` `portable_cpp` M4 Pro; `4,693 QPS` M5), `ivfpq4d` `Q=1` **`0.9938` R@10** (**`30.38x`** M4 Pro / **`44.95x`** M5), `allow_bitset` filtered top-k, `.vpack v3 l5_r4` (`dg_55_75` default), `PrefixTree`/`PrefixDiskStore`, and `worker_hooks`. | - |
| Multi-machine GPU/CPU/ANE/mem job queue | [`fast-worker`](packages/fast-worker) | Zero-dependency Python stdlib coordinator + pull worker for macOS Apple Silicon & Linux: separate `gpu`/`cpu`/`ane`/`mem` queues (`bench`, `gpu`, `express`, `cpu`, `mem-heavy`, `ane` profiles), cross-priority BoPF anti-starvation, sub-2ms `AGXAccelerator`/`libIOReport` quiescence & APFS swap-headroom telemetry, PGID & descendant-tree teardown, `wait`/`gc`/`--dedupe-key`/`--preflight`, `--sync bundle --cow-overlay` + atomic `rsync` artifacts, legacy `gpu_queue` SJF handoff bridge, and default-on `fast-gpu-queue` delegation. | - |

## Headline benchmarks (5-Workload Showcase & Dual-Mac Baselines)

All Showcase and Tri-Modal Dev-Loop receipts run locally against matched, **unpatched stock MLX** (`mlx-lm 0.32.2`, `mlx-vlm 0.8.0`, `mlx-embeddings 0.1.0`, `omlx_patched=False`) with deterministic objective verification, 4-bucket unified-memory accounting, and zero-MLX CPU search isolation. Reproduce any workload with `make bench-showcase` or run the `< 60 s` inner-loop check with `make bench-dev PKG=fast-gemma4`. Machine-readable receipts and offline stock caches live under [`docs/benchmarks/baselines/m4pro_48gb/`](docs/benchmarks/baselines/m4pro_48gb/) and [`docs/benchmarks/baselines/m5_24gb/`](docs/benchmarks/baselines/m5_24gb/); see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#19-5-workload-showcase-suite-60-s-tri-modal-inner-loop--fast-qwen4-cross-silicon-verification) for full tables, attribution ladders, and historical `d9f65a3` suites.

For the BGE-small and EmbeddingGemma-2 W1 rows, documents/s includes time spent encoding queries. Tokens/s estimates the document token count from text length. [M4 Pro W1 results](docs/benchmarks/baselines/m4pro_48gb/w1_bge_emb2.json) · [Base M5 W1 results](docs/benchmarks/baselines/m5_24gb/w1_bulk_indexing.json)

| Workload (metric) | Base M5 (`24 GB`, `Apple10 NAX`) | M4 Pro (`48 GB`, `Apple9`) | Comparison vs. unpatched stock MLX (`omlx_patched=False`) |
| --- | --- | --- | --- |
| **W1: BGE-small real-corpus indexing (`NanoBEIR`)** | **`763.1 docs/s`** (`236.1k tok/s`, `0.8280` nDCG@10, `2.06 GB`) | **`706.1 docs/s`** (`218.5k tok/s`, `0.8280` nDCG@10, `2.48 GB`) | **`9.50x`** vanilla / **`7.93x`** length-sorted (M5); **`6.24x`** / **`5.31x`** (M4 Pro) |
| **W1: EmbeddingGemma-2 indexing (`NanoBEIR`)** | **`178.1 docs/s`** (`55.1k tok/s`, `0.9430` nDCG@10, `3.38 GB`) | **`141.6 docs/s`** (`43.8k tok/s`, **`0.9430`** nDCG@10 @ `2048`, `4.02 GB`) | **`3.87x`** vanilla / **`3.12x`** sorted (M5); **`4.44x`** / **`3.68x`** @ matched `2048` (M4 Pro) |
| **W1: Contextual PPLX indexing (`LongEmbed MaxSim`)** | **`1.05 docs/s`** (`13.2k tok/s`, **`1.0000`** nDCG@10, `3.08 GB`) | **`0.44 docs/s`** (`5.58k tok/s`, **`1.0000`** nDCG@10, `4.02 GB`) | **`2.24x`** vanilla / **`2.23x`** sorted (M5); **`1.44x`** / **`1.55x`** (M4 Pro), `+0.30 pp` over `0.9970` stock |
| **W3: 63-PDF mixed OCR (`42` olmOCR + `21` US-Gov)** | **`0.22 pp/s`**, **`0.8119`** combined (`7.94 GB` `auto`; `0.8289` raster) | **`0.18 pp/s`**, **`0.8233`** combined (`8.31 GB` `auto`; **`0.8337`** raster) | **`3.06x`** faster, **`-4.09 GB`**, **`+7.49 pp`** (M5) / **`4.12x`**, **`-4.15 GB`**, **`+4.86 pp`** (M4 Pro weight-matched) vs `public-ovis-mlx-vlm` (`public-pypdfium2` scores `0.3203`, `0.0` TEDS) |
| **W4: Batch & context capacity cliff (`B=1..128`, `2K..32K`)** | `fast-gemma4` `32.4 s` dev-loop (`0 MiB` swap); `fast-qwen3` `132.8 s` (`0 MiB` swap) | `fast-gemma4` clean **`B=128 / 32K`**; `fast-qwen3` clean **`B=128 / 16K`**; `fast-pplx` clean **`B=128 / 32K`** | `fast-gemma4` avoids `public-gemma4` `B=64` `SWAP_CLIFF`; `fast-qwen3` doubles `public-qwen3.5` `B=64` cliff (**`2x`** clean batch) |
| **Qwen4-35B-A3B (`fast-qwen4`, `qwen4-hard`)** | Fits `24 GB` at `B=1` (**`18.91 GB`** peak, `0 MiB` swap in isolated dev-loop) | **`5/5`** outcome suites **`PASS`** in `1,038 s` (`984 s` Cat 3+4+6: `0.46` / `0.7629` / `0.7500`, `MTP 1.00`, `CoT 1.00`, `21.9-25.6 GB`) | Unpatched `public-qwen4` hit **`1,800 s` timeout** on Cat-4 on 48 GB M4 Pro (`docs/benchmarks/baselines/m4pro_48gb/qwen4_vs_stock_head_to_head.json`) |
| **Laya-421M & Kev-0.8B decisions (`1,400` items)** | `laya_ane` `77.0 s` (`0.5079`, `1.58 GB`); `laya_hetero` `37.9 s`; `GenRM` `0.8993` RAGTruth AUROC | `laya_hetero` `59.3 s` (`3.30 GB`) / `laya_ane` `133.1 s` (`1.52 GB`) | **`2.0x`** MLX (hetero) / **`12x-25x`** vs CoreAI ([Section 18.2](docs/BENCHMARKS.md#182-tier-1--vision-outcome-suites-1818-pass)) |
| **GPT-OSS-20B (`MXFP4`, Tier-1 Cat-4 / capacity)** | Auto-clamps to `B=16` inside `13.8 GB` (`24 GB` safe policy) | Cat-4 **`300/300`** valid (`0.8287`, `12.67 GB` peak) | Full 20B weight snapshot (`~12 GB`) required for W4 sweep ([Section 15.2](docs/BENCHMARKS.md#152-dual-mac-tier-1--vision-outcome-suite-results-with-m4-fast-embeddinggemma-2-reruns)) |

- **W5: Standing `100K x 1024D` cross-platform CPU hybrid search (`0.0 GB` GPU RAM, `scripts/bench_cpu_hybrid_100k.py`):** On **M4 Pro (`14` CPUs)**, `compact_binary_int8_fp16` hits **`1.0000` Recall@10** at **`0.1091 ms/q`** (**`9,167 QPS`** NEON; **`0.0915 ms/q` / `10,928 QPS`** `portable_cpp`, `305.4 MB`), `hybrid_pipeline_binary_int8_fp16` hits **`0.9812` Recall@10** at **`0.4032 ms/q`** (**`2,480 QPS`**, `5.36x` vs NumPy), `ivfpq4d` `Q=1` hits **`0.9938` Recall@10** at **`0.1363 ms/q`** (**`7,337 QPS`, `30.38x`**), and `bm25_index` `Q=16` hits **`18,909 QPS` (`15.71x`)**. On **Base M5 (`10` CPUs)**, `ivfpq4d` `Q=1` reaches **`0.1176 ms/q` (`8,502 QPS`, `44.95x`)**, `compact_binary_int8_fp16` `Q=16` hits **`1.0000` Recall@10** at **`0.2131 ms/q` (`4,693 QPS`)**, and `hybrid_pipeline_ivfpq4d` `Q=16` hits **`0.9812` Recall@10** at **`0.4143 ms/q` (`2,414 QPS`, `4.70x`)** ([Section 19.5](docs/BENCHMARKS.md#195-workload-5--100k-cpu-hybrid-search-00-gb-gpu-ram) · [M4 Pro receipt](docs/benchmarks/baselines/m4pro_48gb/cpu_hybrid_100k.json) · [Base M5 receipt](docs/benchmarks/baselines/m5_24gb/cpu_hybrid_100k.json)).
- **Local post-training (Base M5 `d9f65a3`):** Packed `ModernBERT` (`Packed-512`) fine-tuning hits **`33.3 items/s`** (**`42.4 items/s`** cached `L0..17`, **`1.32x`** stock `25.3 items/s`, `5.64 GB` peak), `QLoRA` at `ckpt=1024` runs at **`101.3` packed / `109.8` unpacked supervised tok/s** and **`1,098` vs `727` logical tok/s (`1.51x`)** with shared system-prompt KV reuse (`7.26-9.64 GB` peak on M5; `546` packed / `1,385` shared-prefix logical tok/s on 48 GB M4 Pro), and disaggregated `GRPO` runs `Gemma 4` rollouts on Metal GPU concurrently with `Laya` critic scoring on the ANE (**`2.26` GRPO / `3.53` BoN rollouts/s** = **`4.50x`** `mlx-vlm` + Kev-8bit on M5, `5.63 GB` peak) ([training benchmarks](docs/BENCHMARKS.md#5-local-training--post-training-qlora-modernbert-grpo)).

## Prebuilt Hugging Face artifacts

Pre-compiled `.mlmodelc` Core ML bundles and pre-quantized MLX checkpoints skip local model compilation:

| Package | Prebuilt Hugging Face repo | Contents |
| --- | --- | --- |
| `fast-decision-models` | [`mikewolfd/laya-typed-decisions-421m-coreml-ane`](https://huggingface.co/mikewolfd/laya-typed-decisions-421m-coreml-ane) | 6-bucket multifunction `laya_typed_w8.mlmodelc` (100% Pure-ANE) + FP16 weights + tokenizer |
| `fast-decision-models` | [`mikewolfd/kev-0.8b-mlx-w8`](https://huggingface.co/mikewolfd/kev-0.8b-mlx-w8) | Pre-merged 8-bit (`g64`) `model_w8.safetensors` (`801 MB`) + original Kev tokenizer |
| `fast-pplx` | [`mikewolfd/pplx-embed-v2-context-0.6b-coreml-ane`](https://huggingface.co/mikewolfd/pplx-embed-v2-context-0.6b-coreml-ane) | 4-stage `W8A16` balanced ANE bundles (`64..512`) + FP16 weights + mmap `embed_tokens` |
| `fast-embeddinggemma-2` | [`mikewolfd/embeddinggemma-2-coreml-ane`](https://huggingface.co/mikewolfd/embeddinggemma-2-coreml-ane) | 9 packed `W8A16` ANE bundles (`32..512`) + 3 CPU-SME bundles + FP16 weights + tokenizer |
| `fast-bge-small` | [`mikewolfd/bge-small-en-v1.5-coreml-ane`](https://huggingface.co/mikewolfd/bge-small-en-v1.5-coreml-ane) | 9 FP16 Pure-ANE buckets (`s16..s512`) + weights + tokenizer |
| `fast-gemma4` | [`mikewolfd/gemma-4-e2b-it-early14-coreml-ane`](https://huggingface.co/mikewolfd/gemma-4-e2b-it-early14-coreml-ane) | `Early14` Core ML ANE prefill bundles (`fp16` + `w8`, `1,326` ANE ops) + `150K` vocab remap |

## Limitations & Non-Goals

- **Single-model RAM vs. standalone Core ML:** Running Metal GPU and ANE together consumes more unified memory than a standalone 8-bit Core ML export (for instance, `3.43 GB` vs. `0.84 GB` on EmbeddingGemma-2). Use `mode="ane"` for minimal RAM when latency allows.
- **Rolling SSE vs. batch HTTP serving:** All four LLM servers (`fast-gemma4`, `fast-qwen3`, `fast-qwen4`, `fast-gpt-oss`) support true token-by-token OpenAI/Anthropic SSE streaming (`stream=True`) over `RollingChatHTTPServer` alongside microbatched non-streaming responses; non-streaming batch requests still collect microbatches and return completed responses, and high-concurrency HTTP latency / TTFT under multi-client load is tracked separately from offline throughput benchmarks.
- **Large-batch 20B/35B memory:** `fast-gpt-oss` (`20B`) auto-clamps to `B=16` on `24 GB` Macs (`13.8 GB` peak), while `fast-qwen4` (`35B-A3B`) fits `24 GB` Base M5 at `B=1` (`18.91 GB` peak, `0 MiB` swap) and wants `48 GB+` for multi-batch sweeps (`5/5` outcome suites `PASS` in `1,038 s` on M4 Pro `qwen4-hard` vs unpatched `public-qwen4` `1,800 s` timeout). On `25` tool tasks, the historical `MXFP4-Q4` `fast-gpt-oss` run trailed unconstrained `mlx-lm` accuracy (`9/25` vs `14/25`); full W4 capacity sweeps for `fast-gpt-oss` require staging the full `~12 GB` `MXFP4` weights snapshot.
- **Grammar lift vs. kernel speed:** On structured JSON benchmarks against unconstrained stock `mlx-lm`/`mlx-vlm`, `llguidance` grammar enforcement eliminates malformed JSON alongside kernel speedups; package READMEs report raw speed and validity separately.
- **Hardware coverage:** Verified continuously on M4 Pro and base M5; M1-M3 Macs work via the same MLX/Core ML paths but are not in our hardware CI matrix.

## Unified local server (`full-silicon serve`)

Serve all locally staged chat/VLM/MoE and embedding models on a single port across **OpenAI** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`), **OpenAI Responses** (`/v1/responses`), **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`), **native Batch APIs** (OpenAI `/v1/files` + `/v1/batches`, Anthropic `/v1/messages/batches` using true `generate_batch` and hetero ANE+GPU batching), and **Ollama REST** (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`):

```bash
.venv/bin/full-silicon models                      # Zero-MLX check of locally staged models & aliases
.venv/bin/full-silicon serve                       # Single-port lazy daemon on http://127.0.0.1:8080
.venv/bin/full-silicon serve --ollama-port         # Drop-in Ollama port http://127.0.0.1:11434
.venv/bin/full-silicon ps                          # Show resident models & UMA usage
.venv/bin/full-silicon evict                       # Immediately reclaim Metal UMA heaps
.venv/bin/full-silicon install-service --ollama-port --install --load  # Optional macOS launchd agent
```

With the quickstart’s BGE weights installed and the daemon running, request an embedding from a second terminal. The response contains one 384-value vector.

```bash
curl --fail-with-body http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"bge-small","input":["How does heat move through the ocean?"]}'
```

The parent daemon stays pure-Python/zero-MLX (`~45 MiB` idle): each model lazy-loads inside a killable `SubprocessIdleEngineManager` worker coordinated by an LRU UMA budget (`--max-loaded-gb`, `--idle-unload-sec`), automatically integrates with `fast-worker` (`POST /v1/lifecycle/evict` + strict-bench respawn guard + `--batch-executor auto|fast-worker|local`), and enforces loopback-safe CORS/Origin checks by default (`--cors-origin` to allow additional origins).

### Resume batches after a restart

Set `--batch-storage-dir` to a private local directory and restart the gateway with the same directory, models and coordinator. One gateway can own a directory at a time. For example, with Gemma 4 staged and a local worker running, use this command.

```bash
.venv/bin/full-silicon serve --models gemma4 --batch-executor fast-worker --batch-storage-dir "$HOME/.local/state/full-silicon/batches"
```

The gateway saves inputs, completed rows and worker job IDs before publishing results. Poll the original batch ID after restart. It reconnects to submitted jobs, preserves output order and honors cancellation on both batch APIs. A shutdown leaves durable work resumable. If a submission might have succeeded but its identity or process exit cannot be verified, the gateway holds the batch for reconciliation. Check `fast-worker status --why --all` and the gateway log. Keep the journal and worker artifacts intact. The gateway records local calls before execution. An interrupted group without committed results is reported as an error to prevent replay. Older local or automatic batches can lack enough information to resume. Follow the [rollback procedure](docs/WORKLOAD_ROLLBACK.md) before changing builds. Omitting the directory keeps the original temporary storage behavior.

Treat this directory as sensitive. It contains prompts and results. Active inputs stay pinned. Terminal batch records and generated files become eligible for cleanup after 24 hours when new work is admitted. Delete public uploads with the Files API after use. Stored batch Responses follow the response store's expiry and deletion rules. Single-request conversation history outside a batch remains in memory.

Stage the model, any optional packs and any selected Qwen4 compact vocabulary map locally before accepting durable batches. The gateway reads the model files to compute SHA-256 hashes on first use and checks them again after restart. Keep files stable while jobs run. A change to the weights, tokenizer or pack policy, or a missing identity in an older journal, prevents pending rows from running. Completed results stay readable. Restoring the original bytes before reopening lets pending work resume. Once a batch has failed, submit a new batch to retry it.

Drain outstanding jobs before upgrading and run the gateway and batch runner from the same build. For a software downgrade, use a separate storage directory and preserve the newer journal. Custom in-process engines must provide a trusted, nonempty `batch_model_identity` string identifying the weights and policy actually loaded. A path or model name alone is insufficient.

By default, the gateway CLI pins worker jobs to a verified local node. A coordinator URL alone cannot authorize uploading prompts. Both temporary and durable batches refuse unverified placement before staging data. Image rows that require a multimodal adapter still run locally. A completion row with an array of prompts must fit within the configured chunk size.

Use matching gateway and worker builds for offline GPU reservation checks. Updated workers identify their own reservation even without coordinator status. An older worker cannot provide this proof. The gateway still blocks unknown locks and independent strict jobs.

### Control local batch execution

The default is one batch at a time and one chunk per worker job. With a private storage directory and a local `--batch-executor fast-worker`, you can adjust three independent limits.

| Option | Behavior |
| --- | --- |
| `--batch-chunk-size 2` | Run up to two generation prompts per model call. Accepts 1 through 32 and defaults to 32. |
| `--batch-chunks-per-job 2` | Load the model once and run up to two compatible chunks in sequence. Accepts 1, 2 or 4. |
| `--batch-concurrency 2` | Let two independent batches submit work. Each batch can have one outstanding job. The worker controls hardware admission. |

The gateway rotates waiting durable batches after each committed group. It keeps different models, options and batches separate. Grouping stops at 1 MiB of serialized inputs and options or 65,536 requested generation tokens. Each group publishes together. A cancelled group can lose all its uncommitted rows. Keep the same chunk settings across restarts and retain enough slots to reconnect to every outstanding job. Grouping requires a local runner that understands `--run-batch-group`. It does not enable cross-job caching or distribute work across machines.

**Keep one chunk per job for latency-sensitive work.** On a 24 GB M5, grouping raised throughput but delayed the first published group in all 24 comparisons. None met the 5% latency limit. Grouping remains an explicit opt-in.

The table shows the range across admitted widths 1, 2, 4, 8, 16 and 32. The package benchmark ran 208 timed trials in alternating pairs under strict worker reservations with Gemma 4, MLX 0.32.5, greedy decoding and a 12-token limit. The comparisons used identical answers and token sequences with zero swap growth. The first-result measurement includes process startup and publication. It excludes queue time and competing interactive requests.

| Inputs | Chunks per job | Correct answers per second vs. one chunk | Increase in first-result p95 |
| --- | ---: | ---: | ---: |
| Uniform | 2 | +82–88% | 6.7–9.7% |
| Uniform | 4 | +208–237% | 18.6–29.6% |
| Mixed lengths | 2 | +70–89% | 5.9–34.6% |
| Mixed lengths | 4 | +163–237% | 18.5–65.9% |

### Reuse a local batch model across jobs

By default, each worker job starts a fresh process. A private loopback gateway can keep one Gemma 4 model loaded briefly between durable batch jobs. Use this experimental option only for a single trusted operator. Start a dedicated local worker with `FAST_WORKER_LOCAL_RESIDENT_SEC=5` in its environment and use a matching coordinator and agent. Then add `--batch-resident` to the gateway command.

```bash
.venv/bin/full-silicon serve --models gemma4 --batch-executor fast-worker --batch-resident \
    --batch-storage-dir "$HOME/.local/state/full-silicon/batches"
```

Each job still enters the queue, gets its own lease and publishes its own results. The agent keeps the GPU lock during the idle interval and accounts for that memory. The gateway can ask an idle worker to release the GPU before loading an interactive model. Active reservations still take precedence. The model runner clears prompt, grammar and drafting state before acknowledging success. When the gateway has an interactive GPU model loaded or starting, new batch jobs use fresh processes to protect chat latency. Other models, disk-backed prefix caches and remote jobs also use fresh processes. The worker receipt includes `extra.resident` with the process ID, whether it reused the model, load time and generation time.

To roll back, stop new submissions, let active jobs finish and restart the same gateway without `--batch-resident`. Keep the same private batch directory for recovery. Set the worker interval to zero on its next start to disable retention for all gateways. A gateway restart creates a new reuse scope.

The following checks use the installed CLI and a private scheduler inside a hardware reservation. The benchmark compares four separate submissions per arm in fresh, resident, resident, fresh order. Add `--interactive` to measure a warmed chat request during each job and verify fresh execution under both settings. The optional `--handoff` probe measures how long a subsequent express job waits for the device. Reported memory is an estimate. These runs alone do not qualify a configuration as the default.

```bash
.venv/bin/fast-worker run --profile gpu --sync none --est-sec 150 -- \
    .venv/bin/python -m pytest -q packages/fast-shared/tests/test_batch_resident_hw.py
.venv/bin/fast-worker run --profile bench --cpu-cores 8 --sync none --est-sec 650 -- \
    .venv/bin/python packages/fast-shared/scripts/benchmark_batch_resident.py --handoff --out resident.json
.venv/bin/python packages/fast-shared/scripts/qualify_batch_lab.py --plan
```

The read-only lab check verifies the installed runner and, on macOS, the local coordinator process. It never uploads prompts or runs models. A successful synthetic test on two Macs cannot establish that protected jobs will stay on their assigned machines.

### Reuse Gemma prefixes across local batch jobs

This experimental mode lets a fresh Gemma 4 process restore exact prompt prefixes from disk. Use it on a private loopback gateway with one trusted operator. Add `--batch-cache-token-file PATH` to the durable local worker command above. Use a private regular file (mode `0600`) with a separate random token of at least 32 printable ASCII characters without spaces. Keep the interactive disk cache outside batch storage. Leave `--batch-resident` off.

Send `Authorization: Bearer <token>` on both the OpenAI file upload and batch creation, or on Messages batch creation. Missing or invalid credentials, `Cache-Control: no-store`, or a row with `store: false` bypass reuse for the entire batch. This token controls prefix reuse only. It does not protect the batch API or change retention of inputs and results. Responses, embeddings and Qwen4 do not participate.

The 2 GiB disk cache has one writer. A busy cache runs the next job cold. A change in model bytes, runtime or generation settings invalidates reuse. The native prefix tree checks exact token positions and saves intermediate checkpoints so that editing a tail can still reuse earlier blocks. Check OpenAI `prompt_tokens_details.cached_tokens`, Messages `cache_read_input_tokens` and worker `prefix_disk_restored_tokens` for actual reuse.

Deleting a source, cancelling a batch or reaching the earliest contributing batch deadline revokes the entire private cache. To evict it explicitly, send an authenticated `POST /v1/cache/evict` with `{"model":"gemma4","clear_disk":true}` and check `batch_cache_cleared`. Restarting with the same storage and token permits reuse. Removing the option purges the batch cache on reopen.

### Pin batch jobs to an approved worker

Use this experimental mode only when the operator approves sending prompts to the coordinator and trusts **every agent and bearer holder** in its domain. The coordinator can retain uploaded inputs and results. Gateway file deletion does not erase those copies. Keep the gateway on loopback and use one approved node per gateway. Configure the same installed packages, interpreter, inference settings and offline Gemma 4 assets on each machine.

Add `--batch-approved-node NODE --batch-trust-coordinator --fast-worker-url URL --fast-worker-token-file PATH` to the durable worker command. Use certificate-verified HTTPS or a private local macOS coordinator at its recorded `127.0.0.1` URL with the matching `--fast-worker-state-dir`. Both the coordinator and the agent must support protected jobs. Leave batch residency, disk reuse, parallel batches and multi-chunk jobs off.

Before each upload the gateway submits a no-input job to the installed interpreter. It verifies the node, runtime, model content, lease and result receipt. The actual job runs once on the same node with a fresh lease and GPU reservation. The worker stops the process group if renewal stalls. An incompatible installation fails before upload. Placement does not select another node automatically.

For rollback, drain active jobs, confirm teardown and restart with the placement options removed. Preserve the journal and coordinator artifacts if a submission still needs reconciliation. To test both options independently with synthetic requests in a private local lab, run

```bash
.venv/bin/fast-worker run --profile gpu --sync none --est-sec 180 -- \
    .venv/bin/python -m pytest -q packages/fast-shared/tests/test_batch_cache_hw.py \
    packages/fast-shared/tests/test_batch_placement_hw.py
```

### Inspect batch jobs

For a private gateway bound to loopback and used by a single trusted operator, `--batch-job-views` enables `GET /v1/batches/{id}/jobs` and `GET /v1/messages/batches/{id}/jobs`. Both require durable storage. Use `?offset=0&limit=20` to start and follow `next_offset` until it is null. The maximum page size is 100. A page shows the group, attempt, execution mode, worker job ID, state and a short reason when available. Local calls appear after commit with a null job ID. Keep these views disabled on shared gateways. Worker authentication does not identify individual HTTP callers.

### Check scheduled batches

On Apple Silicon with Gemma 4, Qwen3 and BGE Small staged and a local authenticated worker running, run `make test-gateway-worker` directly from the repository root. It starts the installed CLI, kills it during real jobs, restarts it twice, and verifies worker IDs, results and both cancellation routes. The gateway submits its own GPU jobs. Keep this target outside an existing GPU reservation. The separate `make test-hw` suite covers local execution and the offline guard under a worker reservation.

For a two-machine check, use an authenticated lab coordinator with one M4 Pro and one M5 online. Run the first command outside any worker reservation. It bundles Python sources and a fixed synthetic example, verifies model files and runtime versions before inference, and checks that both jobs overlap even after accounting for clock differences. It never enables portable gateway placement. Use `--chips` to specify a different pair.

```bash
.venv/bin/python packages/fast-shared/scripts/qualify_batch_lab.py --out /private/tmp/batch-lab.json
.venv/bin/fast-worker run --profile bench --cpu-cores 4 --quiesce strict --sync none -- \
  .venv/bin/python packages/fast-shared/scripts/benchmark_batch_groups.py \
  --widths 1 2 4 8 16 32 --groups 2 4 --out /private/tmp/batch-groups.json
```

The benchmark compares fresh processes with groups of two or four sequential chunks. Add `--mixed` for uneven prompt lengths and a partial final chunk. Use `--cache-probe` separately to check native Gemma disk reuse across fresh processes in a temporary directory. Results cover admitted slots and time through publication. They cannot establish active decode width, interactive latency or scheduling fairness. Keep the worker receipt alongside each report.

### Code completion and prefix caching

With Qwen3.5 weights staged, send the text before the cursor as `prompt` and the text after it as `suffix`. The model generates the insertion. Both `/v1/completions` and `/api/generate` use Qwen’s native fill-in-the-middle tokens. Models without this capability reject `suffix`. For a continuation without a suffix, set `use_chat_template: false` on text completions or `raw: true` on Ollama.

```bash
curl --fail-with-body http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","prompt":"def combine(a, b):\n    return (","suffix":")\n\nassert combine(2, 3) == 5\n","max_tokens":10,"temperature":0}'
```

Single-prompt raw Qwen completions cache full 256-token chunks starting with the first request. The next edit can reuse unchanged leading chunks. Each request still generates a fresh answer. Text completion streams deliver a buffered result. For token-by-token output, use chat.

| Generation API | Reused input tokens |
| --- | --- |
| OpenAI chat and text completions | `usage.prompt_tokens_details.cached_tokens` (set `stream_options.include_usage` for streams) |
| Responses | `usage.input_tokens_details.cached_tokens` |
| Anthropic Messages | `usage.cache_read_input_tokens` |
| Ollama chat and generate | `prompt_eval_cached_count` in the final object |

Use `GET /v1/cache` to check each loaded chat model’s prefix memory, budget, hits, misses, hit rate and evictions. Counters cover the current worker generation. Inspecting an unloaded model returns its state without starting it. Send `{"model":"qwen3"}` to `POST /v1/cache/evict` to clear memory while keeping weights loaded. A busy or unloaded worker returns HTTP 409.

Start the server with `--prefix-disk-dir "$HOME/.cache/full-silicon/prefix" --prefix-disk-budget-mb 1024` to keep eligible repeated prefixes across worker eviction and restarts. The disk budget applies per model. Keep this directory private because cached state derives from prompts. Include `"clear_disk":true` in the eviction request to clear both tiers.

## Multi-machine job queue (`fast-worker`)

[`fast-worker`](packages/fast-worker/README.md) coordinates GPU, ANE, CPU, and memory-heavy build jobs across 1-to-N Apple Silicon Macs and Linux hosts using pure Python 3.12+ stdlib (`< 10 ms` bare import, zero MLX/numpy deps, SQLite WAL):

```bash
# Single-machine zero-config (auto-starts a local loopback daemon; local --sync none auto-pins to this Mac)
.venv/bin/fast-worker run --profile bench --label "medium-2m" -- make bench-medium-2m
.venv/bin/fast-worker run --profile cpu --pausable -- .venv/bin/pytest -q packages/fast-worker/tests
.venv/bin/fast-worker submit --profile express --tag hw-check --dedupe-key hw-check-1 -- make hw-check
.venv/bin/fast-worker wait --tag hw-check --json
.venv/bin/fast-worker status --why
```

For a LAN or Tailscale deployment, follow the [multi-machine setup and bundle example](packages/fast-worker/README.md#multi-machine-lab-mode). The worker guide also covers profiles, live tuning, and Row-61 receipts.

## Agent guides & skills

Repository operating rules for coding agents live in [`AGENTS.md`](AGENTS.md) and [`CLAUDE.md`](CLAUDE.md). Three canonical agent skills live in [`packages/fast-shared/skills/`](packages/fast-shared/skills) and are exposed at `.agents/skills/` for workspace auto-discovery as well as via `claude --plugin-dir ./packages/fast-shared`:

- [`apple-silicon-ml-optimizer`](packages/fast-shared/skills/apple-silicon-ml-optimizer/SKILL.md) — M4/M5 hardware optimization playbook, 12,032-entry capability matrix, vision/OCR playbook, dead-ends registry, and `fast-worker` benchmark scheduling discipline.
- [`frontier-ml-architect`](packages/fast-shared/skills/frontier-ml-architect/SKILL.md) — Frontier ML architecture and experiment design workflow for small-to-mid models, quantization, memory/KV compression, and post-training.
- [`frontier-math-prover`](packages/fast-shared/skills/frontier-math-prover/SKILL.md) — Formal proof and numerical verification workflow (Lean 4 / C interval verifiers) with optional CPU-queued batching via `fast-worker`.

## Prior Art, Development & License

- **Compared to `mlx-lm` / `mlx-vlm` and `llama.cpp`:** Those excel at general interactive chat and broad GGUF/MLX model coverage; `Full Silicon` targets high-volume Apple Silicon batch pipelines with ANE offloading, shared-prefix KV reuse, and compact retrieval.
- **Compared to public Core ML exports & Apple CoreAI:** Standalone Core ML models save RAM on single models, while `Full Silicon` adds long-context GPU fallback (`2K-32K`), batch work-stealing, and unified Python/Parquet CLIs.
- **Acknowledgments:** [`zm2231/pplx-context-mlx`](https://github.com/zm2231/pplx-context-mlx) (MIT) inspired `fast-pplx` memmap embeddings, tile-aligned slicing, and parity testing. Built on `mlx`, `mlx-lm`, `coremltools`, `llguidance`, `pypdfium2`, and upstream weights from BAAI, Google, Qwen, Perplexity, OpenAI, and ConvAI.

Code is [MIT licensed](LICENSE) (downloaded upstream model weights remain subject to their original licenses). See [CHANGELOG.md](CHANGELOG.md) for release history and [CONTRIBUTING.md](CONTRIBUTING.md) for contributor workflows, sibling repo syncing, and test suites.
