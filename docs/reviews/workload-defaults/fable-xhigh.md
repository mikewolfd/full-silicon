# Full Silicon default inference options against the 15 workload scenarios

Review of the frozen snapshot, read-only; nothing was executed. "Measured" figures are quoted from receipts and benchmark docs in the snapshot and were not re-derived.

## Verdict

Keep most engine defaults: greedy decoding, full output vocabulary, strict fixed-separator JSON and the chip-gated drafting rules are backed by receipts for batch extraction and PDF-to-Markdown. The problems sit at the request surface, where the same request gets different behavior depending on how it arrives.

1. **Presets:** `editing-revision` and `layout-conversion` change nothing by default, and `verbatim-transcription` does not return plain text on VLM-routed pages.
2. **Streaming:** a streamed gateway request uses a different decoder from a non-streamed one. On GPT-OSS this flips reasoning on or off.
3. **Tools:** `tools` is advertised for Gemma 4, Qwen3 and GPT-OSS, but only the Qwen4 engine reads tool definitions or returns `tool_calls`. On the gateway's OpenAI chat route even Qwen4 gets the tools as a text block.
4. **Decision models:** `decision-models score` defaults to Kev, which the closing record calls experimental.
5. **Silent drops:** `stop`, `top_k` and `repetition_penalty` are parsed and then dropped on the OpenAI chat route, and several truncation limits are silent.

Evidence tags: **[M]** measured in a repository receipt, **[S]** read from code, **[P]** my proposal.

## 1. Public entry points

| Surface | Entry | Serves | Source |
| --- | --- | --- | --- |
| Gateway | `full-silicon serve`, `full-silicon-serve` | Seven catalog models over OpenAI, Responses, Anthropic, Batches and Ollama routes | `packages/fast-shared/src/fast_shared/gateway.py:113-311`, `:1313-1371` |
| Chat CLIs | `gemma4`, `fast-qwen3`, `fast-qwen4`, `gpt-oss` | `generate`, batch `extract`/`parquet`, `serve`; Qwen4 adds `chat`, `ocr` | each package's `pyproject.toml` `[project.scripts]` |
| Embedding CLIs | `bge-small`, `embeddinggemma-2`, `fast-pplx` / `pplx-embed` | `embed`, `parquet`, `serve`, `index`, `search` | `packages/fast-shared/src/fast_shared/cli_common.py:24-59`, `:443-540` |
| OCR | `fast-ocr run\|bench\|verify` | Router plus backends | `packages/fast-ocr/src/fast_ocr/cli.py:975-1026` |
| Decision | `decision-models score\|verify\|refit\|...` | GenRM, Laya, Skywork, Kev, CPU routers | `packages/fast-decision-models/src/fast_decision_models/cli.py:1128-1241` |
| Python | `FastGemma4Engine`, `FastQwen3Engine`, `FastQwen4Engine`, `FastGptOssEngine`, the three embedders, `AutoOCRPipeline`/`FastOCR`, `GenRMScorer`, `RewardModelScorer` | Direct dispatch | engine modules cited below |
| Zaya | None | Research notes only; no package or entry point | `scratch/steal_zaya15/` |

Catalog names resolve to one checkpoint each [S]:

- **`gemma4`** is Gemma 4 E2B 4-bit; other sizes load only through `--model-dir` (`packages/fast-gemma4/src/fast_gemma4/engine.py:658-669`).
- **`qwen3`** is Qwen3.5-4B-OptiQ-4bit. Qwen3.6 exists only as the `35b-a3b` preset (`packages/fast-qwen3/src/fast_qwen3/paths.py:9-29`).
- **`qwen4`** is the 35B-A3B checkpoint; **`gpt-oss`** is the 20B model.
- OCR, the decision models and non-default checkpoints are not on the gateway (custom specs need `--config`, `gateway.py:455-495`).

Chat requests take one of three paths [S]:

- **Direct:** CLI or Python calls `engine.generate_batch`.
- **Gateway non-stream and Batches API:** `ChatMicroBatcher` calls the worker's `engine.generate_batch` after `_filter_supported_kwargs` removes anything the engine does not declare (`packages/fast-shared/src/fast_shared/server.py:1746-1770`, `packages/fast-shared/src/fast_shared/idle_evict.py:2117-2142`).
- **Gateway stream:** `ContinuousStreamingDispatcher` drives a per-family slot backend that reads a fixed subset of options (`packages/fast-shared/src/fast_shared/idle_evict.py:2190-2203`, `packages/fast-shared/src/fast_shared/rolling_server.py:3617-3671`).

`--scenario` exists only on `gemma4 generate` and `fast-ocr run` (`packages/fast-shared/src/fast_shared/workload_scenarios.py:12-34`). The gateway, the batch subcommands, `serve` and every other CLI have no preset, and HTTP has no `speculative_mode` field (`server.py:1384-1438`).

## 2. Shipped defaults by family

Shared HTTP defaults [S]: `max_tokens` 512, `temperature` 0.0, `top_p` 1.0, `seed` 42, thinking off, `speculative` unset (`server.py:1391-1400`). Ollama and OpenAI clients that assume sampling get greedy output.

### Chat models

| Family | Drafting default | Thinking and JSON | Fallbacks and differences | Decision |
| --- | --- | --- | --- | --- |
| Gemma 4 | On at T=0 and batch 4 or less: session suffix lookup at batch 1, prompt lookup at 2-4; off at any T>0 even with `--speculative` (`fast_gemma4/engine.py:314-325`, `:4086-4142`) | Thinking off. JSON uses fixed `": "` separators; INT8 KV when a schema is set (`engine.py:797-816`, `fast_gemma4/grammar.py:52`) | The assistant drafter loads only for E2B, only from local cache, and failure is silent (`engine.py:1611-1632`). The CLI passes `mtp_drafter=None`; the gateway keeps `"auto"` (`fast_gemma4/cli.py:82`, `:101`) | Keep; align CLI and gateway |
| Qwen3.5/3.6 | Native drafter auto only for dense models with drafter weights and hidden size 3584 or more; session suffix auto at batch 1 for dense models with hidden size 2048 or more and no native drafter; MoE and 0.8B excluded (`fast_qwen3/mtp_drafter.py:134-157`, `fast_qwen3/engine.py:390-425`) | Thinking off. KV is BF16, switching to 4-bit at long context (`engine.py:799-816`) | `generate_batch` swallows unknown options (`engine.py:3911`). The CLI has no image, session or messages flags (`fast_qwen3/cli.py:534-550`) | Keep; probe which path the 4B default takes |
| Qwen4 | Drafter auto at batch 1 only (`fast_qwen4/engine.py:1639-1664`) | Thinking off unless effort or budget is given (`fast_qwen4/chat.py:504-507`) | Native tools; tools plus schema is an error (`engine.py:2937-2938`). Vision off (`engine.py:454`). `session_id` only on `generate_chat_stream`, so non-stream gateway calls drop it | Keep |
| GPT-OSS | Not traced | Reasoning effort `low` on free text even with thinking off; skipped with a schema; 128-token answer reserve only when `max_tokens` is 512 or more (`fast_gpt_oss/engine.py:158-230`) | The CLI prunes output vocabulary to 131,072; the gateway uses the full vocabulary (`fast_gpt_oss/cli.py:599`, `engine.py:440`) | Probe before use; change the stream mismatch |

### Embedders [S]

| Model | Default | Decision |
| --- | --- | --- |
| BGE-small | 384-d, `hetero` mode, silent truncation at 512 tokens, no query prefix unless requested (`packages/fast-bge-small/src/fast_bge_small/engine.py:199-221`, `:693-745`) | Keep; report truncation |
| EmbeddingGemma-2 | 768-d, 2,048-token limit, no task prompt unless requested; search adds the query prompt by default while index building leaves the document prompt off (`packages/fast-embeddinggemma-2/src/fast_embeddinggemma_2/engine.py:1426-1439`, `:2178`, `:2322`) | Probe the asymmetry |
| PPLX | `mode="auto"`, long-context limit from the GPU model, contextual-chunk API separate (`packages/fast-pplx/src/fast_pplx/engine.py:1018`, `:1109`, `:1798`) | Keep; not traced further |

`embed` and `/v1/embeddings` add no prefix (`server.py:753-756`), while the `search` CLI always adds the query prefix (`cli_common.py:701`). Vectors from the two paths are not interchangeable for queries.

### OCR router and backends [S]

Routing order is native PDF text, then Apple Vision, then the Ovis VLM, then optional Qwen4 escalation. Each page records `backend_used`, visible only with `--json` (`packages/fast-ocr/src/fast_ocr/pipeline.py:2355`).

- **Output:** Markdown, hybrid tables, strict table grammar off (`packages/fast-ocr/src/fast_ocr/cli.py:139-157`).
- **Header and footer stripping:** on by default, but applied only when the format is Markdown (`pipeline.py:2315-2327`, `:2930`; `packages/fast-ocr/src/fast_ocr/ovis_engine.py:3359-3369`).
- **Limits:** 8,192 tokens per page with continuation off; zoom recovery off (`cli.py:158-165`, `:245`; `pipeline.py:1018`).
- **Language:** fixed to `en-US` with no CLI flag; Vision language correction is off under `auto` and on for standalone `apple-vision` (`pipeline.py:1012`, `:1057-1060`).
- **VLM checkpoint:** depends on what is staged: mixed-precision OvisOCR3, then 8-bit OvisOCR3, then OvisOCR2 (`packages/fast-ocr/src/fast_ocr/paths.py:437-441`). I did not trace the full resolver.

Decision: keep the router; change the text format and record the resolved checkpoint.

### Decision, reward and scoring models

| Model | Role and default | Evidence | Decision |
| --- | --- | --- | --- |
| GenRM | Groundedness; returns `uncertain` inside the fitted margin; context cut to 8,000 characters, head and tail kept (`packages/fast-decision-models/src/fast_decision_models/genrm.py:60`, `:387-396`) | [M] Base M5, RAGTruth: 89.30% accuracy at 76.33% coverage (tier-1), 88.36% at 74.46% (fresh remainder) | Keep margin; opt in to the noise band for coverage |
| Laya | Label choice on the Neural Engine | [M] Score vectors reproduced on 1,550 paired inputs | Keep |
| Skywork (`reward-model`) | Preference among 2-8 candidates | [M] Base M5, RewardBench-2 unseen: 92.92% at 67.97% coverage | Keep, explicit opt-in |
| Kev 0.8B / 4B | Experimental per the closing record, yet the CLI default when neither `--answer` nor `--profile` is given (`fast_decision_models/cli.py:96-97`, `:1135`) | `docs/benchmarks/decision-stack-close-20261130.md:24` | Change the default |

The fitted profiles cover the base M5 only; cross-chip checks were skipped by owner decision (`decision-stack-close-20261130.md:23`).

## 3. The four presets against behavior

| Preset | Sets | What actually changes | Decision |
| --- | --- | --- | --- |
| `original-writing` | `--no-speculative` | Turns off suffix lookup and also the neural drafter (`fast_gemma4/mtp_drafter.py:115`). | Keep for now; probe |
| `editing-revision` | `--speculative-mode=suffix` | Nothing by default: the CLI loads no neural drafter, so batch-1 greedy decoding already uses suffix lookup. It differs only with `--mtp-drafter`. | Explicit opt-in; fix the doc |
| `verbatim-transcription` | `--format=text --no-strip-headers-footers` | `text` and `raw` share one code path, and the second flag is redundant because stripping only runs for Markdown. VLM pages come back as raw model Markdown. | Change |
| `layout-conversion` | `--format=markdown` | Nothing; Markdown is the default. | Keep as an alias and say so |

Notes on each:

- **`original-writing`:** The lookup half is supported: fresh prose accepted 2 of 35 proposed tokens greedy, and the sampled prototype ran 0.970× at T=0.6 [M, M4 Pro, 3 cases]. The drafter half is not: free text at batch 1 ran 2.13× (M4 Pro) and 2.49× (M5) with the drafter, though not token-identical to ordinary decoding [M, `docs/BENCHMARKS.md:446`]. There is no spelling for "drafter only", because `--speculative-mode=mtp` still falls through to suffix lookup when no drafter loads (`engine.py:4086-4093`).
- **`editing-revision`:** It does nothing at T>0, and nothing with `--image`, since the mode is not passed to the multimodal path (`engine.py:2847-2867`). The documented `--session-id` example cannot carry state between invocations because session trees live in process memory (`engine.py:899-913`). The underlying benefit is real: 405 of 515 code-edit tokens accepted greedy, and 2.26-2.28× valid edits per second in the sampled research prototype [M, M4 Pro, 3 cases].
- **`verbatim-transcription`:** The VLM prompt always asks for Markdown with HTML tables and image-box tags, and non-Markdown formats skip cleanup (`ovis_engine.py:131-144`, `:3359-3369`). One document can therefore mix plain text from native and Vision pages with raw Markdown from VLM pages. Language correction, zoom recovery and DPI are not settable from a preset.
- **`layout-conversion`:** Strict table grammar is a candidate addition: 1.85× decode with 6 of 6 exact parity on FinTabNet [M, M4 Pro, n=6, `docs/BENCHMARKS.md:893`].

## 4. Surprising defaults and unavailable switches

1. **GPT-OSS reasoning flips with `stream`.** The streaming backend treats the always-sent `enable_thinking=False` as "skip" (`rolling_server.py:2805-2813`). The non-stream engine ignores that flag and reasons at `low` (`fast_gpt_oss/engine.py:213-216`).
2. **Gemma streaming drops per-request behavior.** The slot backend fixes KV precision as if no schema were present and never reads `speculative`, `mode` or thinking budgets (`rolling_server.py:532-540`, `:646-711`). Streams also get no suffix or neural drafting.
3. **Tools.** The Gemma 4, Qwen3 and GPT-OSS engine packages contain no reference to `tools` or `tool_calls`, yet the catalog advertises it (`gateway.py:216`, `:244`, `:301`). On the gateway's OpenAI chat route, tools become a system-text block even for Qwen4, because the subprocess manager's signature has no explicit `tools` parameter (`server.py:2555-2558`, `idle_evict.py:1583-1589`). Other protocol adapters were not traced.
4. **Dropped parameters.** `stop`, `top_k` and `repetition_penalty` are parsed (`server.py:1429-1437`), but no chat engine's `generate_batch` declares them. I found stop-sequence trimming only in the Anthropic adapter (`packages/fast-shared/src/fast_shared/anthropic_api.py:1117`).
5. **GPT-OSS quality trails stock on M4 Pro** [M, `docs/BENCHMARKS.md:205-222`]. Speed still favors the project engine (1.23× and 1.61×); the cause of the quality gap is not established.

   | Task | Project engine | Stock |
   | --- | --- | --- |
   | Reasoning, valid answers (n=75) | 40 | 69 |
   | Structured, objective score | 0.5063 | 0.5755 |
   | Tool decisions correct (n=25) | 9 | 14 |

6. **Short GPT-OSS replies.** Below 512 `max_tokens` there is no answer reserve while reasoning stays on (`engine.py:176-177`).
7. **One-shot CLIs repeat work per request.** Both preset-bearing commands load the model and rebuild the prefix cache, session tree and grammar on every call. The CLI `--json` payload also omits the stats that say which decode path ran (`fast_gemma4/cli.py:227-239`).
8. **`--compact-json` on Gemma is measurably worse:** field F1 0.766 minified against 0.945 with the default separators [M, M5, n=150, batch 8, `docs/BENCHMARKS.md:186-188`].
9. **Idle unload at 300 seconds** discards a model's in-memory session state (`gateway.py:54`). A tool wait longer than that restarts cold unless a prefix disk directory is set. This is inferred from the code, not observed.

## 5. Scenario mapping

| Scenario | Best-supported route | Decision | Basis and what to watch |
| --- | --- | --- | --- |
| `question-answering` | Gemma or Qwen3 non-stream; GenRM `--answer` to check | Keep | [M] 294/476 grounded-answer tokens accepted. Both decoders gave an unsupported quote on the missing-record case, so abstention needs the verifier. |
| `original-writing` | Gemma with the preset | Keep, probe | See section 3. Avoid GPT-OSS for short replies without `reasoning_effort=skip`. |
| `verbatim-transcription` | `fast-ocr run --json` | Change | Text format is not plain on VLM pages; language is fixed to `en-US`. |
| `layout-conversion` | `fast-ocr run` default | Keep | [M] 63 PDFs: combined 0.8119 (M5) and 0.8233 (M4 Pro) against 0.7370 and 0.7747 for the public Ovis baseline. `--backend ovis` scored 1.0-1.7 points higher at slightly lower speed. |
| `structured-extraction` | Chat `extract`/`parquet` with a schema | Keep | [M] Gemma strict: 150/150 valid, F1 0.9459. A grammar fixes syntax, not values; missing fields need a nullable schema. |
| `template-completion` | Schema-constrained slots, caller renders | Probe | No renderer among the entry points I inventoried. |
| `editing-revision` | Long-lived Gemma engine with `session_id` | Explicit opt-in | Preset is a no-op on the CLI. |
| `summarization-rewriting-translation` | Gemma default | Keep | [M] Replay: 34.5% of summary tokens matched with source text, 0.3% without. For translation avoid the GPT-OSS CLI's pruned vocabulary and OCR `--latin-only`. |
| `comparison-reconciliation` | OCR with `--no-strip-headers-footers`, extraction per side, `check-constraints` | Explicit opt-in | Default Markdown strips running headers and page codes. |
| `classification-search-ranking` | Laya for labels; embedder `index`/`search` | Change | Kev is the CLI default; prefixes differ between `embed` and `search`. |
| `calculation-reasoning` | Gemma or Qwen4 with thinking requested | Explicit opt-in | [M] Gemma E2B 280/435 against stock 292/435 (M5). GPT-OSS validity gap in section 4. |
| `visual-interpretation` | `gemma4 generate --image` | Probe | [M] Default 280 soft tokens: FinTabNet TEDS 0.7665 (n=4) against 0.8293 at 1,120 (n=2). Qwen4 vision is off; the Qwen3 CLI has no image flag. |
| `code-queries-tool-calls` | Schema-constrained JSON; native `tools` only on Qwen4 direct | Change | [M] Gemma: 123/150 tool decisions strict, 125/150 unconstrained, with 150 against 142 usable outputs. |
| `verification-repair` | GenRM `--answer`; repair as an edit | Keep | 8,000-character context limit; profile verified on base M5 only. |
| `multi-turn` | Gateway with `session_id` or `prompt_cache_key` | Probe | Streams skip drafting; Qwen4 non-stream drops `session_id`; GPT-OSS has none. |

## 6. Priorities

Each stands alone.

1. **Make stream and non-stream agree, or document the difference.** Start with GPT-OSS reasoning, then Gemma KV precision under a schema.
2. **Fix `verbatim-transcription`.** Either post-process VLM pages to plain text or rename the format, and expose language and correction settings.
3. **Change the `decision-models score` default** from Kev to an explicit required backend.
4. **Tools:** remove the capability from catalog entries that cannot return `tool_calls`, and pass `tools` through the subprocess manager for Qwen4.
5. **Reject unsupported request parameters** instead of dropping them.
6. **State in the scenario doc** that `editing-revision` and `layout-conversion` are no-ops by default, and add `speculative_mode` to HTTP if presets should apply there.
7. **Align construction defaults** between CLI and gateway: Gemma drafter loading and GPT-OSS vocabulary.
8. **Run the probes** in section 7 before changing any drafting default.

## 7. Unresolved claims and smallest checks

| Claim | Smallest check |
| --- | --- |
| `editing-revision` selects a different path | One batch-1 greedy call with and without `speculative_mode="suffix"`; compare `stats["speculative_backend"]` (`engine.py:4233-4243`). |
| Suffix lookup is harmless on greedy fresh prose | Paired runs on the three prose cases in `scratch/steal_zaya15/gemma_sampled/cases.py` at T=0, lookup on against off; pass at 0.98× or better. |
| GPT-OSS answers the same streamed or not | One prompt, both paths, T=0; compare reasoning presence and completion tokens. |
| GPT-OSS validity gap comes from the reasoning budget | Rerun the 75 reasoning items with `reasoning_effort=skip`. |
| Pruned GPT-OSS vocabulary is lossless | One non-Latin translation prompt, CLI default against `--vocab-out 0`. |
| `--format text` yields plain text | CPU test with a stub VLM returning a `<table>`; assert no tags in the output. |
| Stripping removes printed page codes | One PDF with page codes, default Markdown with `--json`; read `stripped_furniture`. |
| Which drafter the Qwen3.5-4B default uses | Read `stats` from one batch-1 call. |
| EmbeddingGemma-2 prompt asymmetry is intended | One retrieval subset, document prompt on against off, nDCG@10. |
| GenRM profile holds on M4 Pro | `decision-models verify --backend genrm --determinism`. |
| Qwen4 returns tool calls through the gateway | One non-stream OpenAI request with `tools`; expect `finish_reason` of `tool_calls`. |
| Which OCR checkpoint is active | `fast-ocr verify --json` on the target machine. |

Not covered: the Anthropic, Responses and Ollama adapters beyond default mapping, the Qwen3 and Qwen4 slot backends in detail, the PPLX internals, the Apple Vision text path, and the JSON receipts behind the Markdown tables.
