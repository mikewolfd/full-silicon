# Which defaults should we use for each workload?

**Decision, 12 December 2026.** Keep scenarios optional. Let the caller specify what must survive, what can change, and how much output is needed. Let each engine choose eligible hardware optimizations. Fix the paths that lose information or fail a request before enabling more automatic features.

For the tested chat gateway, start with **Gemma 4 E2B** for ordinary answers and constrained records. **Qwen3.5 4B** remains a useful direct-engine baseline. Its cold gateway failed on this machine. For faithful Markdown, explicitly retain headers and footers. For literal transcription, check the selected backend and preserve the source alongside the result.

[All 15 scenarios and their acceptance checks](primary.md#what-to-do-for-each-request) · [15 × 28 model and route matrix](scenario-model-matrix.csv) · [Current configuration](../../WORKLOAD_SCENARIOS.md)

The matrix groups variants that serve the same role. **D** is a first choice for that part of the task, **E** an explicit alternative, **A** a supporting step, **P** needs testing, **R** research only, and `-` no proposed role. Apply the interface limits below before using a choice. The matrix describes recommendations. Only four [bundled entries](../../../packages/fast-shared/src/fast_shared/workload_scenarios.json) set flags, on `gemma4 generate` and `fast-ocr run`.

## What the controls should mean

Keep explicit flags ahead of presets and presets ahead of engine defaults. For optional optimizations, offer automatic, on and off where supported. If an engine cannot honor a required output format, return a clear error or use a verified fallback. Report which model, settings and fallback actually ran.

| Caller’s goal | Recommended choice | What to verify |
| --- | --- | --- |
| Short answer or original prose | Set the answer limit separately from input length. For a long source and short answer, retrieve evidence or reuse the processed document. For a long answer, budget for every requested section. | Check the first usable answer, completeness and correct abstention. Copy a requested quote directly from its source span. |
| Exact words, new layout | Preserve page content. Make cleanup, dehyphenation and corrections explicit. Keep the original page or transcript available. | Compare literal identifiers, footnotes and words after allowed spacing changes, then check reading order and cell relationships. |
| Structured data | Constrain the shape. Mark each field as copied, normalized, inferred, calculated or missing. Use code for arithmetic and fixed template text. | Check `"0007"` as a string, a converted date against its source, the sum independently and an absent value as `null` where allowed. Flag conflicting evidence. |
| Editing or repeated turns | Use suffix lookup to propose repeated text for a full rewrite. Check a patch by applying it. Reuse cached input only for an identical prefix in the correct session. | Compare protected spans, interleave sessions and repeat after eviction. |
| Reasoning, tools and verification | Request a reasoning budget explicitly. Reserve room for the final answer. Validate any proposed operation and arguments before execution. | Test the result against a rule, evidence or an executable fixture. Record invalid, missing and uncertain outcomes separately. |

## What worked on the actual gateway

One M4 Pro with 48 GB ran the four [catalog entries](../../../packages/fast-shared/src/fast_shared/gateway.py#L113) in separate processes. Each got the same instruction to reply `BANANA`, first as plain text and then with a conflicting JSON schema allowing only `{"code":"ok"}` or `{"code":"blue"}`. We repeated both with streaming on, at temperature zero and 32 output tokens. A pass required the requested answer or a complete, valid object.

| Default model | Plain | JSON | Plain stream | JSON stream | Decision |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 E2B | Pass | `ok` | Pass | `ok` | Start here for this interface. |
| Qwen3.5 4B OptiQ | HTTP 500 | HTTP 500 | HTTP 500 | HTTP 500 | Test initialization before enabling. |
| Qwen4 35B-A3B oQ4e | HTTP 500 | HTTP 500 | HTTP 500 | HTTP 500 | Resolve initialization and streaming separately. |
| GPT-OSS 20B | Pass | `blue` | Pass | `blue` | Set reasoning explicitly. Plain replies differed in visible reasoning. |

A fifth plain request with drafting disabled left both Qwen failures unchanged. A schema allowing **only one** answer masked failures because the grammar could supply the whole answer. Keep at least two choices in regression tests. These checks establish behavior on one prompt. They cannot rank model quality.

### Where the independent reviews needed qualification

**Qwen startup.** Both engines reported a missing MLX execution stream on the request thread. The first direct generation on a new thread reproduced the error. In fresh processes, generating on the loading thread first let both engines answer plain and constrained requests on either thread. Changing just [Qwen3’s factory setting](../../../packages/fast-shared/src/fast_shared/gateway.py#L231) to [`warmup=True`](../../../packages/fast-qwen3/src/fast_qwen3/engine.py#L684) passed all five gateway requests. Retest startup cost, repeated cold launches and eviction before adopting it.

**Qwen streaming.** Both reviews found missing schema enforcement in the shared [Qwen3](../../../packages/fast-shared/src/fast_shared/rolling_server.py#L1805) and [Qwen4](../../../packages/fast-shared/src/fast_shared/rolling_server.py#L2058) streaming implementations. Only the simulated engines returned invalid text with HTTP 200. The real 4B model [doesn’t qualify for that path](../../../packages/fast-shared/src/fast_shared/rolling_server.py#L3221). After warmup it returned a [completed batch answer in one chunk](../../../packages/fast-shared/src/fast_shared/idle_evict.py#L2242), including valid JSON.

Qwen4 did qualify. After successful direct generation its streaming adapter sent 8,192 values to a layer expecting 2,048. Compare the [adapter](../../../packages/fast-shared/src/fast_shared/rolling_server.py#L2123) with the [normal mixing step](../../../packages/fast-qwen4/src/fast_qwen4/model.py#L3254). Require valid output or explicit rejection on each supported path.

**Document fidelity.** Fable correctly flagged the text preset. Automatic routing chose OvisOCR3 x4v for a ruled ledger. `verbatim-transcription` returned HTML under `format=text`. Markdown kept `0007`, `0012` and `0100` in the correct rows. Apple Vision returned plain lines by column. The [Ovis prompt](../../../packages/fast-ocr/src/fast_ocr/ovis_engine.py#L131) asks for markup and [some repairs](../../../packages/fast-ocr/src/fast_ocr/ovis_engine.py#L4740) depend on Markdown. Provide a plain-text renderer or report the limitation. Keep the raw output and disclose numeric changes. Switching every transcript to Markdown would still permit changes to the source.

On three native PDF pages, ordinary Markdown moved all three running titles out of visible text into metadata. This override kept all three. Use it for faithful conversion today and still check reflow and hyphens.

```sh
fast-ocr run report.pdf --scenario layout-conversion --no-strip-headers-footers --json
```

## Other defaults worth changing or retaining

- **Gemma and Qwen drafting.** On one correction, Gemma’s ordinary CLI and editing preset both used suffix lookup. The writing preset disabled drafting. The gateway constructor found a learned assistant. All returned the same sentence. Direct Qwen3.5 accepted eight of eight proposed tokens. Show the effective method and reason for fallback. A fresh CLI invocation loses in-memory history. Keep sampled drafting and Zaya diffusion (`scratch/steal_zaya15/RESULTS.md`, local study) experimental. Zaya changed a greedy answer twice.
- **GPT-OSS.** Align [batch reasoning](../../../packages/fast-gpt-oss/src/fast_gpt_oss/engine.py#L158) and [stream reasoning](../../../packages/fast-shared/src/fast_shared/rolling_server.py#L2805). Use `--reasoning-effort skip` for short direct replies when appropriate. Contrary to the addendum, the [CLI](../../../packages/fast-gpt-oss/src/fast_gpt_oss/cli.py#L620) accepts both `--suffix-speculative` and `--no-suffix-speculative`. The [schema loop](../../../packages/fast-gpt-oss/src/fast_gpt_oss/engine.py#L2690) can receive the lookup tree. Test `--vocab-out 0` for multilingual parity with Python.
- **Tools and options.** The [shared chat route](../../../packages/fast-shared/src/fast_shared/server.py#L2541) put tool definitions into system text. [Direct Qwen4](../../../packages/fast-qwen4/src/fast_qwen4/engine.py#L2861) accepts native tools and rejects combining them with a schema. No tool ran. A warmed Qwen3 request ignored `stop=["NANA"]`. Reject unsupported options or report which took effect, including `top_k` and `repetition_penalty`.
- **Retrieval.** Pin the query and document prefix recipes and vector basis with the index. The gateway returned unit vectors of 384 dimensions for BGE, 768 for EmbeddingGemma-2 and 1,024 for PPLX. PPLX’s Python encoder adds a document prefix by default. HTTP omits it. On the same sentence, the two resulting vectors had cosine similarity 0.604. Check [truncation](../../../packages/fast-pplx/src/fast_pplx/tokenizer.py#L162) and late-section recall before enabling contextual windows.
- **Scoring.** Require a task choice in new presets. Use Laya for labels, fitted GenRM for grounding and Skywork for preference. Keep Kev explicit for experiments even though the generic command defaults to Kev-0.8B. [GenRM’s formatter](../../../packages/fast-decision-models/src/fast_decision_models/genrm.py#L387) kept the ends and dropped the only middle marker from a passage just over 12,000 characters long. Check evidence coverage before trusting a verdict.

## Order of work and evidence

1. Retest Qwen startup, two simultaneous incompatible schemas, cancellation and length limits. Compare plain, streamed and direct results after reload.
2. Preserve page content and test plain rendering on scans, native text, merged cells and changed amounts. Report requested and effective settings across interfaces.
3. Compare only qualifying options on short and long inputs crossed with short and long outputs. Use [paired runs](../../../scripts/benchmark_outcomes.py) to measure correct tasks per second, first usable output, memory and swap. Keep hardware policies unchanged until those comparisons support a change.

The [primary review](primary.md) and independent Claude Fable 5.2 review at `xhigh` ([report](fable-xhigh.md), [follow-up](fable-addendum.md)) used the same 888-file snapshot at `9c7904795d40` plus local changes. The primary findings were frozen before comparison. This page resolves disagreements. The [CPU checks](checks.json) and [22 follow-up groups](live-checks.json) include methods, outputs and failures. Hardware checks ran through `fast-worker` at `958b6d52c25b` plus local changes. Seven snapshot files differed in shared retrieval, packing, bridge code, tests and documentation. Reviewed public dispatch and default files matched. Decision-model quality relies on earlier cited runs. This review changed no runtime defaults and makes no speed claim.
