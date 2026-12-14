# Addendum: gaps closed in the default-options review

Same frozen snapshot, read-only, nothing executed. Tags: **[S]** read from code, **[M]** repository receipt, **[P]** proposal.

## The new finding that changes priorities

**Streamed structured requests on Qwen3 and Qwen4 are decoded without the schema [S].**

- Both slot backends build the request with no grammar or matcher, and their token consumers check only stop tokens and length (`Qwen3RollingSlotBackend.prepare_request` and `_consume_token`, `packages/fast-shared/src/fast_shared/rolling_server.py:1777-1835`; `Qwen4RollingSlotBackend`, `:2030-2088`).
- In that file `json_schema` is read only by the Gemma and GPT-OSS backends (`:666`, `:2801`).
- No guard reroutes these requests. `handle_chat_completion` streams directly for text, and the worker always uses the rolling dispatcher when one exists (`packages/fast-shared/src/fast_shared/server.py:3195-3232`, `packages/fast-shared/src/fast_shared/idle_evict.py:2193-2203`).

So `response_format` with `stream: true` on `qwen3` or `qwen4` returns free text. The measured Qwen3.5-4B result (50/50 valid, 0.9024) applies to the non-stream path only.

Plain tasks on these backends are per-step argmax or NumPy sampling, with no drafting, bounded thinking or answer parsing. Two further differences from direct calls:

- **Qwen3 recurrent state:** streams default to `int8_ef4` whenever the slot count is 4 or more, which is the default GDN slot policy (`rolling_server.py:1671`).
- **Tools:** `_encode_messages_for_rolling` tries `encode_prompts` first and does not pass `tools` (`:1533-1545`). I did not confirm whether the Qwen4 engine exposes `encode_prompts`, so whether Qwen4 streams lose tools is open.

This belongs first in the priority list, alongside the GPT-OSS reasoning mismatch.

Smallest check, CPU only: call `prepare_request` on each backend with a mock engine and a `json_schema` option, and assert the prepared request carries a matcher.

## GPT-OSS drafting

Marked "not traced" before; now traced [S].

- **What exists:** batch-1 greedy suffix lookup, at most three draft tokens, no neural drafter (`packages/fast-gpt-oss/src/fast_gpt_oss/engine.py:236`, `_can_use_suffix_spec` at `:2159-2182`).
- **Default:** off for the catalog 20B model. It auto-enables only for checkpoints with at least 25 GiB of weights or the trellis-packed format (`:233`, `:589`, `:599-603`).
- **Opt-in:** `speculative: true` on a non-stream request, or `suffix_speculative=True` at construction. `gpt-oss generate` has no flag for it.
- **Scope:** the code describes the path as unconstrained decode (`:2220`). I did not confirm it is skipped under a schema.

Decision: keep off. It is the only chat family whose lookup is opt-in, so repeat-heavy GPT-OSS edits get no drafting unless requested.

## PPLX windows

- **Contextual windows are opt-in and exist only on `fast-pplx parquet`** [S]. `--context-tokens` is unset by default, with 256-token chunks, zero chunk overlap, and an automatic 128-token repeated header once the window is 512 or more (`packages/fast-pplx/src/fast_pplx/cli.py:850-883`).
- **Python:** `encode_contextual_chunks` takes caller-supplied chunks and treats each document as one window up to 32,768 tokens (`packages/fast-pplx/src/fast_pplx/engine.py:1798-1828`).
- **Gateway:** `/v1/embeddings` has no contextual route; each input is one independent vector.
- **Truncation:** query and document encoders cut at the limit silently (`packages/fast-pplx/src/fast_pplx/tokenizer.py:137-149`). Truncation inside a contextual window was not traced.

Decision: explicit opt-in for long documents; probe whether the gateway should expose windows at all.

## OCR format handling

**Apple Vision [S].** Text format returns detected lines joined by newlines. Markdown is synthesized from line geometry and validated with HTML tables disallowed (`packages/fast-ocr/src/fast_ocr/apple_vision.py:1390-1424`). Vision pages are therefore real plain text under `--format text`.

**Ovis [S].** Non-Markdown formats skip more than cleanup. The single-page path also drops:

- compact-table upscaling (`packages/fast-ocr/src/fast_ocr/ovis_engine.py:364-372`),
- adaptive resolution (`:2191-2199`),
- truncated-amount recovery against Vision lines (`:3454-3461`),
- split-table repair (`:3494-3503`).

The batch path carries the same Markdown-only gates (`:4740-5057`); I did not read each one.

The `verbatim-transcription` preset therefore turns off the numeric recovery passes on exactly the pages where numbers are at risk.

[P] Until a real text renderer exists, define the preset as `--format=markdown --no-strip-headers-footers`. This is unmeasured.

## Zaya status

Research only, and closed.

- **Not in the product [S].** No source file under `packages/*/src` mentions Zaya or a diffusion decoder. The work lives in `scratch/steal_zaya15/` and ran on an external pinned runtime.
- **Base M5 experiment (`fs-sken`) closed at Stage 0 [M].** The drafted path changed a greedy answer reproducibly: at token 6 with a forced fresh canvas, and at token 134 under the default adaptive policy. That failed the preregistered exactness gate. No speed or quality comparison was run (`scratch/steal_zaya15/zaya_m5/REPORT.md`).
- **Sampled Gemma lookup (`fs-eytr`) is recorded as `KILL` [M].** Fresh prose at temperature 0.6 ran 0.970× against a 0.98 floor, on M4 Pro with three prose cases (`scratch/steal_zaya15/gemma_sampled/receipt.json`). The shipped gate still refuses drafting above temperature zero.
- **Missing from the snapshot:** the two ticket files the reports link to under `.tickets/`.

## Corrections to the first report

| First report said | Correction |
| --- | --- |
| Streaming issues were limited to GPT-OSS reasoning and Gemma KV precision | Qwen3 and Qwen4 streams also drop the schema; this is the larger defect. |
| "`embed` and `/v1/embeddings` add no prefix" | Too broad. `FastPplx.encode_texts` adds the document prefix by default for non-query input (`fast_pplx/engine.py:1925-1929`), while the HTTP route passes `add_document_prefix=False` (`server.py:753-771`). PPLX document vectors from Python and from HTTP are not interchangeable. |
| `--format text` returns "raw model Markdown" on VLM pages | True but understated: it also disables the repair passes listed above. |
| The 0.970× prose figure supports `--no-speculative` for original writing | It comes from the killed sampled prototype. Greedy fresh prose with shipped lookup remains unmeasured, apart from 2 of 35 tokens accepted. |
| GPT-OSS drafting "not traced" | Off by default for the 20B model; opt-in only. |

## Revised top priorities

1. Carry the schema into the Qwen3 and Qwen4 slot backends, or reject streamed schema requests with an error.
2. Make GPT-OSS reasoning agree between streamed and non-streamed requests.
3. Redefine `verbatim-transcription` so it does not disable numeric recovery.

The remaining priorities from the first report stand in their original order.

Still open: Qwen4 tool handling on streams, GPT-OSS lookup under a schema, PPLX contextual truncation, and the per-site Ovis batch gates.
