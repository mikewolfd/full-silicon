# Workload scenarios and feature controls

Use a scenario to describe the requested result and, when useful, select feature settings for one command. A hundred-page report might produce a one-word answer, a two-page summary, or a hundred pages of Markdown. The same source calls for different work in each case.

Read the [evidence by scenario](WORKLOAD_ACCEPTANCE.md) for tested behavior and limits. Use the [qualification guide](WORKLOAD_QUALIFICATION.md) to compare a proposed change with the native settings. See the [workload-defaults review](reviews/workload-defaults/README.md) for the December 2026 gateway and default-setting audit.

## Scenario inventory

| Scenario ID | What the caller wants | What a correct result preserves or proves |
| --- | --- | --- |
| `question-answering` | Answer from general knowledge, quote a source, find a fact in a long document, or combine evidence across sources | Check the answer and its supporting evidence. “The document doesn’t say” can be correct. |
| `original-writing` | Produce a title, short reply, autocomplete suggestion, long memo, explanation, story, or new code file | Check the requested content, length, and quality. A short reply and a long piece have different latency requirements. |
| `verbatim-transcription` | Recover the printed or handwritten words and numbers in a PDF, scan, or screenshot | Compare the literal text, including identifiers, page codes, and omitted lines. Record whether embedded text or only pixels were available. |
| `layout-conversion` | Convert PDF to Markdown, a table to CSV, or HTML to text | Check words, reading order, headings, footnotes, and row-to-column relationships. Correct words in the wrong cells change the result. |
| `structured-extraction` | Extract fields into a record or fill a form | Check the schema and each value. Values can be copied, normalized, classified, calculated, or missing. |
| `template-completion` | Fill a standard notice, recurring report, or form letter | Check the fixed passages and each substituted value. A renderer can assemble known boilerplate. |
| `editing-revision` | Correct typos, redact names, update a clause, fill a gap, or modify existing code | Verify the requested changes and the surrounding material. Returning the entire file gives different copy opportunities from returning a patch. |
| `summarization-rewriting-translation` | Select quotations, condense a report, rewrite for a different audience, or translate | Check factual coverage, names, numbers, and meaning. The amount of verbatim reuse varies even on the same source. |
| `comparison-reconciliation` | Redline two versions, align entities, reconcile an invoice with a purchase order, or explain a discrepancy | Check what was matched, added, removed, or left unresolved, with evidence from each side. |
| `classification-search-ranking` | Assign a label, route a request, retrieve passages, or rank candidates | Check the label, relevant IDs, order, or abstention. A scorer or search engine can return the result directly. |
| `calculation-reasoning` | Compute a total, apply a rule, solve a problem, or explain a trend | Check the result against arithmetic, a rule, or a worked example. A short answer can require substantial work. |
| `visual-interpretation` | Identify a checked box, connect a label to a diagram, read a chart, or describe data in prose | Check the visual relationship, units, numerical values, and interpretation. A text transcript can lose the relationship. |
| `code-queries-tool-calls` | Write a function or query, choose a tool, and produce its arguments | Check syntax and behavior. Run tests, compare query results, or verify the chosen operation and arguments. |
| `verification-repair` | Judge an answer, verify a claim or extracted field, or repair a failing section | Check the verdict against evidence, then retest the repaired section and anything the edit could affect. |
| `multi-turn` | Ask follow-ups about one document, revise a draft across turns, or continue after a tool result | Check the current answer against the right conversation state and the newly available evidence. Account for tool waits. |

## What to record alongside the scenario

| Question | Why it changes the choice of feature |
| --- | --- |
| What text is available to copy, and how long are its consecutive matching spans? | Embedded text, an OCR transcript, a source passage, and an earlier answer supply different guesses. Columns, reordered fields, and small edits break up otherwise exact spans. |
| How much is determined in advance? | A template can supply a fixed paragraph. A grammar can constrain keys and punctuation. Evidence or computation supplies the field values. |
| How long are the input and output, and where does the time go? | Long input with short output emphasizes prompt processing. Short input with long output emphasizes generation. Long input and long output expose both. Short input and short output make fixed overhead visible. Include time for OCR, retrieval, and tools when the user waits for them. |
| What repeats across requests? | Fifty questions about one document can reuse its processed prefix. Fifty invoices sharing a schema can reuse its compiled grammar. Repeating a paragraph in an answer can supply draft tokens. Measure each separately. |

For example, an invoice returned as JSON can contain a schema-defined field name, a verbatim vendor name, a date normalized to `2026-04-03`, a computed balance, and a missing purchase-order number represented by `null`. One setting cannot verify all five. Measure completed, correct tasks per wall second at the actual batch size and sampling settings. For an interactive call, also measure time to the first usable output.

## Which settings change the result?

Choose the workload first. Keep the model weights fixed while comparing the following settings. The controls live at different stages, and each engine supports a different subset.

| Stage | What to vary | Where to decide | What could go wrong |
| --- | --- | --- | --- |
| Source selection | Full document, page filter, passage count, reranking, overlap | Application and retrieval index | An answer quotes the wrong page or omits a line needed for a total. Check supporting pages and missing answers. |
| Document reading | Embedded text, recognition backend, deskew, tables, header removal and cross-page reuse | OCR command or preset | A clean page loses a footnote, repeated header, column or leading zero. Compare the original and final page. |
| Generation | Output length, sampling, thinking and answer budgets, stopping, number of attempts | Request | A short answer gets cut off, or extra attempts change which result wins. Count all attempts. |
| Output constraints | Schema, tool definitions, JSON spacing, Markdown grammar | Caller supplies the schema and tools. Presets can choose spacing or Markdown grammar. | Valid syntax can hide wrong fields. Compare exact values, omissions and normalized values separately. |
| Reuse and drafting | Shared prompt prefix, session reuse, suffix matches, model-assisted drafts | Engine, session and Gemma preset | A repeated prompt differs from a fresh one, or reuse crosses a session boundary. Compare cold and repeated requests. |
| Execution | Device choice, attention cache compression, batch width, wait time and concurrency | Gemma preset for device and cache, server for batching | Quality changes with compression or a large batch delays the first answer. Record the actual execution path. |
| Verification | Arithmetic, citations, executable checks, judge, retry and abstention | Application and evaluation | A retry hides an initial failure or a judge misses omitted evidence. Retain every attempt and check the final result independently. |

Start with the variable that could change the answer. For a page-specific question, check the page ID before accepting an answer. For an invoice, compare the copied fields to the page and recompute the balance from the items. For writing, compare short and long output separately. For code and queries, distinguish the required syntax from the result of running them in isolation.

## Selecting and overriding features

`gemma4 generate` and `fast-ocr run` accept `--scenario NAME`. Selection is explicit. With no scenario they use their ordinary defaults. An explicit command-line switch takes precedence over the selected preset, regardless of where it appears. An empty entry records a scenario that inherits all native defaults. The four bundled entries below set options. [Bundled configuration](../packages/fast-shared/src/fast_shared/workload_scenarios.json)

| Scenario | Command | Bundled settings |
| --- | --- | --- |
| `original-writing` | `gemma4 generate` | Disable speculative decoding with `--no-speculative`. |
| `editing-revision` | `gemma4 generate` | Select `--speculative-mode=suffix` where supported. This can match ordinary CLI behavior. Reuse across turns requires the same live engine and session. |
| `verbatim-transcription` | `fast-ocr run` | Request text and keep running headers and footers. Check the original decode and page results for unreadable regions or table shapes that cannot be represented as plain rows. |
| `layout-conversion` | `fast-ocr run` | Select the usual Markdown output. For faithful output, check that retained titles are separate from body text. Accept a page-linked record of removed material only when the caller allows it. |

```sh
gemma4 generate --scenario original-writing 'Write one sentence about a lighthouse.'
gemma4 generate --scenario editing-revision --session-id revision-1 'Correct the typo in: The lamp is brigt.'
fast-ocr run report.pdf --scenario verbatim-transcription
fast-ocr run report.pdf --scenario layout-conversion --no-strip-headers-footers --table-mode=gfm --no-cross-page-suffix
```

### Inspect resolved options

Add `--show-settings` to see the settings after overrides without loading a model or reading the input. For example, these commands show how to override writing and page cleanup.

```sh
gemma4 generate --scenario original-writing --speculative --show-settings
fast-ocr run report.pdf --scenario layout-conversion --no-strip-headers-footers --show-settings
```

The preview lists the request. A value of `null` for Gemma drafting delegates the choice to the engine. With a selected scenario, `--json` adds the scenario name and requested settings. Gemma reports the observed settings on the individual generation result when available. A missing or null observation means the path did not report it. For bounded thinking, `drafting_by_pass` shows the separate thinking and answer decisions. For OCR, read `results[].backend_used`, `output_format`, `table_mode`, `complete`, `incomplete_reason` and `finish_reason` on each page. A trimmed loop can end with `stop` and still be incomplete. These can differ between pages. Do not infer a speed improvement from the selected flags.

For Gemma E2B, test greedy suffix lookup on one edit and compare it with drafting disabled. The same scenario on a different checkpoint, a sampled request or a batch may follow a different path. For Apple Vision and Ovis, check table cells as well as literal values. A photo of a ledger and its native PDF can follow different routes.

If a bounded thinking request enters the rolling answer pass, inspect `drafting_by_pass.answer` as well as `thinking`. A true overall value means at least one pass drafted. On single-pass requests, `kv_i8` records the resolved policy. Check `slot_kv_i8` for the allocated cache and `json_layout` for the grammar the decoder opened. Missing observations cannot confirm that a request took effect.

Use the [source and settings comparison](../tests/fixtures/workloads/README.md#compare-sources-fields-and-settings) to inspect original answers, supported fields, and the cases a setting gained or lost. See the [rollback procedure](WORKLOAD_ROLLBACK.md) before moving a gateway with saved jobs between versions.

### Local catalogs

Use `--scenario-config FILE` to read a catalog you control. The file replaces the bundled catalog for that invocation. A catalog can contain one scenario, and each scenario can configure either or both commands. Each list contains native switches or `--option=value` strings. Unknown scenarios, duplicate catalog keys, unsupported feature names and invalid option values for the selected command produce a CLI error. Catalogs cannot set input paths or supply prompts, credentials or tools. The HTTP server does not load client-supplied catalog files.

```json
{
  "layout-conversion": {
    "fast-ocr run": ["--format=markdown", "--strict-markdown-grammar", "--no-cross-page-suffix"]
  },
  "structured-extraction": {
    "gemma4 generate": ["--mode=gpu", "--no-kv-i8", "--whitespace-flexible"]
  },
  "editing-revision": {
    "gemma4 generate": ["--speculative", "--speculative-mode=suffix"]
  }
}
```

For example, `fast-ocr run report.pdf --scenario layout-conversion --scenario-config team.json --cross-page-suffix` keeps the file’s Markdown and table-grammar settings and enables cross-page lookup for this PDF.

| Command | Features configurable in a scenario |
| --- | --- |
| `gemma4 generate` | Set `--mode` to `auto`, `gpu`, or `hetero` for device selection. Use `--kv-i8` / `--no-kv-i8` for attention cache compression and `--compact-json` / `--whitespace-flexible` for a supplied schema. Use `--speculative` / `--no-speculative` for drafting and set `--speculative-mode` to `auto`, `suffix`, `mtp`, or `cascade`. |
| `fast-ocr run` | `--backend`, `--format`, `--table-mode`, `--deskew`, `--speculative`, and the positive or negative switches for `--strict-markdown-grammar`, `--cross-page-suffix`, and `--strip-headers-footers`. |

The example illustrates the available controls. To compare one change at a time, start with an empty list and add a single option. Run `gemma4 generate --scenario structured-extraction --scenario-config team.json --kv-i8 --show-settings` to inspect an override. Compact JSON constrains which tokens the model can generate. It can change values as well as formatting.

The caller still supplies the prompt, document, required schema, session ID, and sampling settings. A preset selects among shipped features subject to the engine’s model, hardware, and request checks. Gemma’s shipped single-request suffix path uses greedy decoding. The sampled Gemma prototype and Zaya’s diffusion verifier remain research results. [Gemma dispatch](../packages/fast-gemma4/src/fast_gemma4/engine.py) · [OCR pipeline](../packages/fast-ocr/src/fast_ocr/pipeline.py)
