---
id: fs-kkvm
status: open
deps: []
links: [fs-4bh2, fs-j5us]
created: 2026-12-11T20:54:52Z
type: task
priority: 2
tags: [fast-gpt-oss, fast-shared, moe, metal, xort]
---
# Validate grouped XORT decode on the full packed GPT-OSS 120B checkpoint

Follow up on fs-4bh2 using real routing decisions from the full 128-expert uniform L12 XORT checkpoint. The open question is whether enough concurrent requests select the same experts to repay grouping overhead.

On a synthetic 128-expert layer, 32 selections hitting 4 distinct experts reduced layer time from 1.99 to 1.12 ms. At 16 distinct experts it fell from 1.94 to 1.57 ms. At 32 distinct experts it rose from 2.15 to 2.25 ms. All outputs matched bit-for-bit (`job-d0d3636305e0`). The production dispatch currently selects 20B only.

[20B results and synthetic 128-expert evidence](../scratch/a3_120b_gate1/m5_20b_decode_results.md).

## Acceptance Criteria

- Compare the existing and grouped decode paths on the same full packed 120B checkpoint and a machine that fits it. Use isolated model processes, identical prefill and sampling, and strict paired worker benchmarks.
- Measure distinct expert selections per layer on similar and unrelated prompts across batch sizes 2–8. Include batch size 1 as a control. Record per-step latency on fixed histories, end-to-end time, peak memory and swap delta.
- Compare complete logits on fixed histories, greedy token IDs, and individual scores and validity counts on the standard outcome suite. Check the deployed kernel variants for zero register spill and the runs for zero added swap.
- Record worker receipts and identify which batch sizes or workloads benefit or regress. Recommend whether to enable the path for 120B based on those results.

## Notes

**2026-12-14T05:26:52Z**

Pre-Gate-2 readiness update (HEAD 30cd2693):
- Both pre-Gate-2 blockers are now CLOSED: fs-beqe (git reconciled, daemons matched at fae052dd, M4 Pro SSD 102 GiB free) and fs-224y (30cd2693: real _vpack_ivf_metal + bias0_act1 spill-guard capture, ensure_row_contiguous=True on 48196f48 kernels, pure-CPU fs-4bh2 tests, dual-chip spill-guard PASS Apple9 575 / Apple10 602).
- Gate 1 (20B uniform-xort L=12 + EDEN beta=1.0) 100% PASSED on M5 (6.91 GiB, Cat-3 0.7778 +5.56 pp, Cat-4 0.9124 +5.06 pp, SessionSuffixTree 2.14x-2.17x exact parity, 32K q4_quarot learned-sink needle found in 27.42s at 9.455 GB peak, 0.0 MiB swap) and M4 Pro prefill (3.120s -> 1.822s paired, 100% first-token parity).
- Ready to launch 120B Gate-2 stream-pack on M4 Pro 48 GB via .venv/bin/gpt-oss pack --source mlx-community/gpt-oss-120b-mxfp4-bf16 --preset uniform-xort --xort-L 12 --n-alpha 1 --eden-beta 1.0 --embed-quant q8 --lm-head-quant q8 --attn-quant bf16 --stream-hf-shards --resume (no --allow-quantized-router).
