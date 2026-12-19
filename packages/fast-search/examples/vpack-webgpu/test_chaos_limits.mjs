// Browser regression for fs-t8gw. Pass web-target wasm-bindgen output directories for vpack-wasm
// and vpack-enc-wasm. chaos_e2e.mjs must exit 1 with a readable report when a required memory
// sample is missing or a parity gate fails, and exit 0 on the same fixtures without faults, in
// Chromium (Pass B) and WebKit (Pass D). Gate logic, byte limits, parity and payload rules are also
// checked directly, and memory samples are read in both engines.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  WASM_MEM_PROBE_SRC, buildGateSummary, measureWasmPayload, readUaMemory, readWasmMemory,
  reportGateSummary, summarizeTabMemory, verifyTopRParity,
} from "./chaos_e2e.mjs";

const { chromium, webkit } = createRequire(import.meta.url)("playwright");
const [wasmDir, encWasmDir] = process.argv.slice(2);
if (!wasmDir || !encWasmDir) throw Error("Usage: node test_chaos_limits.mjs <vpack-wasm-dir> <vpack-enc-wasm-dir>");
const python = process.env.PYTHON || "python3";
const chromeOpts = process.env.CHROME_BIN ? { executablePath: process.env.CHROME_BIN } : { channel: "chrome" };
const harness = fileURLToPath(new URL("chaos_e2e.mjs", import.meta.url));
const sharedTests = fileURLToPath(new URL("../../../fast-shared/tests", import.meta.url));
const failures = [];
const check = (ok, detail) => { if (!ok) failures.push(detail); };
const MEM_GATE = "passB_mem_modeB_sample_tier1";

// 1. Gate rules without a browser.
const memGates = (ua, wasm) => {
  const summary = buildGateSummary({ passB: { crossOriginIsolated: true, modeBSampleTier1: summarizeTabMemory(ua, wasm) } });
  const lines = [];
  const exit = reportGateSummary(summary, line => lines.push(line));
  const g = summary.gates;
  return { exit, ua: g[MEM_GATE + "_ua_lt_80mb"].status, combined: g[MEM_GATE + "_combined_lt_80mb"].status, text: lines.join("\n") };
};
const ua = bytes => ({ status: "measured", bytes, decimalMB: Number((bytes / 1e6).toFixed(2)) });
const wasm = totalBytes => ({ status: "measured", modules: [], totalBytes, peakTotalBytes: totalBytes });
for (const bad of [undefined, null, Number.NaN, Infinity, -1, 1.5, "7"]) {
  const r = memGates(ua(1_000_000), bad === undefined ? { status: "measured", modules: [] } : wasm(bad));
  check(r.exit === 1 && r.combined === "missing" && /expected a nonnegative integer byte count/.test(r.text),
    `WASM totalBytes=${String(bad)} must gate as missing: ${r.text}`);
}
const badUa = memGates({ status: "measured", decimalMB: 1 }, wasm(0));
check(badUa.exit === 1 && badUa.ua === "missing" && badUa.combined === "missing", "UA reply without bytes must be missing");
check(memGates(ua(1_000_000), wasm(0)).exit === 0, "measured zero WASM bytes must pass");
for (const [bytes, want] of [[79_999_999, "passed"], [80_000_000, "failed"], [80_000_001, "failed"]]) {
  const only = memGates(ua(bytes), wasm(0));
  const split = memGates(ua(bytes - 40_000_000), wasm(40_000_000));
  check(only.ua === want && only.combined === want, `UA ${bytes} B: ${only.ua}/${only.combined}, want ${want}`);
  check(split.ua === "passed" && split.combined === want, `combined ${bytes} B: ${split.combined}, want ${want}`);
}
for (const width of [10, 384]) {
  const ref = Array.from({ length: width }, (_, i) => ({ row: i, score: i >= 3 && i <= 5 ? 0.5 : 1 - i / 1000 }));
  const edit = fn => { const h = ref.map(x => ({ ...x })); fn(h); return verifyTopRParity(ref, h); };
  check(edit(h => { [h[3], h[5]] = [h[5], h[3]]; }).pass, `width ${width}: tie permutation must pass`);
  check(!edit(h => { h[4] = { ...h[3] }; }).pass, `width ${width}: duplicate row must fail`);
  check(!edit(h => { h[4] = { row: 9999, score: 0.5 }; }).pass, `width ${width}: missing tied row must fail`);
  check(!edit(h => { [h[0], h[1]] = [h[1], h[0]]; }).pass, `width ${width}: untied swap must fail`);
}
const payloadDir = mkdtempSync(join(tmpdir(), "chaos-payload-"));
try {
  writeFileSync(join(payloadDir, "small.wasm"), Buffer.alloc(300_000));
  writeFileSync(join(payloadDir, "large.wasm"), randomBytes(250_000));
  const payload = measureWasmPayload(payloadDir);
  const g = buildGateSummary({ payload }).gates;
  check(g.payload_wasm_small_wasm_gzip_lt_200kb?.status === "passed", "compressible module should pass payload");
  check(g.payload_wasm_large_wasm_gzip_lt_200kb?.status === "failed", "incompressible 250 KB module should fail payload");
} finally {
  rmSync(payloadDir, { recursive: true, force: true });
}
for (const [fault, want] of [["topr-parity", /needs --pass B with --python and --wasm-dir/],
  ["wasm-mem-timeout", /needs --pass B with --wasm-dir and a Pass B fixture/]]) {
  const r = spawnSync(process.execPath, [harness, "--pass", "B", "--inject-fault", fault], { encoding: "utf8" });
  check(r.status === 1 && want.test(r.stderr), `${fault} without its fixtures must fail fast: ${r.stderr}`);
}

// 2. Memory samples in real browsers. A module that exports one 64 KiB WebAssembly.Memory page.
const ONE_PAGE_WASM = [0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 0, 1, 7, 10, 1, 6, 109, 101, 109, 111, 114, 121, 2, 0];
const pages = new Map([
  ["/", "<!doctype html><title>Memory samples</title>"],
  ["/probe.js", WASM_MEM_PROBE_SRC],
  ["/measured.js", `import "/probe.js";
WebAssembly.instantiate(new Uint8Array(${JSON.stringify(ONE_PAGE_WASM)})).then(r => { self.keep = r; postMessage(0); });`],
  ["/zero.js", `import "/probe.js";\npostMessage(0);`],
  ["/absent.js", "postMessage(0);"],
]);
const server = createServer((req, res) => {
  const body = pages.get(req.url);
  if (body === undefined) return res.writeHead(404).end();
  res.setHeader("Content-Type", req.url === "/" ? "text/html" : "text/javascript");
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
  res.end(body);
});
await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const origin = "http://127.0.0.1:" + server.address().port;

async function sampleWorker(browser, workerUrl, withUa) {
  const context = await browser.newContext();
  try {
    const page = await context.newPage();
    await page.goto(origin + "/");
    await page.evaluate(url => new Promise((resolve, reject) => {
      const w = new Worker(url, { type: "module" });
      w.onmessage = resolve;
      w.onerror = e => reject(Error(e.message || "worker failed"));
      window.keepWorker = w;
    }), workerUrl);
    const sample = await readWasmMemory(page, 500);
    return { wasm: sample, ua: withUa ? await readUaMemory(page) : null };
  } finally {
    await context.close();
  }
}

try {
  for (const [engine, launch] of [[chromium, chromeOpts], [webkit, {}]]) {
    const browser = await engine.launch(launch);
    const name = engine.name();
    try {
      const measured = await sampleWorker(browser, "/measured.js", true);
      const zero = await sampleWorker(browser, "/zero.js", false);
      const absent = await sampleWorker(browser, "/absent.js", false);
      console.log(name, browser.version(), JSON.stringify({
        measured: measured.wasm, zero: zero.wasm, absent: absent.wasm, ua: measured.ua?.status, uaBytes: measured.ua?.bytes,
      }));
      check(measured.wasm.status === "measured" && measured.wasm.totalBytes === 65536, `${name} one-page sample: ${JSON.stringify(measured.wasm)}`);
      check(zero.wasm.status === "measured" && zero.wasm.totalBytes === 0, `${name} measured zero: ${JSON.stringify(zero.wasm)}`);
      check(absent.wasm.status === "missing" && /did not answer/.test(absent.wasm.reason), `${name} absent probe: ${JSON.stringify(absent.wasm)}`);
      if (engine === chromium) {
        check(measured.ua.status === "measured" && measured.ua.bytes > 0, `chromium UA memory: ${JSON.stringify(measured.ua)}`);
        check(memGates(measured.ua, zero.wasm).exit === 0, "chromium measured-zero WASM sample should pass");
        const lost = memGates(measured.ua, absent.wasm);
        check(lost.exit === 1 && lost.ua === "passed" && /MISSING passB_mem_modeB_sample_tier1_combined_lt_80mb: .*did not answer/.test(lost.text),
          "absent WASM sample should fail as MISSING: " + lost.text);
      } else {
        check(measured.ua.status === "unsupported", `webkit UA memory should be unsupported: ${JSON.stringify(measured.ua)}`);
        const required = memGates(measured.ua, measured.wasm);
        check(required.exit === 1 && /MISSING passB_mem_modeB_sample_tier1_ua_lt_80mb: observed "unsupported: /.test(required.text),
          "unsupported UA memory must not pass a required limit: " + required.text);
      }
    } finally {
      await browser.close();
    }
  }
} finally {
  server.close();
}

// 3. The public CLI on one fixture: Chromium Pass B control and two faults, WebKit Pass D control.
// The bundle's golden results, the Tier-1 encoder and its parity oracle come from the Python
// reference implementations. Each query sits at a cluster centre whose ten documents lie at graded
// radii, so the top 10 has no near-ties, and the bundle uses the 4-bit codec: with the 2-bit
// default the browser and Python dense scores differ by about 3e-3, beyond the golden 0.002 limit.
// EVIDENCE_DIR keeps receipts, logs and the fixture.
const evidence = process.env.EVIDENCE_DIR;
const tmp = evidence ? join(evidence, "fixture") : mkdtempSync(join(tmpdir(), "chaos-limits-"));
try {
  mkdirSync(tmp, { recursive: true });
  execFileSync(python, ["-c", `
import json, sys
import numpy as np
from pathlib import Path
from fast_search.range_bundle import RangeBundleReader, pack_range_bundle
import fast_shared.web_query_export as wqe
sys.path.insert(0, sys.argv[2])
from test_web_query_export_cpu import _make_synthetic_weights, _make_vocab
out = Path(sys.argv[1])
rng = np.random.default_rng(8828)
centers = rng.normal(size=(52, 256)).astype(np.float32)
centers /= np.linalg.norm(centers, axis=1, keepdims=True)
noise = rng.normal(size=(520, 256)).astype(np.float32)
noise /= np.linalg.norm(noise, axis=1, keepdims=True)
radii = (0.08 * (1 + np.arange(520) % 10)).astype(np.float32)[:, None]
x = centers[np.arange(520) // 10] + radii * noise
x /= np.linalg.norm(x, axis=1, keepdims=True)
words = ["mangrove", "storm", "coastal", "harbor", "reef", "tide", "delta", "estuary"]
texts = [f"document {i} on {words[i % 8]} and {words[i * 3 % 8]} protection" for i in range(len(x))]
pack_range_bundle(x, texts, out / "bundle", nlist=8, kmeans_iters=4, max_workers=1, bundle_id="chaos-limits",
                  codec="osq_4b")
reader = RangeBundleReader(out / "bundle")
golden = []
for i in range(8):
    qn = rng.normal(size=256).astype(np.float32)
    qv = centers[(7 * i + 3) % len(centers)] + 0.01 * qn / np.linalg.norm(qn)
    qv = (qv / np.linalg.norm(qv)).astype(np.float32)
    text = f"{words[i]} {words[(i + 1) % 8]} protection"
    d_ids, d_sc, d_tel = reader.search_dense(qv, top_k=10)
    h = reader.search_hybrid(qv, text, top_k=10, dense_cand_k=100, sparse_cand_k=100)
    golden.append({
        "query_text": text, "query_vec_256d_unit": [float(v) for v in qv],
        "expected_dense_top10_ids": [int(v) for v in d_ids], "expected_dense_top10_scores": [float(v) for v in d_sc],
        "expected_hybrid_top10_ids": [int(v) for v in h.doc_ids], "expected_hybrid_top10_scores": [float(v) for v in h.scores],
        "expected_top3_snippets": list(h.texts[:3]),
        "nprobe_auto_dense": int(d_tel.nprobe_used), "nprobe_auto_hybrid": int(h.telemetry.nprobe_used),
    })
reader.close() if hasattr(reader, "close") else None
(out / "bundle" / "golden_queries.json").write_text(json.dumps({"queries": golden}))
vocab_size = 8192
weights = _make_synthetic_weights(vocab_size=vocab_size, emb_dim=256, hidden=384, ffn_dim=1536, num_layers=4,
    out_dim=256, max_pos=64, ffn_mode="gelu_4h", norm_type="layernorm", pos_type="learned",
    pool_mode="cls_mean_gated", head_type="residual_mlp", res_hidden=512, seed=20260410)
wqe.export_tier1_fsq1(weights, out / "tier1.fsq1", model_id="chaos-limits-4l-h384", num_layers=4, hidden_dim=384,
    embed_dim=256, vocab_size=vocab_size, num_heads=12, ffn_dim=1536, output_dim=256, emb_quant="int4_g64",
    body_quant="int8", head_quant="int8", rot_hadamard=True, pool_mode="cls_mean_gated", head_type="residual_mlp",
    res_hidden_dim=512, max_pos=64, max_seq_len=32, cls_token_id=2, sep_token_id=3, pad_token_id=0,
    unk_token_id=1, query_prefix="", wordpiece_vocab=_make_vocab(vocab_size))
enc = wqe.Fsq1QueryEncoder.open(out / "tier1.fsq1")
parity = []
for q in ["what is ebitda margin", "tax code 401 k", "naive cafe resume", "query code (a)",
          "How do mangroves protect coastal communities during storms?", "margin tax?", "b c - a", "   "]:
    emb = enc.encode_text(q)
    ids = enc.tokenize(q) if q.strip() else []
    parity.append({"query": q, "tokenIds": [int(t) for t in ids], "outputDim": int(emb.shape[0]),
                   "l2Norm": float(np.linalg.norm(emb)), "embeddingF32": [float(v) for v in emb]})
(out / "parity.json").write_text(json.dumps({"queries": parity}))
`, tmp, sharedTests]);
  const layout = [["vpack-core", "vpack_core", wasmDir, "vpack_wasm"], ["vpack-enc", "vpack_enc", encWasmDir, "vpack_enc_wasm"]];
  for (const [dir, stem, src, srcStem] of layout) {
    mkdirSync(join(tmp, "wasm", dir), { recursive: true });
    copyFileSync(join(src, srcStem + ".js"), join(tmp, "wasm", dir, stem + ".js"));
    copyFileSync(join(src, srcStem + "_bg.wasm"), join(tmp, "wasm", dir, stem + "_bg.wasm"));
  }

  const runChaos = (label, pass, fault, extra = []) => {
    const out = join(evidence || tmp, `chaos_${label}.json`);
    const args = [harness, "--pass", pass, "--python", python, "--bundle", join(tmp, "bundle"),
      "--wasm-dir", join(tmp, "wasm"), "--work-dir", tmp, "--out", out, ...extra];
    if (fault) args.push("--inject-fault", fault);
    const run = spawnSync(process.execPath, args, { encoding: "utf8", timeout: 900_000, maxBuffer: 64 << 20 });
    const log = `$ node ${args.slice(1).join(" ")}\nexit=${run.status} signal=${run.signal}\n${run.stdout}\n${run.stderr}`;
    if (evidence) writeFileSync(join(evidence, `chaos_${label}.log`), log);
    let receipt = null;
    try { receipt = JSON.parse(readFileSync(out, "utf8")); } catch { /* reported below */ }
    console.log(label, "exit", run.status, receipt?.gate_summary?.failedGates, receipt?.gate_summary?.advisoryMisses);
    return { status: run.status, stdout: run.stdout, summary: receipt?.gate_summary, receipt, log };
  };
  const payloadGates = gates => Object.keys(gates).filter(k => k.startsWith("payload_wasm_"));

  const control = runChaos("control", "B", null);
  const gates = control.summary?.gates ?? {};
  check(control.status === 0 && control.summary?.ok === true && /RESULT: PASS/.test(control.stdout),
    "Chromium control run should pass:\n" + control.log.slice(-4000));
  for (const k of [MEM_GATE + "_ua_lt_80mb", MEM_GATE + "_combined_lt_80mb"]) {
    check(gates[k]?.status === "passed" && Number.isSafeInteger(gates[k].observed?.bytes), `control ${k}: ${JSON.stringify(gates[k])}`);
  }
  check(control.receipt?.passB?.modeBSampleTier1?.wasmLinearMemory?.status === "measured", "control WASM sample not measured");
  for (const shader of ["pq4d_c16", "gw1b_fwht"]) {
    for (const suffix of ["readback_le_3088b", "vs_exact_js_fp32", "top10_vs_python_ref", "vs_wasm_cpu"]) {
      check(`passB_webgpu_topR_${shader}_${suffix}` in gates, `control lacks ${shader} ${suffix}`);
    }
    check(gates[`passB_webgpu_topR_${shader}_vs_wasm_cpu`]?.required === false, `${shader} WASM overlap should be advisory`);
    const fin = gates[`passB_wasm_cpu_${shader}_final_top10_vs_python_ref`];
    check(fin?.status === "passed" && fin.observed?.detail === "WASM CPU", `${shader} WASM final top-10: ${JSON.stringify(fin)}`);
  }
  check(payloadGates(gates).length === 2 && payloadGates(gates).every(k => gates[k].status === "passed"),
    "payload gates: " + JSON.stringify(payloadGates(gates).map(k => [k, gates[k]])));

  const timeout = runChaos("wasm_mem_timeout", "B", "wasm-mem-timeout");
  const lost = timeout.summary?.gates?.[MEM_GATE + "_combined_lt_80mb"];
  check(timeout.status === 1 && lost?.status === "missing" && /did not answer/.test(lost.observed?.wasm)
    && timeout.receipt?.config?.injectedFaults?.join() === "wasm-mem-timeout"
    && /MISSING passB_mem_modeB_sample_tier1_combined_lt_80mb/.test(timeout.stdout),
    "missing WASM sample should exit 1 with a MISSING line:\n" + timeout.log.slice(-4000));
  check(JSON.stringify(timeout.summary?.failedGates) === JSON.stringify([MEM_GATE + "_combined_lt_80mb"]),
    "only the combined memory gate should fail: " + JSON.stringify(timeout.summary?.failedGates));

  const parity = runChaos("topr_parity", "B", "topr-parity");
  const exact = ["pq4d_c16", "gw1b_fwht"].map(s => `passB_webgpu_topR_${s}_vs_exact_js_fp32`);
  check(parity.status === 1 && exact.every(k => parity.summary?.gates?.[k]?.status === "failed"
    && /^score diff \S+ > 0\.00002 at rank 0$/.test(parity.summary.gates[k].observed?.reason))
    && exact.every(k => parity.stdout.includes("FAILED " + k)),
    "parity fault should exit 1 with FAILED lines:\n" + parity.log.slice(-4000));
  check(JSON.stringify(parity.summary?.failedGates) === JSON.stringify(exact),
    "only the exact GPU gates should fail: " + JSON.stringify(parity.summary?.failedGates));

  const webkitRun = runChaos("webkit_pass_d", "D", null,
    ["--fsq1", join(tmp, "tier1.fsq1"), "--parity", join(tmp, "parity.json"), "--iters", "3", "--warmup", "1"]);
  const dGates = webkitRun.summary?.gates ?? {};
  check(webkitRun.status === 0 && webkitRun.summary?.ok === true && /RESULT: PASS/.test(webkitRun.stdout),
    "WebKit Pass D control should pass:\n" + webkitRun.log.slice(-4000));
  for (const k of ["passD_webkit_zero_wasm_compile_errors", "passD_webkit_tier1_parity_8of8",
    "passD_webkit_golden_20of20_zdict_bit_exact", "passD_webkit_zero_errors_head_multirange"]) {
    check(dGates[k]?.status === "passed", `WebKit ${k}: ${JSON.stringify(dGates[k])}`);
  }
  check(webkitRun.receipt?.passD?.tier1Parity?.zeroNormExactZero === true, "WebKit zero-norm parity not exercised");
} finally {
  if (!evidence) rmSync(tmp, { recursive: true, force: true });
}

assert.deepEqual(failures, []);
console.log("test_chaos_limits: all checks passed");
