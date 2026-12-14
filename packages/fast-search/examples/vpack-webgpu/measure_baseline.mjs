// Dual-COOP Playwright Chrome baseline measurement for VPack + BGE Small WASM.
//
// Pass A (COOP/COEP OFF via --no-isolate): 1-thread bge.js cold/warm timings,
//   vpack.js scan p50/p95, wire bytes, Chrome CDP Performance.getMetrics, and
//   renderer RSS. Does NOT call performance.measureUserAgentSpecificMemory().
// Pass B (COOP/COEP ON, default --bge): multi-thread bge.js cold/warm timings,
//   vpack.js scan p50/p95, wire bytes, CDP Performance.getMetrics, renderer RSS,
//   and performance.measureUserAgentSpecificMemory() MB.
//
// Usage:
//   node packages/fast-search/examples/vpack-webgpu/measure_baseline.mjs <python> \
//     [--pack /path/to/bge.vpack] [--rows 4097] [--warmup 3] [--iters 20] [--out receipt.json]
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const serverScript = fileURLToPath(new URL("./serve.py", import.meta.url));

const WARM_QUERIES = [
  "How do mangroves protect coastal communities during storms?",
  "How do solar panels adjust for seasonal sun angles?",
  "Why does volcanic ash damage jet engines during flights?",
  "How do rain gardens reduce stormwater runoff in cities?",
  "What signals help migratory birds navigate across long distances?",
];

function parseArgs(argv) {
  const opts = { python: null, pack: null, out: null, rows: 4097, warmup: 3, iters: 20 };
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--pack") opts.pack = argv[++i];
    else if (arg === "--out") opts.out = argv[++i];
    else if (arg === "--rows") opts.rows = Number(argv[++i]);
    else if (arg === "--warmup") opts.warmup = Number(argv[++i]);
    else if (arg === "--iters") opts.iters = Number(argv[++i]);
    else if (arg.startsWith("-")) throw new Error(`Unknown flag: ${arg}`);
    else positional.push(arg);
  }
  opts.python = positional[0];
  assert.ok(opts.python, "Pass <python> path as first positional argument");
  assert.ok(Number.isInteger(opts.rows) && opts.rows >= 12, "--rows must be >= 12");
  assert.ok(Number.isInteger(opts.warmup) && opts.warmup >= 1, "--warmup must be >= 1");
  assert.ok(Number.isInteger(opts.iters) && opts.iters >= 5, "--iters must be >= 5");
  return opts;
}

function summarizeMs(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  const sum = sorted.reduce((acc, v) => acc + v, 0);
  const quantile = q => sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * q) - 1))];
  return {
    n: sorted.length,
    minMs: Number(sorted[0].toFixed(3)),
    p50Ms: Number(quantile(0.5).toFixed(3)),
    p95Ms: Number(quantile(0.95).toFixed(3)),
    meanMs: Number((sum / sorted.length).toFixed(3)),
    maxMs: Number(sorted[sorted.length - 1].toFixed(3)),
  };
}

function queryProcessRssKb(pids) {
  const unique = [...new Set(pids.filter(pid => Number.isInteger(pid) && pid > 0))];
  if (!unique.length) return new Map();
  const out = execFileSync("ps", ["-o", "pid=,rss=", "-p", unique.join(",")], { encoding: "utf8" });
  const map = new Map();
  for (const line of out.trim().split(/\r?\n/)) {
    const parts = line.trim().split(/\s+/);
    if (parts.length >= 2) {
      const pid = Number(parts[0]);
      const rssKb = Number(parts[1]);
      if (Number.isFinite(pid) && Number.isFinite(rssKb)) map.set(pid, rssKb);
    }
  }
  return map;
}

async function collectChromeRss(browser) {
  let processInfo = [];
  const browserCdp = await browser.newBrowserCDPSession();
  try {
    const res = await browserCdp.send("SystemInfo.getProcessInfo");
    processInfo = res.processInfo || [];
  } finally {
    await browserCdp.detach().catch(() => {});
  }
  const rssByPid = queryProcessRssKb(processInfo.map(p => p.id));
  const byType = {};
  let totalKb = 0;
  for (const proc of processInfo) {
    const kb = rssByPid.get(proc.id) || 0;
    totalKb += kb;
    byType[proc.type] = (byType[proc.type] || 0) + kb;
  }
  const rendererKb = byType.renderer || 0;
  const gpuKb = byType.GPU || byType.gpu || 0;
  const mb = kb => Number((kb / 1024).toFixed(2));
  return {
    rendererRssBytes: rendererKb * 1024,
    rendererRssMiB: mb(rendererKb),
    gpuRssMiB: mb(gpuKb),
    totalChromeRssMiB: mb(totalKb),
    processCount: processInfo.length,
    byTypeMiB: Object.fromEntries(Object.entries(byType).map(([k, v]) => [k, mb(v)])),
  };
}

function buildTempBgePack(python, dir, rows) {
  const packPath = path.join(dir, `bge_baseline_${rows}.vpack`);
  const script = `
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(${JSON.stringify(serverScript)}).resolve().parent))
from bge_assets import BGE_MODEL
from serve import SAMPLE_PASSAGES, write_vectors
from fast_bge_small.engine import FastBgeSmall

rows = int(${rows})
engine = FastBgeSmall(default_mode="cpu", enable_ane=False, warmup=False, cpu_threads=1)
try:
    real = engine.encode_texts(SAMPLE_PASSAGES, mode="cpu")
finally:
    engine.close()
real = np.asarray(real, dtype=np.float32)
if rows > len(real):
    rng = np.random.default_rng(42)
    extra = rng.standard_normal((rows - len(real), real.shape[1]), dtype=np.float32)
    extra /= np.linalg.norm(extra, axis=1, keepdims=True)
    vecs = np.vstack([real, extra])
else:
    vecs = real[:rows]
write_vectors(Path(${JSON.stringify(packPath)}), vecs, web_search=True, model=BGE_MODEL)
print(packPath := ${JSON.stringify(packPath)})
`;
  execFileSync(python, ["-c", script], { stdio: ["ignore", "pipe", "inherit"] });
  return packPath;
}

async function runPass({ python, packPath, isolate, warmup, iters, passName, isSamplePack }) {
  const args = [serverScript, "--port", "0", "--web-search", "--bge", "--pack", packPath];
  if (!isolate) args.push("--no-isolate");
  const server = spawn(python, args, { stdio: ["ignore", "pipe", "inherit"] });
  const lines = createInterface({ input: server.stdout });
  let browser;
  try {
    const { value } = await lines[Symbol.asyncIterator]().next();
    assert.match(value || "", /^VPack search ready at http:\/\/127\.0\.0\.1:/);
    const url = value.split(" ").pop();

    // Verify HTTP response headers on HEAD / before launching Chrome.
    const headResp = await fetch(url, { method: "HEAD" });
    assert.equal(headResp.status, 200);
    if (isolate) {
      assert.equal(headResp.headers.get("cross-origin-opener-policy"), "same-origin");
      assert.equal(headResp.headers.get("cross-origin-embedder-policy"), "require-corp");
    } else {
      assert.equal(headResp.headers.get("cross-origin-opener-policy"), null);
      assert.equal(headResp.headers.get("cross-origin-embedder-policy"), null);
    }
    assert.equal(headResp.headers.get("accept-ranges"), "bytes");
    assert.ok(headResp.headers.get("etag"), "Missing ETag header");
    assert.match(headResp.headers.get("access-control-expose-headers") || "", /Content-Range/);

    browser = await chromium.launch({
      channel: "chrome",
      args: ["--enable-gpu"],
    });
    const ctx2 = await browser.newContext();
    const page2 = await ctx2.newPage();
    const cdp2 = await ctx2.newCDPSession(page2);
    await cdp2.send("Network.enable");
    await cdp2.send("Performance.enable");

    const reqs = new Map();
    cdp2.on("Network.requestWillBeSent", ev => {
      reqs.set(ev.requestId, { url: ev.request.url, wireBytes: 0, payloadBytes: 0, status: null });
    });
    cdp2.on("Network.responseReceived", ev => {
      const rec = reqs.get(ev.requestId) || { url: ev.response.url, wireBytes: 0, payloadBytes: 0 };
      rec.status = ev.response.status;
      const cl = ev.response.headers["Content-Length"] ?? ev.response.headers["content-length"];
      if (cl !== undefined) rec.payloadBytes = Number(cl);
      reqs.set(ev.requestId, rec);
    });
    cdp2.on("Network.loadingFinished", ev => {
      const rec = reqs.get(ev.requestId);
      if (rec) rec.wireBytes = ev.encodedDataLength;
    });

    page2.on("pageerror", error => {
      console.error(`[${passName}] pageerror:`, error.message);
    });

    // Replace only the HTML document body with a clean empty shell while preserving exact HTTP
    // headers (COOP/COEP, Accept-Ranges, ETag, Access-Control-Expose-Headers) from serve.py so
    // cold-load and warm timings are measured deterministically without racing index.html boot.
    await page2.route(url, async route => {
      const resp = await route.fetch();
      const headers = { ...resp.headers() };
      delete headers["content-length"];
      const body = "<!doctype html><html><head><meta charset='utf-8'></head><body></body></html>";
      await route.fulfill({ status: resp.status(), headers, body });
    });

    await page2.goto(url, { waitUntil: "load" });
    const timing = await page2.evaluate(async ({ queries, warmupCount, iterCount, expectedIsolated }) => {
      if (window.crossOriginIsolated !== expectedIsolated) {
        throw new Error(`Expected crossOriginIsolated=${expectedIsolated}, got ${window.crossOriginIsolated}`);
      }

      const tVpack0 = performance.now();
      const { loadSearch } = await import("/vpack.js");
      let backendDetail = null;
      const { info, search } = await loadSearch({
        onBackend: (_, detail) => { backendDetail = detail || null; },
      });
      const vpackLoadMs = performance.now() - tVpack0;

      const tBge0 = performance.now();
      const { loadEmbedder } = await import("/bge.js");
      const embedQuery = await loadEmbedder(info.queryPrefix);
      const bgeColdLoadMs = performance.now() - tBge0;

      // Also inspect actual configured ORT thread count via transformers.js env.
      const { env } = await import("/runtime/transformers.js");
      const bgeNumThreads = env.backends.onnx.wasm.numThreads;

      const tFirst0 = performance.now();
      const firstVec = await embedQuery(queries[0]);
      const bgeFirstEncodeMs = performance.now() - tFirst0;

      const firstHits = await search(firstVec);
      const top1Row = firstHits[0]?.row ?? -1;
      const top1Score = firstHits[0]?.score ?? null;

      // Warmup
      for (let i = 0; i < warmupCount; i++) {
        const v = await embedQuery(queries[i % queries.length]);
        await search(v);
      }

      // Warm BGE query-encode samples
      const encodeSamples = [];
      const encodedVectors = [];
      for (let i = 0; i < iterCount; i++) {
        const q = queries[i % queries.length];
        const t0 = performance.now();
        const vec = await embedQuery(q);
        encodeSamples.push(performance.now() - t0);
        if (encodedVectors.length < queries.length) encodedVectors.push(vec);
      }

      // Warm vpack.js scan + Packed10 rerank samples
      const scanSamples = [];
      for (let i = 0; i < iterCount; i++) {
        const vec = encodedVectors[i % encodedVectors.length];
        const t0 = performance.now();
        await search(vec);
        scanSamples.push(performance.now() - t0);
      }

      // Warm end-to-end (encode + scan)
      const e2eSamples = [];
      for (let i = 0; i < iterCount; i++) {
        const q = queries[i % queries.length];
        const t0 = performance.now();
        const vec = await embedQuery(q);
        await search(vec);
        e2eSamples.push(performance.now() - t0);
      }

      return {
        crossOriginIsolated: window.crossOriginIsolated,
        hardwareConcurrency: navigator.hardwareConcurrency,
        bgeNumThreads,
        pack: {
          name: info.name,
          codec: info.codec,
          rows: info.rows,
          dimensions: info.dimensions,
          rerankDepth: info.depth ?? null,
          backend: info.backend,
          backendDetail,
          autoProbeScanMs: info.scanMs ?? null,
        },
        semanticCheck: {
          query: queries[0],
          top1Row,
          top1Score: top1Score !== null ? Number(top1Score.toFixed(6)) : null,
        },
        firstVecSample: firstVec.slice(0, 8),
        vpackLoadMs: Number(vpackLoadMs.toFixed(3)),
        bgeColdLoadMs: Number(bgeColdLoadMs.toFixed(3)),
        bgeFirstEncodeMs: Number(bgeFirstEncodeMs.toFixed(3)),
        bgeColdTotalMs: Number((bgeColdLoadMs + bgeFirstEncodeMs).toFixed(3)),
        encodeSamples,
        scanSamples,
        e2eSamples,
      };
    }, { queries: WARM_QUERIES, warmupCount: warmup, iterCount: iters, expectedIsolated: isolate });

    // Verify expected thread count & semantic top-1 hit
    if (!isolate) assert.equal(timing.bgeNumThreads, 1, "Pass A must run 1-thread WASM");
    else assert.ok(timing.bgeNumThreads >= 2, `Pass B expected multi-thread WASM, got ${timing.bgeNumThreads}`);
    if (isSamplePack) {
      assert.equal(timing.semanticCheck.top1Row, 0, "Expected mangrove passage (row 0) as top-1 hit");
    }

    // Collect CDP Performance.getMetrics & Chrome OS RSS at the exact same post-warm point in both passes.
    const { metrics } = await cdp2.send("Performance.getMetrics");
    const metricMap = Object.fromEntries(metrics.map(m => [m.name, m.value]));
    const rss = await collectChromeRss(browser);

    // Measure user-agent specific memory ONLY in Pass B (COOP/COEP isolated). Never call in Pass A.
    let uaMemory = null;
    if (isolate) {
      uaMemory = await page2.evaluate(async () => {
        if (typeof performance.measureUserAgentSpecificMemory !== "function") {
          throw new Error("performance.measureUserAgentSpecificMemory is unavailable in isolated context");
        }
        const raw = await performance.measureUserAgentSpecificMemory();
        return {
          bytes: raw.bytes,
          mb: Number((raw.bytes / (1024 * 1024)).toFixed(2)),
          decimalMB: Number((raw.bytes / 1e6).toFixed(2)),
          breakdown: raw.breakdown
            .filter(entry => entry.bytes > 0)
            .map(entry => ({
              bytes: entry.bytes,
              mb: Number((entry.bytes / (1024 * 1024)).toFixed(2)),
              types: entry.types,
            })),
        };
      });
    }

    // Wire bytes breakdown (HTTP/HTTPS requests only; excludes internal blob: worker URLs)
    let totalWireBytes = 0;
    let totalPayloadBytes = 0;
    const assets = [];
    for (const rec of reqs.values()) {
      if (!rec.url.startsWith("http://") && !rec.url.startsWith("https://")) continue;
      const pathname = new URL(rec.url).pathname;
      if (pathname === "/favicon.ico") continue;
      if (rec.wireBytes === 0 && rec.status === null) continue;
      totalWireBytes += rec.wireBytes;
      totalPayloadBytes += rec.wireBytes > 0 ? rec.payloadBytes : 0;
      assets.push({ path: pathname, status: rec.status, wireBytes: rec.wireBytes, payloadBytes: rec.payloadBytes });
    }
    assets.sort((a, b) => b.wireBytes - a.wireBytes);

    return {
      pass: passName,
      coopCoepIsolated: isolate,
      crossOriginIsolated: timing.crossOriginIsolated,
      hardwareConcurrency: timing.hardwareConcurrency,
      bgeNumThreads: timing.bgeNumThreads,
      pack: timing.pack,
      semanticCheck: timing.semanticCheck,
      firstVecSample: timing.firstVecSample,
      timings: {
        vpackLoadMs: timing.vpackLoadMs,
        bgeColdLoadMs: timing.bgeColdLoadMs,
        bgeFirstEncodeMs: timing.bgeFirstEncodeMs,
        bgeColdTotalMs: timing.bgeColdTotalMs,
        bgeWarmEncode: summarizeMs(timing.encodeSamples),
        vpackScan: summarizeMs(timing.scanSamples),
        endToEndWarm: summarizeMs(timing.e2eSamples),
      },
      wireTransfer: {
        totalWireBytes,
        totalWireMiB: Number((totalWireBytes / (1024 * 1024)).toFixed(3)),
        totalPayloadBytes,
        totalPayloadMiB: Number((totalPayloadBytes / (1024 * 1024)).toFixed(3)),
        requestCount: assets.length,
        assets,
      },
      cdpPerformanceMetrics: {
        JSHeapUsedSize: metricMap.JSHeapUsedSize ?? null,
        JSHeapUsedMiB: metricMap.JSHeapUsedSize != null ? Number((metricMap.JSHeapUsedSize / (1024 * 1024)).toFixed(2)) : null,
        JSHeapTotalSize: metricMap.JSHeapTotalSize ?? null,
        JSHeapTotalMiB: metricMap.JSHeapTotalSize != null ? Number((metricMap.JSHeapTotalSize / (1024 * 1024)).toFixed(2)) : null,
        Nodes: metricMap.Nodes ?? null,
        Documents: metricMap.Documents ?? null,
      },
      chromeProcessRss: rss,
      measureUserAgentSpecificMemory: isolate
        ? uaMemory
        : { skipped: true, reason: "COOP/COEP disabled (crossOriginIsolated=false)" },
    };
  } finally {
    await browser?.close();
    lines.close();
    if (server.exitCode === null && server.signalCode === null) {
      const done = once(server, "exit");
      server.kill("SIGINT");
      await done;
    }
  }
}

const opts = parseArgs(process.argv.slice(2));
let tmpDir = null;
try {
  let packPath = opts.pack;
  if (!packPath) {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), "vpack-baseline-"));
    packPath = buildTempBgePack(opts.python, tmpDir, opts.rows);
  }

  const isSamplePack = !opts.pack;
  const passA = await runPass({
    python: opts.python,
    packPath,
    isolate: false,
    warmup: opts.warmup,
    iters: opts.iters,
    passName: "pass_a_coop_off_1thread",
    isSamplePack,
  });
  const passB = await runPass({
    python: opts.python,
    packPath,
    isolate: true,
    warmup: opts.warmup,
    iters: opts.iters,
    passName: "pass_b_coop_on_multithread",
    isSamplePack,
  });

  // Verify Pass A (1-thread) and Pass B (multi-thread) produce matching BGE embeddings and top-1 hit.
  const maxVecDiff = passA.firstVecSample.reduce(
    (max, val, i) => Math.max(max, Math.abs(val - passB.firstVecSample[i])),
    0,
  );
  assert.ok(maxVecDiff <= 1e-4, `Pass A vs Pass B BGE embedding drift too large: ${maxVecDiff}`);
  assert.equal(
    passA.semanticCheck.top1Row,
    passB.semanticCheck.top1Row,
    "Pass A vs Pass B top-1 row mismatch",
  );

  const receipt = {
    schema: "vpack_webgpu_dual_coop_baseline.v1",
    timestampUtc: new Date().toISOString(),
    platform: `${process.platform}/${process.arch}`,
    cpuCores: os.cpus().length,
    nodeVersion: process.version,
    config: {
      rows: passA.pack.rows,
      dimensions: passA.pack.dimensions,
      warmupIters: opts.warmup,
      measuredIters: opts.iters,
    },
    crossPassParity: {
      bgeFirstVecMaxAbsDiff: Number(maxVecDiff.toExponential(3)),
      passATop1Row: passA.semanticCheck.top1Row,
      passBTop1Row: passB.semanticCheck.top1Row,
    },
    passA,
    passB,
  };

  if (opts.out) {
    await mkdir(path.dirname(opts.out), { recursive: true });
    await writeFile(opts.out, JSON.stringify(receipt, null, 2) + "\n", "utf8");
  }
  console.log(JSON.stringify(receipt, null, 2));
} finally {
  if (tmpDir) await rm(tmpDir, { recursive: true, force: true });
}
