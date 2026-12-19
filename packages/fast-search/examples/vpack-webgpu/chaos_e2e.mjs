#!/usr/bin/env node
/**
 * Wave 3B Real-Browser E2E & Chaos Verification Suite (`chaos_e2e.mjs`).
 *
 * Exercises `vpack.js`, `search_worker.js`, `range_client.js`, `opfs_cache.js`,
 * `container.js`, `topk_pq4d.wgsl`, `topk_scan.wgsl`, `vpack-core.wasm`, and
 * lazy `vpack-enc.wasm` across four real-browser passes (no mocks of WASM,
 * WebGPU, OPFS, or WHATWG `DecompressionStream`):
 *
 *   - Pass A: Playwright Chromium (COOP/COEP OFF) — Tier-1 parity & speed
 *             (S=16, S=32, Wave 1B mangrove query, B in {1,2,4,8,16}, 4x CPU
 *             throttle), Mode A 50K offline paired ABBA vs scalar JS, Mode B
 *             sample golden 20/20 + 1.49M scale Mock CDN (wifi50, CDP cross-
 *             check, lte15, B in {1,2,4,8,16}), warm OPFS reload, CDP heap/RSS.
 *   - Pass B: Playwright Chromium (COOP/COEP ON) — crossOriginIsolated=true,
 *             `performance.measureUserAgentSpecificMemory()` (< 80 MB decimal)
 *             on Mode B + Tier-1 and Mode A + Tier-1, total wire bytes vs Wave
 *             1B baseline, and Top-R (R=384) WebGPU shader readback (<= 3,088 B)
 *             + parity vs `vpack-core.wasm` CPU.
 *   - Pass C: Playwright Chromium (Adversarial Fault & Sentinel Chaos) — OPFS
 *             denied (`SecurityError` inside Worker -> `ram_fallback`), live
 *             ETag rotation (`POST /__chaos/rotate-etag` -> `If-Range` 200
 *             auto-invalidation + explicit manifest refresh), `> 32 MiB` shard
 *             churn pin-floor protection, forced `GPUBuffer.prototype.mapAsync`
 *             crash failover, and empty/OOV/zero-vec/zero-norm/FSSP0002/NaN/
 *             Infinity/topK=0 sentinels.
 *   - Pass D: Playwright WebKit (Safari engine gate) — `vpack-core.wasm` +
 *             lazy `vpack-enc.wasm` (zero `WebAssembly.CompileError`), 8/8
 *             Tier-1 parity & speed, zero-WASM `FSTX0001 v2` `zdict_32k`
 *             `DecompressionStream("deflate-raw")` 20/20 bit-exact, Mode B
 *             2-RTT hybrid 20/20 + cross-engine parity vs Chromium, wifi50
 *             1.49M latency, and 0 console/page errors.
 *
 * All asset paths are passed explicitly via CLI flags (zero hardcoded paths).
 */

import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import crypto from "node:crypto";
import { once } from "node:events";
import fs from "node:fs";
import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import http from "node:http";
import http2 from "node:http2";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";

const require = createRequire(import.meta.url);
const ASSETS_DIR = path.dirname(fileURLToPath(import.meta.url));
const SERVE_PY = path.join(ASSETS_DIR, "serve.py");

const BATCH_SIZES = [1, 2, 4, 8, 16];
const WAVE1B_QUERY = "How do mangroves protect coastal communities during storms?";
const NEVER_BR_SUFFIXES = [".clusters.bin", ".postings.bin", ".frames.bin"];
const STATIC_APP_FILES = [
  ["index.html", "text/html; charset=utf-8"],
  ["vpack.js", "text/javascript; charset=utf-8"],
  ["container.js", "text/javascript; charset=utf-8"],
  ["opfs_cache.js", "text/javascript; charset=utf-8"],
  ["range_client.js", "text/javascript; charset=utf-8"],
  ["search_worker.js", "text/javascript; charset=utf-8"],
  ["scan.wgsl", "text/plain; charset=utf-8"],
  ["pq4d.wgsl", "text/plain; charset=utf-8"],
  ["topk_scan.wgsl", "text/plain; charset=utf-8"],
  ["topk_pq4d.wgsl", "text/plain; charset=utf-8"],
];

const MIME_BY_EXT = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".wgsl": "text/plain; charset=utf-8",
  ".bin": "application/octet-stream",
  ".vpack": "application/octet-stream",
  ".fsq1": "application/octet-stream",
  ".fslut": "application/octet-stream",
  ".f32": "application/octet-stream",
};

const NETWORK_PROFILES = {
  unthrottled: { name: "unthrottled", rttMs: 0, bytesPerSec: 0 },
  wifi50: { name: "wifi50", rttMs: 30, bytesPerSec: 6_250_000 }, // 50 Mbps decimal
  lte15: { name: "lte15", rttMs: 60, bytesPerSec: 1_875_000 }, // 15 Mbps decimal
};

const DEFAULT_BLANK_HTML = "<!doctype html><html><head><meta charset='utf-8'></head><body></body></html>";
const CHUNK_PACE_BYTES = 64 * 1024;
const ONE_MIB = 1024 * 1024;
const MAX_GPU_READBACK_BYTES = 3088;

// ---------------------------------------------------------------------------
// CLI Parsing
// ---------------------------------------------------------------------------

function printUsage() {
  console.log(`Usage: node chaos_e2e.mjs [python] [options]

Required flags (for full 4-pass run):
  --python <path>             Python 3.12+ executable with fast_search importable
  --bundle <dir>              Wave 2B sample_range_bundle directory
  --wasm-dir <dir>            Directory containing vpack-core/ and vpack-enc/
  --fsq1 <path>               Tier-1 .fsq1 encoder file
  --parity <path>             Tier-1 parity oracle JSON (champion_fsq1_parity.json)

Optional fixture flags:
  --scale-bundle <dir>        1.00M/1.49M scale mock bundle directory (ring-mapped)
  --lut <path>                Optional Tier-0 .fslut file (tests .br whole-file serving)
  --mode-a-vpack <path>       50K x 256D osq_4b .vpack v3 (include_rerank_fp16=False)
  --mode-a-stream-vpack <p>   Optional streaming-ordered osq_4b .vpack (Case 1 check)
  --mode-a-queries <path>     Optional raw float32 [64, 256] query vectors
  --mode-a-ref <path>         Optional JSON top-10 FP32 reference for --mode-a-vpack
  --mode-a-sparse <path>      Optional offline FSBM0002/FSSP0002 sparse container
  --bench-pq4d <path>         Optional bench_pq4d_c16_20000x256.vpack
  --bench-gw1b <path>         Optional bench_gw1b_fwht_20000x256.vpack
  --bench-queries <path>      Optional dense_queries_64x256.f32
  --bench-refs <path>         Optional JSON top-10 reference for --bench-pq4d/--bench-gw1b
  --golden-zero-norm <path>   Optional golden zero_norm.vpack
  --golden-vpack-ref <path>   Optional golden_vpack_v3 expected_query_scores.json
  --golden-fssp2 <path>       Optional golden_sparse fssp0002_offline.bin
  --golden-sparse-ref <path>  Optional golden_sparse expected_outputs.json
  --baseline-receipt <path>   Optional Wave 1B receipt_1b_browser_baseline.json

Execution flags:
  --pass <spec>               all (default) or comma list of A,B,C,D
  --out <path>                Write structured JSON receipt to this path
  --work-dir <dir>            Scratch directory for ephemeral copies/certs/OPFS
  --warmup <n>                Warmup iterations (default: 3)
  --iters <n>                 Measured warm iterations (default: 20)
  --http1                     Force plain HTTP/1.1 loopback instead of HTTP/2 TLS
  --inject-fault <list>       Self-test only: wasm-mem-timeout (memory probe never answers)
                              and/or topr-parity (offsets one GPU top-R score)
  --help                      Show this help and exit

Exit status is 1 when any required gate fails or lacks its measurement, or when no
gate ran. Approximate checks are reported as ADVISORY and do not change the status.
With --wasm-dir, every .wasm module must stay under 200,000 B after gzip -9.
`);
}

const INJECTABLE_FAULTS = new Set(["wasm-mem-timeout", "topr-parity"]);

function parseArgs(argv) {
  const opts = {
    python: null,
    bundle: null,
    scaleBundle: null,
    wasmDir: null,
    fsq1: null,
    lut: null,
    parity: null,
    modeAVpack: null,
    modeAStreamVpack: null,
    modeAQueries: null,
    modeARef: null,
    modeASparse: null,
    benchPq4d: null,
    benchGw1b: null,
    benchQueries: null,
    benchRefs: null,
    goldenZeroNorm: null,
    goldenVpackRef: null,
    goldenFssp2: null,
    goldenSparseRef: null,
    baselineReceipt: null,
    out: null,
    workDir: null,
    pass: "all",
    warmup: 3,
    iters: 20,
    http1: false,
    injectFaults: new Set(),
  };
  const positional = [];
  const nextVal = (i, flag) => {
    if (i + 1 >= argv.length) throw new Error(`Missing value for ${flag}`);
    return argv[i + 1];
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--help" || a === "-h") {
      printUsage();
      process.exit(0);
    } else if (a === "--python") { opts.python = nextVal(i++, a); }
    else if (a === "--bundle") { opts.bundle = nextVal(i++, a); }
    else if (a === "--scale-bundle") { opts.scaleBundle = nextVal(i++, a); }
    else if (a === "--wasm-dir") { opts.wasmDir = nextVal(i++, a); }
    else if (a === "--fsq1") { opts.fsq1 = nextVal(i++, a); }
    else if (a === "--lut") { opts.lut = nextVal(i++, a); }
    else if (a === "--parity") { opts.parity = nextVal(i++, a); }
    else if (a === "--mode-a-vpack") { opts.modeAVpack = nextVal(i++, a); }
    else if (a === "--mode-a-stream-vpack") { opts.modeAStreamVpack = nextVal(i++, a); }
    else if (a === "--mode-a-queries") { opts.modeAQueries = nextVal(i++, a); }
    else if (a === "--mode-a-ref") { opts.modeARef = nextVal(i++, a); }
    else if (a === "--mode-a-sparse") { opts.modeASparse = nextVal(i++, a); }
    else if (a === "--bench-pq4d") { opts.benchPq4d = nextVal(i++, a); }
    else if (a === "--bench-gw1b") { opts.benchGw1b = nextVal(i++, a); }
    else if (a === "--bench-queries") { opts.benchQueries = nextVal(i++, a); }
    else if (a === "--bench-refs") { opts.benchRefs = nextVal(i++, a); }
    else if (a === "--golden-zero-norm") { opts.goldenZeroNorm = nextVal(i++, a); }
    else if (a === "--golden-vpack-ref") { opts.goldenVpackRef = nextVal(i++, a); }
    else if (a === "--golden-fssp2") { opts.goldenFssp2 = nextVal(i++, a); }
    else if (a === "--golden-sparse-ref") { opts.goldenSparseRef = nextVal(i++, a); }
    else if (a === "--baseline-receipt") { opts.baselineReceipt = nextVal(i++, a); }
    else if (a === "--out") { opts.out = nextVal(i++, a); }
    else if (a === "--work-dir") { opts.workDir = nextVal(i++, a); }
    else if (a === "--pass") { opts.pass = nextVal(i++, a); }
    else if (a === "--warmup") { opts.warmup = Number(nextVal(i++, a)); }
    else if (a === "--iters") { opts.iters = Number(nextVal(i++, a)); }
    else if (a === "--http1") { opts.http1 = true; }
    else if (a === "--inject-fault") {
      for (const fault of nextVal(i++, a).split(",")) {
        if (!INJECTABLE_FAULTS.has(fault.trim())) throw new Error(`Unknown fault '${fault}' (expected ${[...INJECTABLE_FAULTS]})`);
        opts.injectFaults.add(fault.trim());
      }
    }
    else if (a.startsWith("-")) { throw new Error(`Unknown flag: ${a}`); }
    else { positional.push(a); }
  }
  if (!opts.python && positional.length > 0) opts.python = positional[0];
  if (!Number.isInteger(opts.warmup) || opts.warmup < 0) throw new Error("--warmup must be >= 0");
  if (!Number.isInteger(opts.iters) || opts.iters < 1) throw new Error("--iters must be >= 1");

  const passes = new Set();
  if (opts.pass.toLowerCase() === "all") {
    for (const p of ["A", "B", "C", "D"]) passes.add(p);
  } else {
    for (const tok of opts.pass.split(",")) {
      const u = tok.trim().toUpperCase();
      if (!["A", "B", "C", "D"].includes(u)) throw new Error(`Invalid pass '${tok}' (expected A,B,C,D or all)`);
      passes.add(u);
    }
  }
  opts.passes = passes;
  // A requested self-test fault must reach the check it targets, or the run proves nothing.
  if (opts.injectFaults.has("topr-parity") && !(passes.has("B") && opts.python && opts.wasmDir)) {
    throw new Error("--inject-fault topr-parity needs --pass B with --python and --wasm-dir");
  }
  if (opts.injectFaults.has("wasm-mem-timeout") &&
      !(passes.has("B") && opts.wasmDir && (opts.bundle || opts.scaleBundle || opts.modeAVpack))) {
    throw new Error("--inject-fault wasm-mem-timeout needs --pass B with --wasm-dir and a Pass B fixture");
  }
  return opts;
}

// ---------------------------------------------------------------------------
// Browser Memory Telemetry
// ---------------------------------------------------------------------------

// Every sample has a status: "measured" (a real reading, possibly 0 bytes), "unsupported" (the
// browser lacks the API) or "missing" (a reading was expected but never arrived). Only measured
// samples carry bytes, so a lost reading can never pass a memory limit as zero.
const WASM_MEM_TIMEOUT_MS = 1500;
// Strict limit on whole bytes: < 80,000,000 B (80 MB decimal); MB values are display only.
const TAB_MEMORY_LIMIT_BYTES = 80_000_000;

// Non-invasive WebAssembly.Memory tracker imported ahead of the search worker. Chrome's
// measureUserAgentSpecificMemory excludes Dedicated Worker WebAssembly.Memory pages, so Pass B
// reports both raw UA memory and exact WASM linear bytes.
export const WASM_MEM_PROBE_SRC = `
const tracked = [];
function trackInstance(inst, label) {
  const mem = inst?.exports?.memory;
  if (mem && mem instanceof WebAssembly.Memory && !tracked.some(t => t.mem === mem)) {
    tracked.push({ label: String(label || ("wasm_" + tracked.length)), mem });
  }
}
const origInst = WebAssembly.instantiate;
WebAssembly.instantiate = async function patchedInstantiate(src, imports) {
  const res = await origInst.call(WebAssembly, src, imports);
  trackInstance(res?.instance || res, "wasm_bytes_" + tracked.length);
  return res;
};
if (typeof WebAssembly.instantiateStreaming === "function") {
  const origStream = WebAssembly.instantiateStreaming;
  WebAssembly.instantiateStreaming = async function patchedInstantiateStreaming(src, imports) {
    let urlLabel = "wasm_stream_" + tracked.length;
    try {
      const resolved = await src;
      if (resolved && typeof resolved.url === "string" && resolved.url) {
        urlLabel = new URL(resolved.url).pathname.split("/").pop() || urlLabel;
      }
      const res = await origStream.call(WebAssembly, resolved, imports);
      trackInstance(res?.instance || res, urlLabel);
      return res;
    } catch (err) {
      throw err;
    }
  };
}
const origGrow = WebAssembly.Memory.prototype.grow;
let peakTotal = 0;
function snapshot() {
  const modules = tracked.map(t => ({ label: t.label, bytes: t.mem.buffer.byteLength }));
  const totalBytes = modules.reduce((s, m) => s + m.bytes, 0);
  if (totalBytes > peakTotal) peakTotal = totalBytes;
  return { modules, totalBytes, peakTotalBytes: peakTotal };
}
WebAssembly.Memory.prototype.grow = function patchedGrow(delta) {
  const prev = origGrow.call(this, delta);
  snapshot();
  return prev;
};
const bc = new BroadcastChannel("vpack_chaos_wasm_mem");
bc.addEventListener("message", ev => {
  if (ev.data && ev.data.cmd === "snapshot") {
    bc.postMessage({ id: ev.data.id, ...snapshot() });
  }
});
`;

export function readWasmMemory(page, timeoutMs = WASM_MEM_TIMEOUT_MS) {
  return page.evaluate(timeoutMs => new Promise(resolve => {
    if (typeof BroadcastChannel !== "function") {
      resolve({ status: "unsupported", reason: "BroadcastChannel is not available" });
      return;
    }
    const bc = new BroadcastChannel("vpack_chaos_wasm_mem");
    const id = Math.random().toString(36).slice(2);
    const timer = setTimeout(() => {
      bc.close();
      resolve({ status: "missing", reason: `WASM memory probe did not answer within ${timeoutMs} ms` });
    }, timeoutMs);
    bc.addEventListener("message", ev => {
      if (ev.data?.id !== id) return;
      clearTimeout(timer);
      bc.close();
      const { modules, totalBytes, peakTotalBytes } = ev.data;
      resolve({ status: "measured", modules, totalBytes, peakTotalBytes });
    });
    bc.postMessage({ cmd: "snapshot", id });
  }), timeoutMs);
}

export function readUaMemory(page) {
  return page.evaluate(async () => {
    if (typeof performance.measureUserAgentSpecificMemory !== "function") {
      return { status: "unsupported", reason: "performance.measureUserAgentSpecificMemory is not available" };
    }
    let raw;
    try {
      raw = await performance.measureUserAgentSpecificMemory();
    } catch (err) {
      return { status: "missing", reason: `measureUserAgentSpecificMemory failed: ${err?.message || err}` };
    }
    return {
      status: "measured",
      bytes: raw.bytes,
      miB: Number((raw.bytes / (1024 * 1024)).toFixed(2)),
      decimalMB: Number((raw.bytes / 1e6).toFixed(2)),
      breakdown: raw.breakdown
        .filter(e => e.bytes > 0)
        .map(e => ({ bytes: e.bytes, decimalMB: Number((e.bytes / 1e6).toFixed(2)), types: e.types })),
    };
  });
}

// A measured sample must carry a whole, nonnegative byte count; anything else is missing data.
function checkedSample(sample, field, label) {
  if (sample?.status !== "measured") return sample;
  const v = sample[field];
  if (Number.isSafeInteger(v) && v >= 0) return sample;
  return { status: "missing", reason: `${label} reported ${field}=${JSON.stringify(v ?? null)}; expected a nonnegative integer byte count` };
}

// Judge the tab limit only on measured samples, in whole bytes; null means "not judged" and gates
// as missing.
export function summarizeTabMemory(uaMem, wasmMem) {
  const ua = checkedSample(uaMem, "bytes", "measureUserAgentSpecificMemory");
  const wasm = checkedSample(wasmMem, "totalBytes", "WASM memory probe");
  const uaBytes = ua?.status === "measured" ? ua.bytes : null;
  const wasmBytes = wasm?.status === "measured" ? wasm.totalBytes : null;
  const combinedBytes = uaBytes !== null && wasmBytes !== null ? uaBytes + wasmBytes : null;
  const passCombined = combinedBytes === null ? null : combinedBytes < TAB_MEMORY_LIMIT_BYTES;
  return {
    measureUserAgentSpecificMemory: ua,
    wasmLinearMemory: wasmBytes === null
      ? wasm
      : {
          ...wasm,
          decimalMB: round(wasmBytes / 1e6, 2),
          miB: round(wasmBytes / ONE_MIB, 2),
          peakDecimalMB: round(wasm.peakTotalBytes / 1e6, 2),
        },
    combinedUaPlusWasmBytes: combinedBytes,
    combinedUaPlusWasmDecimalMB: combinedBytes === null ? null : round(combinedBytes / 1e6, 2),
    combinedUaPlusWasmMiB: combinedBytes === null ? null : round(combinedBytes / ONE_MIB, 2),
    passUaOnlyLt80MB: uaBytes === null ? null : uaBytes < TAB_MEMORY_LIMIT_BYTES,
    passCombinedLt80MB: passCombined,
    passLt80MB: passCombined,
  };
}

// Payload: gzip -9 size of every `.wasm` module under the WASM directory (fs-foeq: < 200 KB).
const WASM_GZIP_LIMIT_BYTES = 200_000;

export function measureWasmPayload(wasmDir) {
  const root = path.resolve(wasmDir);
  const out = [];
  const walk = dir => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else if (ent.name.endsWith(".wasm")) {
        const raw = fs.readFileSync(full);
        out.push({
          module: path.relative(root, full).split(path.sep).join("/"),
          rawBytes: raw.length,
          gzip9Bytes: zlib.gzipSync(raw, { level: 9 }).length,
          sha256: crypto.createHash("sha256").update(raw).digest("hex"),
        });
      }
    }
  };
  walk(root);
  return out.sort((a, b) => a.module.localeCompare(b.module));
}

// ---------------------------------------------------------------------------
// Stats, Parity, Swap & RSS Helpers
// ---------------------------------------------------------------------------

function round(v, digits = 3) {
  if (!Number.isFinite(v)) return null;
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}

function summarizeMs(samples) {
  if (!samples || samples.length === 0) {
    return { n: 0, minMs: null, p50Ms: null, p95Ms: null, meanMs: null, maxMs: null };
  }
  const s = [...samples].sort((a, b) => a - b);
  const sum = s.reduce((acc, v) => acc + v, 0);
  const q = p => s[Math.min(s.length - 1, Math.max(0, Math.ceil(s.length * p) - 1))];
  return {
    n: s.length,
    minMs: round(s[0], 3),
    p50Ms: round(q(0.5), 3),
    p95Ms: round(q(0.95), 3),
    meanMs: round(sum / s.length, 3),
    maxMs: round(s[s.length - 1], 3),
  };
}

function summarizeScalar(samples, digits = 2) {
  if (!samples || samples.length === 0) return { n: 0, min: null, p50: null, p95: null, mean: null, max: null };
  const s = [...samples].sort((a, b) => a - b);
  const sum = s.reduce((acc, v) => acc + v, 0);
  const q = p => s[Math.min(s.length - 1, Math.max(0, Math.ceil(s.length * p) - 1))];
  return {
    n: s.length,
    min: round(s[0], digits),
    p50: round(q(0.5), digits),
    p95: round(q(0.95), digits),
    mean: round(sum / s.length, digits),
    max: round(s[s.length - 1], digits),
  };
}

function cosineSim(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na === 0 && nb === 0) return 1.0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function maxAbsDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

function readSwapUsedMiB() {
  if (process.platform === "darwin") {
    try {
      const out = execFileSync("sysctl", ["-n", "vm.swapusage"], { encoding: "utf8" });
      const m = out.match(/used\s*=\s*([0-9.]+)([KMG])/);
      if (!m) return 0.0;
      const val = Number(m[1]);
      if (m[2] === "G") return val * 1024.0;
      if (m[2] === "K") return val / 1024.0;
      return val;
    } catch {
      return 0.0;
    }
  }
  try {
    const info = fs.readFileSync("/proc/meminfo", "utf8");
    const tot = Number((info.match(/SwapTotal:\s+(\d+)/) || [])[1] || 0);
    const free = Number((info.match(/SwapFree:\s+(\d+)/) || [])[1] || 0);
    return Math.max(0, (tot - free) / 1024.0);
  } catch {
    return 0.0;
  }
}

function readChipName() {
  if (process.platform === "darwin") {
    try {
      return execFileSync("sysctl", ["-n", "machdep.cpu.brand_string"], { encoding: "utf8" }).trim();
    } catch {
      return "Apple Silicon";
    }
  }
  return os.cpus()[0]?.model || process.arch;
}

function queryProcessRssKb(pids) {
  const unique = [...new Set(pids.filter(pid => Number.isInteger(pid) && pid > 0))];
  const map = new Map();
  if (!unique.length) return map;
  try {
    const out = execFileSync("ps", ["-o", "pid=,rss=", "-p", unique.join(",")], { encoding: "utf8" });
    for (const line of out.trim().split(/\r?\n/)) {
      const parts = line.trim().split(/\s+/);
      if (parts.length >= 2) {
        const pid = Number(parts[0]);
        const rssKb = Number(parts[1]);
        if (Number.isFinite(pid) && Number.isFinite(rssKb)) map.set(pid, rssKb);
      }
    }
  } catch {
    // Process may have exited between enumeration and ps.
  }
  return map;
}

function queryProcessTreeRssKb(rootPids) {
  const roots = new Set(rootPids.filter(pid => Number.isInteger(pid) && pid > 0));
  if (!roots.size) return { totalKb: 0, count: 0 };
  try {
    const out = execFileSync("ps", ["-eo", "pid=,ppid=,rss="], { encoding: "utf8" });
    const rows = [];
    for (const line of out.trim().split(/\r?\n/)) {
      const parts = line.trim().split(/\s+/);
      if (parts.length >= 3) {
        rows.push({ pid: Number(parts[0]), ppid: Number(parts[1]), rss: Number(parts[2]) });
      }
    }
    const members = new Set(roots);
    let changed = true;
    while (changed) {
      changed = false;
      for (const r of rows) {
        if (!members.has(r.pid) && members.has(r.ppid)) {
          members.add(r.pid);
          changed = true;
        }
      }
    }
    let totalKb = 0;
    for (const r of rows) {
      if (members.has(r.pid)) totalKb += r.rss;
    }
    return { totalKb, count: members.size };
  } catch {
    return { totalKb: 0, count: 0 };
  }
}

async function collectChromeRss(browser) {
  let processInfo = [];
  if (typeof browser.newBrowserCDPSession === "function") {
    const browserCdp = await browser.newBrowserCDPSession();
    try {
      const res = await browserCdp.send("SystemInfo.getProcessInfo");
      processInfo = res.processInfo || [];
    } finally {
      await browserCdp.detach().catch(() => {});
    }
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
  const mb = kb => round(kb / 1024, 2);
  return {
    rendererRssBytes: rendererKb * 1024,
    rendererRssMiB: mb(rendererKb),
    gpuRssMiB: mb(gpuKb),
    totalChromeRssBytes: totalKb * 1024,
    totalChromeRssMiB: mb(totalKb),
    processCount: processInfo.length,
    byTypeMiB: Object.fromEntries(Object.entries(byType).map(([k, v]) => [k, mb(v)])),
  };
}

function buildUmaBuckets(peakBytes) {
  const peakGb = round(peakBytes / 1e9, 4);
  const buckets = {};
  for (const gb of [8, 16, 24, 36, 48]) {
    const b78 = round(gb * 0.78, 2);
    const b80 = round(gb * 0.80, 2);
    buckets[`${gb}GB`] = {
      decimal_gb: gb,
      budget_78pct_gb: b78,
      budget_80pct_gb: b80,
      peak_gb: peakGb,
      fits_78pct: peakBytes <= gb * 1e9 * 0.78,
      fits_80pct: peakBytes <= gb * 1e9 * 0.80,
    };
  }
  return buckets;
}

function sha256StrongEtagBuffer(buf) {
  return `"sha256:${crypto.createHash("sha256").update(buf).digest("hex")}"`;
}

function sha256StrongEtagFile(filePath) {
  const hash = crypto.createHash("sha256");
  const fd = fs.openSync(filePath, "r");
  const chunk = Buffer.allocUnsafe(256 * 1024);
  let total = 0;
  try {
    while (true) {
      const n = fs.readSync(fd, chunk, 0, chunk.length, null);
      if (n <= 0) break;
      hash.update(n === chunk.length ? chunk : chunk.subarray(0, n));
      total += n;
    }
  } finally {
    fs.closeSync(fd);
  }
  return { etag: `"sha256:${hash.digest("hex")}"`, nbytes: total };
}

function acceptsEncoding(headerVal, enc) {
  if (!headerVal) return false;
  for (const raw of String(headerVal).split(",")) {
    const parts = raw.split(";").map(p => p.trim());
    if (!parts[0] || parts[0].toLowerCase() !== enc) continue;
    let q = 1.0;
    for (const param of parts.slice(1)) {
      if (param.toLowerCase().startsWith("q=")) {
        q = Number(param.slice(2).trim());
        if (!Number.isFinite(q)) q = 0;
      }
    }
    if (q > 0) return true;
  }
  return false;
}

function isRangeShardPath(urlPath) {
  return NEVER_BR_SUFFIXES.some(sfx => urlPath.endsWith(sfx));
}

function computeRttRounds(entries) {
  if (!entries.length) return 0;
  const sorted = [...entries].sort((a, b) => a.startMs - b.startMs);
  // Count contiguous waves: a request starting after the earliest-ending in-flight wave finishes starts a new wave.
  let rounds = 0;
  let waveStartEnd = -1;
  for (const e of sorted) {
    if (rounds === 0 || e.startMs >= waveStartEnd) {
      rounds += 1;
      waveStartEnd = e.endMs;
    } else if (e.endMs < waveStartEnd) {
      waveStartEnd = e.endMs;
    }
  }
  return rounds;
}

export function verifyTopRParity(cpuHits, gpuHits, eps = 2e-5) {
  const total = cpuHits.length;
  if (gpuHits.length !== total) {
    return { pass: false, reason: `length ${gpuHits.length} != ${total}`, maxAbsDiff: null, exactOrder: 0, total, setOverlap: 0 };
  }
  // Both lists must hold distinct rows: a duplicate can otherwise fill a tie group or overlap twice.
  const cpuSetAll = new Set(cpuHits.map(h => h.row));
  const gpuSetAll = new Set(gpuHits.map(h => h.row));
  const setOverlap = [...gpuSetAll].filter(r => cpuSetAll.has(r)).length;
  if (cpuSetAll.size !== total || gpuSetAll.size !== total) {
    const which = cpuSetAll.size !== total ? "reference" : "candidate";
    return { pass: false, reason: `duplicate row ids in ${which} list`, maxAbsDiff: null, exactOrder: 0, total, setOverlap };
  }
  let maxDiff = 0;
  let exactOrder = 0;
  for (let i = 0; i < total; i++) {
    const d = Math.abs(gpuHits[i].score - cpuHits[i].score);
    if (!Number.isFinite(d)) {
      return { pass: false, reason: `non-finite score at rank ${i}`, maxAbsDiff: null, exactOrder, total, setOverlap };
    }
    if (d > maxDiff) maxDiff = d;
    if (d > eps) {
      return { pass: false, reason: `score diff ${d} > ${eps} at rank ${i}`, maxAbsDiff: maxDiff, exactOrder, total, setOverlap };
    }
    if (gpuHits[i].row === cpuHits[i].row) exactOrder += 1;
  }
  let i = 0;
  while (i < total) {
    let j = i + 1;
    while (j < total && Math.abs(cpuHits[j - 1].score - cpuHits[j].score) <= eps) j += 1;
    if (j === i + 1) {
      if (gpuHits[i].row !== cpuHits[i].row) {
        return {
          pass: false,
          reason: `row mismatch at rank ${i}: gpu=${gpuHits[i].row} cpu=${cpuHits[i].row}`,
          maxAbsDiff: maxDiff,
          exactOrder,
          total,
          setOverlap,
        };
      }
    } else {
      // Rows are distinct, so membership of every candidate row means equal tie-group sets.
      const cpuSet = new Set();
      for (let k = i; k < j; k++) cpuSet.add(cpuHits[k].row);
      for (let k = i; k < j; k++) {
        if (!cpuSet.has(gpuHits[k].row)) {
          return { pass: false, reason: `near-tie set mismatch at [${i},${j})`, maxAbsDiff: maxDiff, exactOrder, total, setOverlap };
        }
      }
    }
    i = j;
  }
  return { pass: true, maxAbsDiff: maxDiff, exactOrder, total, setOverlap };
}

function getFwhtSignsFromPython(python, dim, seed) {
  const code = `
import json, sys
from fast_search.codecs.common import make_fwht_signs
s = make_fwht_signs(int(sys.argv[1]), int(sys.argv[2]))
print(json.dumps([row.tolist() for row in s]))
`;
  const out = execFileSync(python, ["-c", code, String(dim), String(seed)], { encoding: "utf8" });
  return JSON.parse(out);
}

function sleep(ms) {
  if (ms <= 0) return Promise.resolve();
  return new Promise(resolve => setTimeout(resolve, ms));
}

function isResponseClosed(req, res) {
  return Boolean(
    res.destroyed ||
    res.writableEnded ||
    req.destroyed ||
    res.stream?.closed ||
    res.stream?.destroyed ||
    res.stream?.aborted,
  );
}

function waitForDrainOrClose(req, res) {
  if (isResponseClosed(req, res)) return Promise.resolve();
  return new Promise(resolve => {
    const stream = res.stream;
    const done = () => {
      res.off("drain", done);
      res.off("close", done);
      res.off("error", done);
      req.off("aborted", done);
      req.off("close", done);
      if (stream) {
        stream.off("close", done);
        stream.off("aborted", done);
        stream.off("error", done);
      }
      resolve();
    };
    res.once("drain", done);
    res.once("close", done);
    res.once("error", done);
    req.once("aborted", done);
    req.once("close", done);
    if (stream) {
      stream.once("close", done);
      stream.once("aborted", done);
      stream.once("error", done);
    }
  });
}

// ---------------------------------------------------------------------------
// Deterministic Ring-Mapped Virtual Files for 1.00M / 1.49M Scale Mock CDN
// ---------------------------------------------------------------------------

function loadScaleRingMappers(scaleBundleDir) {
  const ringMetaPath = path.join(scaleBundleDir, "ring_map.json");
  if (!fs.existsSync(ringMetaPath)) return null;
  const meta = JSON.parse(fs.readFileSync(ringMetaPath, "utf8"));
  const tmplBuf = fs.readFileSync(path.join(scaleBundleDir, "cluster_templates.bin"));
  const offsetsRaw = fs.readFileSync(path.join(scaleBundleDir, "cluster_offsets.u64"));
  const offsetsU64 = new BigUint64Array(
    offsetsRaw.buffer.slice(offsetsRaw.byteOffset, offsetsRaw.byteOffset + offsetsRaw.byteLength),
  );
  const tmplIdxRaw = fs.readFileSync(path.join(scaleBundleDir, "cluster_tmpl_idx.u16"));
  const tmplIdxU16 = new Uint16Array(
    tmplIdxRaw.buffer.slice(tmplIdxRaw.byteOffset, tmplIdxRaw.byteOffset + tmplIdxRaw.byteLength),
  );
  const sampleFramesBuf = fs.readFileSync(path.join(scaleBundleDir, "sample_text_frames.bin"));
  const sampleCycleBytes = meta.sampleCycleBytes;
  const nlist = meta.nlist;
  const numDocs = meta.numDocs;

  function findCluster(bytePos) {
    const target = BigInt(bytePos);
    let lo = 0;
    let hi = nlist - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const s = offsetsU64[mid];
      const e = offsetsU64[mid + 1];
      if (target < s) hi = mid - 1;
      else if (target >= e) lo = mid + 1;
      else return mid;
    }
    return nlist - 1;
  }

  function readVirtualClusters(start, end) {
    const out = Buffer.allocUnsafe(end - start);
    let pos = start;
    let outOff = 0;
    while (pos < end) {
      const cid = findCluster(pos);
      const cStart = Number(offsetsU64[cid]);
      const cEnd = Number(offsetsU64[cid + 1]);
      const takeEnd = Math.min(end, cEnd);
      const takeLen = takeEnd - pos;
      const relStart = pos - cStart;
      const tMeta = meta.clusterTemplates[tmplIdxU16[cid]];
      tmplBuf.copy(out, outOff, tMeta.fileOffset + relStart, tMeta.fileOffset + relStart + takeLen);

      // Patch `ids_i32` slice deterministically so doc IDs span all 1.49M frames cleanly.
      const idsBegin = tMeta.idsOffset;
      const idsEnd = idsBegin + tMeta.size * 4;
      const ovStart = Math.max(relStart, idsBegin);
      const ovEnd = Math.min(relStart + takeLen, idsEnd);
      if (ovStart < ovEnd) {
        const firstIdx = Math.floor((ovStart - idsBegin) / 4);
        const lastIdx = Math.floor((ovEnd - 1 - idsBegin) / 4);
        for (let i = firstIdx; i <= lastIdx; i++) {
          const docId = (cid * 1009 + i * 2657) % numDocs;
          const slotRel = idsBegin + i * 4;
          for (let bi = 0; bi < 4; bi++) {
            const bRel = slotRel + bi;
            if (bRel >= relStart && bRel < relStart + takeLen) {
              out[outOff + (bRel - relStart)] = (docId >>> (bi * 8)) & 0xff;
            }
          }
        }
      }
      pos = takeEnd;
      outOff += takeLen;
    }
    return out;
  }

  function readVirtualTextFrames(start, end) {
    const out = Buffer.allocUnsafe(end - start);
    let pos = start;
    let outOff = 0;
    while (pos < end) {
      const cycleOff = pos % sampleCycleBytes;
      const takeLen = Math.min(end - pos, sampleCycleBytes - cycleOff);
      sampleFramesBuf.copy(out, outOff, cycleOff, cycleOff + takeLen);
      pos += takeLen;
      outOff += takeLen;
    }
    return out;
  }

  return {
    meta,
    clusters: {
      nbytes: meta.virtualClustersBytes,
      etag: meta.ivfClustersEtag,
      readSlice: readVirtualClusters,
    },
    textFrames: {
      nbytes: meta.virtualTextFramesBytes,
      etag: meta.textFramesEtag,
      readSlice: readVirtualTextFrames,
    },
  };
}

// ---------------------------------------------------------------------------
// Static Mock CDN Chaos Server (HTTP/2 TLS with HTTP/1.1 fallback)
// ---------------------------------------------------------------------------

class BandwidthPacer {
  constructor() {
    this.nextFreeMs = 0;
  }
  reset() {
    this.nextFreeMs = 0;
  }
  reserveDelayMs(nbytes, bytesPerSec) {
    if (!bytesPerSec || bytesPerSec <= 0 || nbytes <= 0) return 0;
    const now = performance.now();
    const start = Math.max(now, this.nextFreeMs);
    const txMs = (nbytes * 1000.0) / bytesPerSec;
    this.nextFreeMs = start + txMs;
    return this.nextFreeMs - now;
  }
}

function generateSelfSignedCert(certDir) {
  const keyPath = path.join(certDir, "loopback-key.pem");
  const certPath = path.join(certDir, "loopback-cert.pem");
  execFileSync(
    "openssl",
    [
      "req", "-x509", "-newkey", "rsa:2048", "-nodes",
      "-keyout", keyPath,
      "-out", certPath,
      "-days", "1",
      "-subj", "/CN=127.0.0.1",
      "-addext", "subjectAltName=IP:127.0.0.1",
    ],
    { stdio: "ignore" },
  );
  return { key: fs.readFileSync(keyPath), cert: fs.readFileSync(certPath) };
}

function parseSingleRangeStrict(rangeHeader, totalSize) {
  const raw = String(rangeHeader).trim();
  if (raw.includes(",")) return { kind: "multi" };
  const m = /^bytes=(\d+)-(\d*)$/.exec(raw);
  if (!m) return { kind: "invalid" };
  const start = Number(m[1]);
  const end = m[2] === "" ? totalSize - 1 : Number(m[2]);
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start >= totalSize || end < start) {
    return { kind: "unsatisfiable" };
  }
  return { kind: "ok", start, end: Math.min(end, totalSize - 1) };
}

async function readFileSlice(filePath, start, end) {
  const len = end - start + 1;
  const buf = Buffer.allocUnsafe(len);
  const fh = await fs.promises.open(filePath, "r");
  try {
    let filled = 0;
    while (filled < len) {
      const { bytesRead } = await fh.read(buf, filled, len - filled, start + filled);
      if (bytesRead <= 0) break;
      filled += bytesRead;
    }
    return filled === len ? buf : buf.subarray(0, filled);
  } finally {
    await fh.close();
  }
}

async function createMockCdnServer({
  opts,
  isolate,
  tlsCreds,
  chaosBundleDir,
  python,
}) {
  const routes = new Map(); // path -> entry
  const brCache = new Map(); // path -> Buffer
  const pacer = new BandwidthPacer();
  let activeProfile = { ...NETWORK_PROFILES.unthrottled };
  let requestSeq = 0;
  let requestLog = [];
  let multiRangeViolations = [];
  let inFlightRanges = 0;
  let maxInFlightRanges = 0;
  let etagRotationVersion = 1;
  let rotateQueue = Promise.resolve();

  function addBufferRoute(urlPath, contentType, buf, { brAllowed = false, cacheBr = false } = {}) {
    routes.set(urlPath, {
      kind: "buffer",
      contentType,
      buf,
      nbytes: buf.byteLength,
      etag: sha256StrongEtagBuffer(buf),
      brAllowed,
    });
    if (brAllowed && cacheBr && buf.byteLength >= 256) {
      brCache.set(urlPath, zlib.brotliCompressSync(buf, {
        params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 6 },
      }));
    }
  }

  function addFileRoute(urlPath, contentType, filePath, { brAllowed = false, allowDynamicReload = false, precompressBr = false } = {}) {
    const resolved = path.resolve(filePath);
    const { etag, nbytes } = sha256StrongEtagFile(resolved);
    const sibBr = `${resolved}.br`;
    routes.set(urlPath, {
      kind: "file",
      contentType,
      filePath: resolved,
      brFilePath: brAllowed && fs.existsSync(sibBr) ? sibBr : null,
      nbytes,
      etag,
      brAllowed,
      allowDynamicReload,
    });
    if (brAllowed && precompressBr && !fs.existsSync(sibBr)) {
      const raw = fs.readFileSync(resolved);
      brCache.set(urlPath, zlib.brotliCompressSync(raw, {
        params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 6 },
      }));
    }
  }

  function addVirtualRoute(urlPath, contentType, virt) {
    routes.set(urlPath, {
      kind: "virtual",
      contentType,
      nbytes: virt.nbytes,
      etag: virt.etag,
      readSlice: virt.readSlice,
      brAllowed: false,
    });
  }

  function refreshDynamicFileEntry(entry) {
    if (!entry.allowDynamicReload || entry.kind !== "file") return;
    const { etag, nbytes } = sha256StrongEtagFile(entry.filePath);
    entry.etag = etag;
    entry.nbytes = nbytes;
  }

  // 1. Static app files + blank harness shell + chaos worker patch wrapper
  for (const [fn, mime] of STATIC_APP_FILES) {
    const p = path.join(ASSETS_DIR, fn);
    if (fs.existsSync(p)) {
      const buf = fs.readFileSync(p);
      addBufferRoute(`/${fn}`, mime, buf, { brAllowed: true, cacheBr: false });
      if (fn === "index.html") addBufferRoute("/", mime, buf, { brAllowed: false });
    }
  }
  addBufferRoute("/__blank__", "text/html; charset=utf-8", Buffer.from(DEFAULT_BLANK_HTML), { brAllowed: false });

  // Chaos Pass C: OPFS SecurityError injected synchronously before search_worker.js imports run!
  const patchOpfsSrc = `
if (typeof StorageManager !== "undefined" && StorageManager.prototype) {
  Object.defineProperty(StorageManager.prototype, "getDirectory", {
    configurable: true,
    writable: true,
    value: function getDirectory() {
      return Promise.reject(new DOMException("OPFS blocked by chaos test", "SecurityError"));
    },
  });
} else if (typeof navigator !== "undefined") {
  Object.defineProperty(navigator, "storage", {
    configurable: true,
    value: {
      getDirectory: () => Promise.reject(new DOMException("OPFS blocked by chaos test", "SecurityError")),
    },
  });
}
`;
  addBufferRoute("/__chaos/patch_opfs_denied.js", "text/javascript; charset=utf-8", Buffer.from(patchOpfsSrc));
  const rawWorkerSrc = fs.readFileSync(path.join(ASSETS_DIR, "search_worker.js"), "utf8");
  const patchedWorkerSrc = `import "/__chaos/patch_opfs_denied.js";\n` + rawWorkerSrc
    .replaceAll('from "./container.js"', 'from "/container.js"')
    .replaceAll('from "./opfs_cache.js"', 'from "/opfs_cache.js"')
    .replaceAll('from "./range_client.js"', 'from "/range_client.js"');
  addBufferRoute("/__chaos/opfs_denied_worker.js", "text/javascript; charset=utf-8", Buffer.from(patchedWorkerSrc));

  // Pass B memory probe; the wasm-mem-timeout self-test serves a probe that never answers.
  const wasmMemProbeSrc = opts.injectFaults.has("wasm-mem-timeout")
    ? "// injected fault: this probe never answers snapshot requests\n"
    : WASM_MEM_PROBE_SRC;
  addBufferRoute("/__chaos/wasm_mem_probe.js", "text/javascript; charset=utf-8", Buffer.from(wasmMemProbeSrc));
  const memProbedWorkerSrc = `import "/__chaos/wasm_mem_probe.js";\n` + rawWorkerSrc
    .replaceAll('from "./container.js"', 'from "/container.js"')
    .replaceAll('from "./opfs_cache.js"', 'from "/opfs_cache.js"')
    .replaceAll('from "./range_client.js"', 'from "/range_client.js"');
  addBufferRoute("/__chaos/mem_probed_worker.js", "text/javascript; charset=utf-8", Buffer.from(memProbedWorkerSrc));

  // Direct WASM parity/benchmark worker (allows running scalar JS & Tier-1 encodeBatchIds on same thread)
  const benchWorkerSrc = `
const BLOCK_SIZE = 128;
const f32 = Math.fround;
function halfValues(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const out = new Float32Array(u8.byteLength / 2);
  for (let i = 0; i < out.length; i++) {
    const w = dv.getUint16(i * 2, true);
    const e = (w >>> 10) & 31;
    const f = w & 1023;
    const v = e ? (1024 + f) * 2 ** (e - 25) : f * 2 ** -24;
    out[i] = w & 0x8000 ? -v : v;
  }
  return out;
}
function hadamardBlocks(values) {
  const scale = f32(1 / Math.sqrt(BLOCK_SIZE));
  for (let base = 0; base < values.length; base += BLOCK_SIZE) {
    for (let stride = 1; stride < BLOCK_SIZE; stride *= 2) {
      for (let pair = base; pair < base + BLOCK_SIZE; pair += 2 * stride) {
        for (let i = pair; i < pair + stride; i++) {
          const l = values[i], r = values[i + stride];
          values[i] = l + r;
          values[i + stride] = l - r;
        }
      }
    }
    for (let i = base; i < base + BLOCK_SIZE; i++) values[i] *= scale;
  }
}
function countBits(bits) {
  bits -= (bits >>> 1) & 0x55555555;
  bits = (bits & 0x33333333) + ((bits >>> 2) & 0x33333333);
  return Math.imul((bits + (bits >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}
function selectTopK(scores, k) {
  const best = [];
  for (let r = 0; r < scores.length; r++) {
    const s = scores[r];
    if (best.length === k && s <= best[k - 1].s) continue;
    const idx = best.findIndex(x => s > x.s);
    best.splice(idx < 0 ? best.length : idx, 0, { r, s });
    if (best.length > k) best.pop();
  }
  return best;
}
function parseV3(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const hl = Number(dv.getBigUint64(8, true));
  const hdr = JSON.parse(new TextDecoder().decode(u8.subarray(16, 16 + hl)));
  const slice = name => {
    const sp = hdr.sections[name];
    return u8.slice(sp.offset, sp.offset + sp.nbytes);
  };
  return { hdr, slice };
}
function makeScalarScorer(u8, signs) {
  const { hdr, slice } = parseV3(u8);
  const rows = hdr.uniqueVectorCount;
  const dim = hdr.dimensions;
  const codec = hdr.codec;
  const muU8 = slice("mu_f32");
  const mu = new Float32Array(muU8.buffer, muU8.byteOffset, dim);
  const blockCount = dim / BLOCK_SIZE;
  const s0 = signs[0], s1 = signs[1];
  const normQ = new Float32Array(dim);
  const p1 = new Float32Array(dim);
  const p2 = new Float32Array(dim);
  const scores = new Float32Array(rows);

  let muN2 = 0;
  for (let i = 0; i < dim; i++) muN2 += mu[i] * mu[i];

  function prep(qRaw) {
    let sq = 0;
    for (let i = 0; i < dim; i++) sq += f32(qRaw[i] * qRaw[i]);
    const n = f32(Math.sqrt(f32(sq)));
    let qDotMu = 0, nSq = 0;
    for (let i = 0; i < dim; i++) {
      const nv = n > 1e-12 ? f32(qRaw[i] / n) : 0;
      normQ[i] = nv;
      nSq += f32(nv * nv);
      qDotMu += nv * mu[i];
    }
    let coneScale = 1, biasOverride = null;
    if (muN2 > 1e-4 && nSq >= 1e-12) {
      const aRaw = qDotMu / muN2;
      if (Math.abs(aRaw - 1) > 0.05) {
        coneScale = f32(Math.min(2, Math.max(0.15, aRaw)));
        biasOverride = f32(qDotMu / coneScale + 0.5 * (1 - muN2));
      }
    }
    const invCone = coneScale === 1 ? 1 : f32(1 / coneScale);
    let cSq = 0;
    for (let i = 0; i < dim; i++) {
      const sc = coneScale === 1 ? normQ[i] : f32(normQ[i] * invCone);
      const c = f32(sc - mu[i]);
      cSq += f32(c * c);
      p1[i] = c * s0[i];
    }
    hadamardBlocks(p1);
    for (let i = 0; i < dim; i++) {
      const orig = (i % blockCount) * BLOCK_SIZE + Math.floor(i / blockCount);
      p2[i] = p1[orig] * s1[i];
    }
    hadamardBlocks(p2);
    const bias = biasOverride ?? f32((nSq < 1e-12 ? 0.5 : 1) - 0.5 * f32(cSq));
    return { bias, coneScale, cNorm: f32(Math.sqrt(f32(cSq))) };
  }

  if (codec === "osq_4b") {
    const codes = slice("codes");
    const params = halfValues(slice("scale_bias_f16"));
    const rowBytes = dim / 2;
    const nChunks = rowBytes / 16;
    return (qRaw, k = 10) => {
      const { bias, coneScale } = prep(qRaw);
      for (let r = 0; r < rows; r++) {
        const rb = params[2 * r + 1];
        if (rb > 0) { scores[r] = 0; continue; }
        let dot = 0;
        const base = r * rowBytes;
        for (let c = 0; c < nChunks; c++) {
          const cb = base + c * 16;
          const qb = c * 32;
          for (let l = 0; l < 16; l++) {
            const b = codes[cb + l];
            dot += p2[qb + l] * (2 * (b & 15) - 15) + p2[qb + 16 + l] * (2 * (b >>> 4) - 15);
          }
        }
        scores[r] = f32((bias + rb + params[2 * r] * dot) * coneScale);
      }
      return selectTopK(scores, k);
    };
  }
  if (codec === "pq4d_c16") {
    const cU8 = slice("codes_u32");
    const codes = new Uint32Array(cU8.buffer, cU8.byteOffset, cU8.byteLength / 4);
    const params = halfValues(slice("scale_bias_f16"));
    const cbU8 = slice("codebook_f32");
    const cb = new Float32Array(cbU8.buffer, cbU8.byteOffset, cbU8.byteLength / 4);
    const stride = dim / 32;
    const g = dim / 4;
    const lut = new Float32Array(g * 16);
    return (qRaw, k = 10) => {
      const { bias, coneScale } = prep(qRaw);
      for (let gi = 0; gi < g; gi++) {
        const q0 = p2[gi * 4], q1 = p2[gi * 4 + 1], q2 = p2[gi * 4 + 2], q3 = p2[gi * 4 + 3];
        for (let c = 0; c < 16; c++) {
          lut[gi * 16 + c] = q0 * cb[c * 4] + q1 * cb[c * 4 + 1] + q2 * cb[c * 4 + 2] + q3 * cb[c * 4 + 3];
        }
      }
      for (let r = 0; r < rows; r++) {
        const rb = params[2 * r + 1];
        if (rb > 0) { scores[r] = 0; continue; }
        let sum = 0;
        const off = r * stride;
        for (let i = 0; i < stride; i++) {
          let w = codes[off + i];
          for (let j = 0; j < 8; j++, w >>>= 4) sum += lut[(8 * i + j) * 16 + (w & 15)];
        }
        scores[r] = f32((bias + rb + params[2 * r] * sum) * coneScale);
      }
      return selectTopK(scores, k);
    };
  }
  if (codec === "gw1b_fwht") {
    const cU8 = slice("codes_u32");
    const codes = new Uint32Array(cU8.buffer, cU8.byteOffset, cU8.byteLength / 4);
    const norms = halfValues(slice("norms_f16"));
    const stride = dim / 32;
    const qWords = new Uint32Array(stride);
    return (qRaw, k = 10) => {
      const { bias, coneScale, cNorm } = prep(qRaw);
      qWords.fill(0);
      for (let i = 0; i < dim; i++) if (p2[i] >= 0) qWords[i >>> 5] |= 1 << (i & 31);
      for (let r = 0; r < rows; r++) {
        const norm = norms[r];
        if (norm < 0) { scores[r] = 0; continue; }
        let diff = 0;
        const off = r * stride;
        for (let i = 0; i < stride; i++) diff += countBits(codes[off + i] ^ qWords[i]);
        scores[r] = f32((bias + cNorm * norm * Math.cos(diff * Math.PI / dim) - 0.5 * norm * norm) * coneScale);
      }
      return selectTopK(scores, k);
    };
  }
  throw new Error("Unsupported codec: " + codec);
}

let coreMod = null;
let encMod = null;
let encHandle = null;
let wasmIdx = null;
let wasmSplitIdx = null;
let scalarFn = null;
let loadedDim = 256;

self.addEventListener("message", async ev => {
  const { id, type, payload } = ev.data;
  try {
    if (type === "init_core") {
      coreMod = await import(payload.wasmJsUrl);
      await coreMod.default({ module_or_path: payload.wasmUrl });
      self.postMessage({ id, ok: true, result: { features: coreMod.vpackWasmFeatures() } });
      return;
    }
    if (type === "load_vpack") {
      if (wasmIdx) { wasmIdx.free(); wasmIdx = null; }
      if (wasmSplitIdx) { wasmSplitIdx.free(); wasmSplitIdx = null; }
      const raw = new Uint8Array(await (await fetch(payload.vpackUrl)).arrayBuffer());
      const { hdr } = parseV3(raw);
      loadedDim = hdr.dimensions;
      wasmIdx = coreMod.VpackIndexHandle.fromVpackBytes(raw, undefined);
      if (hdr.codec === "gw1b_fwht") {
        wasmIdx.setGw1bQueryBits(1);
        wasmIdx.setConeMode(true);
      }
      scalarFn = makeScalarScorer(raw, payload.signs);
      let splitMeta = null;
      if (payload.streamVpackUrl && hdr.codec === "osq_4b") {
        const sraw = new Uint8Array(await (await fetch(payload.streamVpackUrl)).arrayBuffer());
        const { hdr: shdr } = parseV3(sraw);
        const builder = coreMod.VpackIndexHandle.beginStreamingSplitOsq(sraw.subarray(0, shdr.sections.codes.offset));
        const codes = sraw.subarray(shdr.sections.codes.offset, shdr.sections.codes.offset + shdr.sections.codes.nbytes);
        for (let o = 0; o < codes.length; o += 256 * 1024) {
          builder.pushCodesChunk(codes.subarray(o, Math.min(o + 256 * 1024, codes.length)));
        }
        wasmSplitIdx = builder.finish();
        splitMeta = JSON.parse(wasmSplitIdx.metaJson());
      }
      self.postMessage({ id, ok: true, result: { codec: hdr.codec, rows: hdr.uniqueVectorCount, dim: loadedDim, splitMeta } });
      return;
    }
    if (type === "run_abba") {
      const { queriesFlat, batchSizes, warmup, iters, refIds, refScores, topK = 10 } = payload;
      const qArr = new Float32Array(queriesFlat);
      const nQueries = qArr.length / loadedDim;
      // Parity check on all reference queries
      const oids = new Int32Array(topK), osc = new Float32Array(topK);
      let worstWasmVsRef = 0, worstSplitVsRef = 0, worstJsVsRef = 0;
      let wasmIdMiss = 0, splitIdMiss = 0, jsIdMiss = 0;
      const nRef = refIds ? refIds.length : 0;
      for (let i = 0; i < nRef; i++) {
        const q = qArr.subarray(i * loadedDim, (i + 1) * loadedDim);
        wasmIdx.search(q, topK, 0, undefined, oids, osc);
        for (let k = 0; k < topK; k++) {
          if (oids[k] !== refIds[i][k]) wasmIdMiss++;
          worstWasmVsRef = Math.max(worstWasmVsRef, Math.abs(osc[k] - refScores[i][k]));
        }
        if (wasmSplitIdx) {
          wasmSplitIdx.search(q, topK, 0, undefined, oids, osc);
          for (let k = 0; k < topK; k++) {
            if (oids[k] !== refIds[i][k]) splitIdMiss++;
            worstSplitVsRef = Math.max(worstSplitVsRef, Math.abs(osc[k] - refScores[i][k]));
          }
        }
        const jsHits = scalarFn(q, topK);
        for (let k = 0; k < topK; k++) {
          if (jsHits[k].r !== refIds[i][k]) jsIdMiss++;
          worstJsVsRef = Math.max(worstJsVsRef, Math.abs(jsHits[k].s - refScores[i][k]));
        }
      }
      // Also check WASM vs scalar JS directly on first 10 queries if no ref
      let worstWasmVsJs = 0;
      for (let i = 0; i < Math.min(10, nQueries); i++) {
        const q = qArr.subarray(i * loadedDim, (i + 1) * loadedDim);
        wasmIdx.search(q, topK, 0, undefined, oids, osc);
        const jsHits = scalarFn(q, topK);
        for (let k = 0; k < topK; k++) worstWasmVsJs = Math.max(worstWasmVsJs, Math.abs(osc[k] - jsHits[k].s));
      }

      const byBatch = {};
      const quads = Math.max(1, Math.ceil(iters / 2)); // each ABBA quad yields 2 A + 2 B samples
      for (const B of batchSizes) {
        const qSub = new Float32Array(B * loadedDim);
        for (let b = 0; b < B; b++) {
          const qi = b % nQueries;
          qSub.set(qArr.subarray(qi * loadedDim, (qi + 1) * loadedDim), b * loadedDim);
        }
        const bIds = new Int32Array(B * topK);
        const bSc = new Float32Array(B * topK);
        const runJs = () => {
          const t0 = performance.now();
          for (let b = 0; b < B; b++) scalarFn(qSub.subarray(b * loadedDim, (b + 1) * loadedDim), topK);
          return performance.now() - t0;
        };
        const runWasm = (handle) => {
          const t0 = performance.now();
          if (B === 1) handle.search(qSub, topK, 0, undefined, bIds, bSc);
          else handle.searchBatch(qSub, B, topK, 0, bIds, bSc);
          return performance.now() - t0;
        };
        for (let w = 0; w < warmup; w++) {
          runJs();
          runWasm(wasmIdx);
          if (wasmSplitIdx) runWasm(wasmSplitIdx);
        }
        const jsSamples = [];
        const wasmSamples = [];
        const splitSamples = [];
        for (let q = 0; q < quads; q++) {
          // A - B - B - A paired ordering
          jsSamples.push(runJs());
          wasmSamples.push(runWasm(wasmIdx));
          if (wasmSplitIdx) splitSamples.push(runWasm(wasmSplitIdx));
          if (wasmSplitIdx) splitSamples.push(runWasm(wasmSplitIdx));
          wasmSamples.push(runWasm(wasmIdx));
          jsSamples.push(runJs());
        }
        byBatch["B=" + B] = {
          requested_B: B,
          admitted_B: B,
          observed_active_B: B,
          jsSamples: jsSamples.slice(0, iters),
          wasmSamples: wasmSamples.slice(0, iters),
          splitSamples: wasmSplitIdx ? splitSamples.slice(0, iters) : null,
        };
      }
      self.postMessage({
        id,
        ok: true,
        result: {
          parity: {
            nRef,
            wasmIdMiss,
            worstWasmVsRef,
            splitIdMiss,
            worstSplitVsRef,
            jsIdMiss,
            worstJsVsRef,
            worstWasmVsJs,
          },
          byBatch,
        },
      });
      return;
    }
    if (type === "init_enc") {
      encMod = await import(payload.encWasmJsUrl);
      await encMod.default({ module_or_path: payload.encWasmUrl });
      const raw = new Uint8Array(await (await fetch(payload.fsq1Url)).arrayBuffer());
      encHandle = encMod.Tier1EncoderHandle.fromFsq1Bytes(raw, undefined);
      self.postMessage({ id, ok: true, result: { meta: JSON.parse(encHandle.metaJson()) } });
      return;
    }
    if (type === "bench_enc_ids") {
      const { seqLens, batchSizes, warmup, iters, tokenIdsOverride = null } = payload;
      const out = {};
      const outVecs = new Float32Array(Math.max(...batchSizes) * 256);
      for (const S of seqLens) {
        const flat = new Uint32Array(Math.max(...batchSizes) * S);
        for (let b = 0; b < Math.max(...batchSizes); b++) {
          if (tokenIdsOverride && tokenIdsOverride.length === S) {
            flat.set(tokenIdsOverride, b * S);
          } else {
            flat[b * S] = 101;
            for (let t = 1; t < S - 1; t++) flat[b * S + t] = 2000 + ((b * 37 + t * 131) % 25000);
            flat[b * S + S - 1] = 102;
          }
        }
        for (let w = 0; w < warmup; w++) encHandle.encodeIds(flat.subarray(0, S), outVecs.subarray(0, 256));
        const byB = {};
        for (const B of batchSizes) {
          const samples = [];
          const sub = flat.subarray(0, B * S);
          const oSub = outVecs.subarray(0, B * 256);
          for (let it = 0; it < iters; it++) {
            const t0 = performance.now();
            if (B === 1) encHandle.encodeIds(sub, oSub);
            else encHandle.encodeBatchIds(sub, S, B, oSub);
            samples.push(performance.now() - t0);
          }
          byB["B=" + B] = samples;
        }
        out["S=" + S] = byB;
      }
      self.postMessage({ id, ok: true, result: out });
      return;
    }
    if (type === "tokenize_text") {
      const buf = new Uint32Array(128);
      const n = encHandle.tokenize(payload.text, buf);
      self.postMessage({ id, ok: true, result: { tokenIds: Array.from(buf.subarray(0, n)), length: n } });
      return;
    }
    if (type === "eval_fssp2") {
      const raw = new Uint8Array(await (await fetch(payload.fssp2Url)).arrayBuffer());
      const sp = coreMod.SparseEngineHandle.fromOfflineBytes(raw);
      const results = [];
      for (const q of payload.queries) {
        const tids = Uint32Array.from(q.map(p => p[0]));
        const tw = Float32Array.from(q.map(p => p[1]));
        const oids = new Int32Array(10), osc = new Float32Array(10);
        const got = tids.length > 0 ? sp.scoreOfflineTerms(tids, tw, 10, 1.0, oids, osc) : 0;
        const ids = [], scores = [];
        for (let i = 0; i < got; i++) {
          if (oids[i] < 0) break;
          ids.push(oids[i]);
          scores.push(osc[i]);
        }
        results.push({ ids, scores });
      }
      sp.free();
      self.postMessage({ id, ok: true, result: results });
      return;
    }
    throw new Error("Unknown bench worker type: " + type);
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
});
`;
  addBufferRoute("/__chaos/bench_worker.js", "text/javascript; charset=utf-8", Buffer.from(benchWorkerSrc));

  // 2. WASM packages (pre-compressed .br in memory for fast realistic CDN transfer!)
  const wasmMeta = {};
  if (opts.wasmDir) {
    const root = path.resolve(opts.wasmDir);
    const walk = dir => {
      for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, ent.name);
        if (ent.isDirectory()) walk(full);
        else if (/\.(js|mjs|wasm|ts)$/.test(ent.name) && !ent.name.endsWith(".br")) {
          const rel = path.relative(root, full).split(path.sep).join("/");
          const ext = path.extname(ent.name);
          const route = `/wasm/${rel}`;
          const precomp = ext === ".wasm" || ext === ".js";
          addFileRoute(route, MIME_BY_EXT[ext] || "application/octet-stream", full, {
            brAllowed: true,
            precompressBr: precomp,
          });
        }
      }
    };
    walk(root);
    if (routes.has("/wasm/vpack-core/vpack_core.js")) {
      wasmMeta.wasmJsUrl = "/wasm/vpack-core/vpack_core.js";
      wasmMeta.wasmUrl = "/wasm/vpack-core/vpack_core_bg.wasm";
    }
    if (routes.has("/wasm/vpack-sharded/vpack_sharded.js")) {
      wasmMeta.shardedWasmJsUrl = "/wasm/vpack-sharded/vpack_sharded.js";
      wasmMeta.shardedWasmUrl = "/wasm/vpack-sharded/vpack_sharded_bg.wasm";
    }
    if (routes.has("/wasm/vpack-enc/vpack_enc.js")) {
      wasmMeta.encWasmJsUrl = "/wasm/vpack-enc/vpack_enc.js";
      wasmMeta.encWasmUrl = "/wasm/vpack-enc/vpack_enc_bg.wasm";
    }
  }

  // 3. Tier-1 .fsq1 & optional .fslut (serve sibling .br on whole-file GET!)
  let fsq1Meta = null;
  if (opts.fsq1) {
    addFileRoute("/models/tier1.fsq1", "application/octet-stream", opts.fsq1, { brAllowed: true });
    const e = routes.get("/models/tier1.fsq1");
    fsq1Meta = {
      url: "/models/tier1.fsq1",
      etag: e.etag,
      rawBytes: e.nbytes,
      brBytes: e.brFilePath ? fs.statSync(e.brFilePath).size : null,
    };
  }
  let lutMeta = null;
  if (opts.lut) {
    addFileRoute("/models/tier0_lut.fslut", "application/octet-stream", opts.lut, { brAllowed: true });
    const e = routes.get("/models/tier0_lut.fslut");
    lutMeta = {
      url: "/models/tier0_lut.fslut",
      etag: e.etag,
      rawBytes: e.nbytes,
      brBytes: e.brFilePath ? fs.statSync(e.brFilePath).size : null,
    };
  }

  // 4. Real Wave 2B sample_range_bundle (immutable at /bundle/)
  function mountBundleDir(prefix, dir, { allowDynamicReload = false } = {}) {
    const resolved = path.resolve(dir);
    for (const ent of fs.readdirSync(resolved, { withFileTypes: true })) {
      if (!ent.isFile() || ent.name.endsWith(".br")) continue;
      const full = path.join(resolved, ent.name);
      const urlPath = `${prefix}/${ent.name}`;
      const ext = path.extname(ent.name);
      addFileRoute(urlPath, MIME_BY_EXT[ext] || "application/octet-stream", full, {
        brAllowed: !isRangeShardPath(urlPath) && ext === ".json",
        allowDynamicReload,
      });
    }
  }
  if (opts.bundle) mountBundleDir("/bundle", opts.bundle);
  if (chaosBundleDir) mountBundleDir("/chaos-bundle", chaosBundleDir, { allowDynamicReload: true });

  // 5. 1.00M / 1.49M Scale Mock Bundle (real meta files + ring-mapped virtual clusters/text!)
  let scaleRing = null;
  if (opts.scaleBundle) {
    const sdir = path.resolve(opts.scaleBundle);
    for (const fn of ["range_manifest.json", "ivf_rslm.meta.bin", "sparse.meta.bin", "sparse.postings.bin", "text.meta.bin"]) {
      const full = path.join(sdir, fn);
      if (!fs.existsSync(full)) continue;
      const urlPath = `/scale-bundle/${fn}`;
      addFileRoute(urlPath, MIME_BY_EXT[path.extname(fn)] || "application/octet-stream", full, {
        brAllowed: false, // Keep startup meta bytes uncompressed on wire for conservative cold-start test
      });
    }
    scaleRing = loadScaleRingMappers(sdir);
    if (scaleRing) {
      addVirtualRoute("/scale-bundle/ivf_rslm.clusters.bin", "application/octet-stream", scaleRing.clusters);
      addVirtualRoute("/scale-bundle/text.frames.bin", "application/octet-stream", scaleRing.textFrames);
    }
  }

  // 6. Mode A & optional 20K / golden sentinel fixtures
  if (opts.modeAVpack) addFileRoute("/mode-a/fiqa_50k.vpack", "application/octet-stream", opts.modeAVpack, { brAllowed: false });
  if (opts.modeAStreamVpack) addFileRoute("/mode-a/fiqa_50k.stream.vpack", "application/octet-stream", opts.modeAStreamVpack, { brAllowed: false });
  if (opts.modeASparse) addFileRoute("/mode-a/sparse.bin", "application/octet-stream", opts.modeASparse, { brAllowed: true });
  if (opts.benchPq4d) addFileRoute("/bench/pq4d_20k.vpack", "application/octet-stream", opts.benchPq4d, { brAllowed: false });
  if (opts.benchGw1b) addFileRoute("/bench/gw1b_20k.vpack", "application/octet-stream", opts.benchGw1b, { brAllowed: false });
  if (opts.goldenZeroNorm) addFileRoute("/golden/zero_norm.vpack", "application/octet-stream", opts.goldenZeroNorm, { brAllowed: false });
  if (opts.goldenFssp2) addFileRoute("/golden/fssp0002_offline.bin", "application/octet-stream", opts.goldenFssp2, { brAllowed: false });

  function setCommonHeaders(res, contentType) {
    res.setHeader("content-type", contentType);
    res.setHeader("cache-control", "no-store");
    res.setHeader("accept-ranges", "bytes");
    res.setHeader("access-control-expose-headers", "Content-Range, Content-Length, Accept-Ranges, ETag");
    if (isolate) {
      res.setHeader("cross-origin-opener-policy", "same-origin");
      res.setHeader("cross-origin-embedder-policy", "require-corp");
      res.setHeader("cross-origin-resource-policy", "same-origin");
    }
  }

  async function readRequestBody(req) {
    const chunks = [];
    for await (const c of req) chunks.push(typeof c === "string" ? Buffer.from(c) : c);
    return Buffer.concat(chunks).toString("utf8");
  }

  async function rotateChaosBundleEtag(targetDocId = 2006) {
    if (!chaosBundleDir || !python) throw new Error("Chaos bundle rotation requires --bundle and --python");
    etagRotationVersion += 1;
    const tag = `[ETAG_V${etagRotationVersion}_CANARY]`;
    const script = `
import json, os, sys
from pathlib import Path
from fast_search.seekable_text import open_seekable_text_store, pack_seekable_text_split
from fast_search.range_bundle import sha256_strong_etag

bdir = Path(sys.argv[1])
doc_id = int(sys.argv[2])
tag = sys.argv[3]
manifest_p = bdir / "range_manifest.json"
m = json.loads(manifest_p.read_text(encoding="utf-8"))
with open_seekable_text_store(bdir / "text.meta.bin", frames_path=bdir / "text.frames.bin") as ts:
    docs = ts.get_docs(list(range(ts.num_docs)))
    zdict = ts.zdict
    dpf = ts.docs_per_frame
    perm = ts.doc_id_perm
    doc_order = ts.doc_order

docs[doc_id] = f"{tag} " + docs[doc_id]
tmp_meta = bdir / "text.meta.bin.tmp"
tmp_frames = bdir / "text.frames.bin.tmp"
pack_seekable_text_split(
    docs, tmp_meta, tmp_frames,
    frame_codec="deflate-raw-zdict", docs_per_frame=dpf,
    doc_order=doc_order, doc_id_perm=perm, zdict=zdict,
)
os.replace(tmp_meta, bdir / "text.meta.bin")
os.replace(tmp_frames, bdir / "text.frames.bin")

for key, fn in (("textMeta", "text.meta.bin"), ("textFrames", "text.frames.bin")):
    etag, nb = sha256_strong_etag(bdir / fn)
    m["assets"][key]["etag"] = etag
    m["assets"][key]["nbytes"] = nb
tmp_m = bdir / "range_manifest.json.tmp"
tmp_m.write_text(json.dumps(m, indent=2) + "\\n", encoding="utf-8")
os.replace(tmp_m, manifest_p)
print(json.dumps({"tag": tag, "textMetaEtag": m["assets"]["textMeta"]["etag"], "textFramesEtag": m["assets"]["textFrames"]["etag"]}))
`;
    const out = execFileSync(python, ["-c", script, chaosBundleDir, String(targetDocId), tag], { encoding: "utf8" });
    const parsed = JSON.parse(out.trim());
    for (const fn of ["text.meta.bin", "text.frames.bin", "range_manifest.json"]) {
      const ent = routes.get(`/chaos-bundle/${fn}`);
      if (ent) refreshDynamicFileEntry(ent);
    }
    return { version: etagRotationVersion, ...parsed };
  }

  async function writePacedBuffer(req, res, buf, profile) {
    if (!profile.bytesPerSec || profile.bytesPerSec <= 0 || buf.byteLength === 0) {
      if (!isResponseClosed(req, res)) res.end(buf);
      return buf.byteLength;
    }
    let sent = 0;
    while (sent < buf.byteLength) {
      if (isResponseClosed(req, res)) break;
      const end = Math.min(buf.byteLength, sent + CHUNK_PACE_BYTES);
      const slice = buf.subarray(sent, end);
      const delay = pacer.reserveDelayMs(slice.byteLength, profile.bytesPerSec);
      if (delay > 0) await sleep(delay);
      if (isResponseClosed(req, res)) break;
      const ok = res.write(slice);
      sent += slice.byteLength;
      if (!ok) {
        await waitForDrainOrClose(req, res);
      }
    }
    if (!isResponseClosed(req, res)) res.end();
    return sent;
  }

  async function streamPacedVirtualOrFile(req, res, entry, start, end, profile) {
    const total = end - start + 1;
    let sent = 0;
    while (sent < total) {
      if (isResponseClosed(req, res)) break;
      const curStart = start + sent;
      const curEnd = Math.min(end, curStart + CHUNK_PACE_BYTES - 1);
      const slice = entry.kind === "virtual"
        ? entry.readSlice(curStart, curEnd + 1)
        : await readFileSlice(entry.filePath, curStart, curEnd);
      if (profile.bytesPerSec > 0) {
        const delay = pacer.reserveDelayMs(slice.byteLength, profile.bytesPerSec);
        if (delay > 0) await sleep(delay);
      }
      if (isResponseClosed(req, res)) break;
      const ok = res.write(slice);
      sent += slice.byteLength;
      if (!ok) {
        await waitForDrainOrClose(req, res);
      }
    }
    if (!isResponseClosed(req, res)) res.end();
    return sent;
  }

  async function handleRequest(req, res) {
    req.on("error", () => {});
    res.on("error", () => {});
    const startMs = performance.now();
    const method = req.method || "GET";
    const parsedUrl = new URL(req.url || "/", "https://127.0.0.1");
    const pathname = parsedUrl.pathname;

    if (pathname === "/favicon.ico") {
      res.statusCode = 204;
      res.end();
      return;
    }

    // Chaos control endpoints (unshaped, excluded from client request log)
    if (pathname === "/__chaos/request-log" && method === "GET") {
      setCommonHeaders(res, "application/json");
      res.statusCode = 200;
      res.end(JSON.stringify({
        profile: activeProfile,
        maxInFlightRanges,
        multiRangeViolations,
        requests: requestLog,
      }));
      return;
    }
    if (pathname === "/__chaos/reset-log" && method === "POST") {
      requestLog = [];
      multiRangeViolations = [];
      maxInFlightRanges = 0;
      pacer.reset();
      setCommonHeaders(res, "application/json");
      res.statusCode = 200;
      res.end(JSON.stringify({ ok: true }));
      return;
    }
    if (pathname === "/__chaos/profile" && method === "POST") {
      const body = await readRequestBody(req);
      const parsed = body ? JSON.parse(body) : {};
      const prof = NETWORK_PROFILES[parsed.profile];
      if (!prof) {
        res.statusCode = 400;
        res.end(JSON.stringify({ error: `Unknown profile: ${parsed.profile}` }));
        return;
      }
      activeProfile = { ...prof };
      pacer.reset();
      setCommonHeaders(res, "application/json");
      res.statusCode = 200;
      res.end(JSON.stringify({ ok: true, profile: activeProfile }));
      return;
    }
    if (pathname === "/__chaos/rotate-etag" && method === "POST") {
      try {
        const body = await readRequestBody(req);
        const parsed = body ? JSON.parse(body) : {};
        const docId = Number.isInteger(parsed.docId) ? parsed.docId : 2006;
        rotateQueue = rotateQueue.then(() => rotateChaosBundleEtag(docId));
        const info = await rotateQueue;
        setCommonHeaders(res, "application/json");
        res.statusCode = 200;
        res.end(JSON.stringify({ ok: true, ...info }));
      } catch (err) {
        res.statusCode = 500;
        res.end(JSON.stringify({ ok: false, error: err.message }));
      }
      return;
    }

    const entry = routes.get(pathname);
    if (!entry) {
      res.statusCode = 404;
      setCommonHeaders(res, "text/plain; charset=utf-8");
      res.end("Not found");
      return;
    }

    refreshDynamicFileEntry(entry);
    const rangeHeader = req.headers["range"] ? String(req.headers["range"]) : null;
    const ifRangeHeader = req.headers["if-range"] ? String(req.headers["if-range"]) : null;
    const aeHeader = req.headers["accept-encoding"] ? String(req.headers["accept-encoding"]) : null;
    const profQuery = parsedUrl.searchParams.get("profile");
    const profile = (profQuery && NETWORK_PROFILES[profQuery]) || activeProfile;
    const shouldShape = pathname !== "/__blank__" && !pathname.startsWith("/__chaos/");

    let rangeSlotActive = false;
    if (rangeHeader) {
      inFlightRanges += 1;
      rangeSlotActive = true;
      if (inFlightRanges > maxInFlightRanges) maxInFlightRanges = inFlightRanges;
    }

    const rec = {
      seq: ++requestSeq,
      path: pathname,
      method,
      httpVersion: req.httpVersion || "1.1",
      status: 200,
      rangeHeader,
      ifRangeHeader,
      contentEncoding: null,
      uncompressedBytes: entry.nbytes,
      sentBytes: 0,
      aborted: false,
      startMs: round(startMs, 3),
      endMs: round(startMs, 3),
      rttMs: 0,
    };
    // Push immediately (mutated in place) so client-aborted HTTP/2 If-Range 200 streams are always logged.
    requestLog.push(rec);

    try {
      if (method !== "GET" && method !== "HEAD") {
        rec.status = 405;
        res.statusCode = 405;
        res.end();
        return;
      }

      if (shouldShape && profile.rttMs > 0) {
        await sleep(profile.rttMs);
        if (res.destroyed || req.destroyed) return;
      }

      setCommonHeaders(res, entry.contentType);
      res.setHeader("etag", entry.etag);

      if (rangeHeader !== null) {
        const parsedRange = parseSingleRangeStrict(rangeHeader, entry.nbytes);
        if (parsedRange.kind === "multi") {
          rec.status = 400;
          multiRangeViolations.push({ path: pathname, rangeHeader });
          res.statusCode = 400;
          res.end("Multi-range requests are strictly forbidden");
          return;
        }
        if (parsedRange.kind === "invalid" || parsedRange.kind === "unsatisfiable") {
          rec.status = 416;
          res.statusCode = 416;
          res.setHeader("content-range", `bytes */${entry.nbytes}`);
          res.end();
          return;
        }
        // RFC 9110 If-Range mismatch -> return full 200 (never compressed for shards!)
        if (ifRangeHeader && ifRangeHeader.trim() !== entry.etag) {
          rec.status = 200;
          rec.uncompressedBytes = entry.nbytes;
          res.statusCode = 200;
          res.setHeader("content-length", String(entry.nbytes));
          if (method === "HEAD") { res.end(); return; }
          if (entry.kind === "buffer") {
            rec.sentBytes = await writePacedBuffer(req, res, entry.buf, shouldShape ? profile : NETWORK_PROFILES.unthrottled);
          } else {
            rec.sentBytes = await streamPacedVirtualOrFile(req, res, entry, 0, entry.nbytes - 1, shouldShape ? profile : NETWORK_PROFILES.unthrottled);
          }
          return;
        }

        const { start, end } = parsedRange;
        const len = end - start + 1;
        rec.status = 206;
        rec.uncompressedBytes = len;
        res.statusCode = 206;
        res.setHeader("content-range", `bytes ${start}-${end}/${entry.nbytes}`);
        res.setHeader("content-length", String(len));
        if (method === "HEAD") { res.end(); return; }
        if (entry.kind === "buffer") {
          rec.sentBytes = await writePacedBuffer(req, res, entry.buf.subarray(start, end + 1), shouldShape ? profile : NETWORK_PROFILES.unthrottled);
        } else {
          rec.sentBytes = await streamPacedVirtualOrFile(req, res, entry, start, end, shouldShape ? profile : NETWORK_PROFILES.unthrottled);
        }
        return;
      }

      // Whole-file GET/HEAD: optionally serve pre-compressed .br (NEVER on Range shards!)
      const allowBrNow = entry.brAllowed && !isRangeShardPath(pathname) && acceptsEncoding(aeHeader, "br");
      if (allowBrNow && (brCache.has(pathname) || entry.brFilePath)) {
        const brBuf = brCache.get(pathname);
        const brLen = brBuf ? brBuf.byteLength : fs.statSync(entry.brFilePath).size;
        rec.status = 200;
        rec.contentEncoding = "br";
        rec.uncompressedBytes = entry.nbytes;
        res.statusCode = 200;
        res.setHeader("content-encoding", "br");
        res.setHeader("vary", "Accept-Encoding");
        res.setHeader("content-length", String(brLen));
        if (method === "HEAD") { res.end(); return; }
        if (brBuf) {
          rec.sentBytes = await writePacedBuffer(req, res, brBuf, shouldShape ? profile : NETWORK_PROFILES.unthrottled);
        } else {
          const fakeEntry = { kind: "file", filePath: entry.brFilePath };
          rec.sentBytes = await streamPacedVirtualOrFile(req, res, fakeEntry, 0, brLen - 1, shouldShape ? profile : NETWORK_PROFILES.unthrottled);
        }
        return;
      }

      // Uncompressed whole-file 200
      rec.status = 200;
      rec.uncompressedBytes = entry.nbytes;
      res.statusCode = 200;
      res.setHeader("content-length", String(entry.nbytes));
      if (method === "HEAD") { res.end(); return; }
      if (entry.kind === "buffer") {
        rec.sentBytes = await writePacedBuffer(req, res, entry.buf, shouldShape ? profile : NETWORK_PROFILES.unthrottled);
      } else {
        rec.sentBytes = await streamPacedVirtualOrFile(req, res, entry, 0, entry.nbytes - 1, shouldShape ? profile : NETWORK_PROFILES.unthrottled);
      }
    } catch {
      if (!res.headersSent && !res.destroyed) {
        res.statusCode = 500;
        res.end();
      }
    } finally {
      if (rangeSlotActive) inFlightRanges = Math.max(0, inFlightRanges - 1);
      const endMs = performance.now();
      rec.aborted = Boolean(req.destroyed || res.stream?.aborted);
      rec.endMs = round(endMs, 3);
      rec.rttMs = round(endMs - startMs, 3);
    }
  }

  const useHttp2 = Boolean(tlsCreds && !opts.http1);
  const server = useHttp2
    ? http2.createSecureServer({ key: tlsCreds.key, cert: tlsCreds.cert, allowHTTP1: true }, (req, res) => {
        void handleRequest(req, res);
      })
    : http.createServer((req, res) => {
        void handleRequest(req, res);
      });

  const activeSessions = new Set();
  if (useHttp2) {
    server.on("session", sess => {
      activeSessions.add(sess);
      sess.on("close", () => activeSessions.delete(sess));
    });
  }

  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  const protocol = useHttp2 ? "https" : "http";
  const baseUrl = `${protocol}://127.0.0.1:${port}/`;

  return {
    baseUrl,
    port,
    protocol,
    useHttp2,
    wasmMeta,
    fsq1Meta,
    lutMeta,
    scaleRingMeta: scaleRing?.meta || null,
    getWasmBrSizes() {
      const out = {};
      for (const p of [
        "/wasm/vpack-core/vpack_core_bg.wasm",
        "/wasm/vpack-sharded/vpack_sharded_bg.wasm",
        "/wasm/vpack-enc/vpack_enc_bg.wasm",
        "/wasm/vpack-core/vpack_core.js",
        "/wasm/vpack-enc/vpack_enc.js",
      ]) {
        const e = routes.get(p);
        if (e) {
          out[p] = { rawBytes: e.nbytes, brBytes: brCache.has(p) ? brCache.get(p).byteLength : null };
        }
      }
      return out;
    },
    setProfile(name) {
      activeProfile = { ...NETWORK_PROFILES[name] };
      pacer.reset();
    },
    resetLog() {
      requestLog = [];
      multiRangeViolations = [];
      maxInFlightRanges = 0;
      pacer.reset();
    },
    getLog() {
      return {
        profile: activeProfile,
        maxInFlightRanges,
        multiRangeViolations: [...multiRangeViolations],
        requests: [...requestLog],
      };
    },
    async close() {
      for (const sess of activeSessions) {
        try { sess.destroy(); } catch {}
      }
      if (typeof server.closeAllConnections === "function") server.closeAllConnections();
      await new Promise(resolve => server.close(resolve));
    },
  };
}

// ---------------------------------------------------------------------------
// `serve.py` Subprocess Helper (for WebGPU Top-R & mapAsync failover)
// ---------------------------------------------------------------------------

async function startServePy(python, extraArgs) {
  const proc = spawn(python, [SERVE_PY, "--port", "0", ...extraArgs], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  let stderr = "";
  proc.stderr.on("data", c => { stderr += c.toString(); });
  const lines = createInterface({ input: proc.stdout });
  const { value } = await lines[Symbol.asyncIterator]().next();
  if (!value || !/^VPack search ready at http:\/\/127\.0\.0\.1:/.test(value)) {
    proc.kill("SIGINT");
    throw new Error(`serve.py failed: stdout=${value} stderr=${stderr}`);
  }
  const url = value.split(" ").pop();
  return {
    url,
    proc,
    getStderr: () => stderr,
    async close() {
      lines.close();
      if (proc.exitCode === null && proc.signalCode === null) {
        const done = once(proc, "exit");
        proc.kill("SIGINT");
        await done;
      }
    },
  };
}

// ---------------------------------------------------------------------------
// Shared Golden & Tier-1 Verification Evaluators
// ---------------------------------------------------------------------------

function checkGoldenResults(golden, denseResults, hybridResults) {
  let denseExactOrder = 0;
  let hybridExactOrder = 0;
  let worstDenseScoreDiff = 0;
  let worstHybridScoreDiff = 0;
  let minDenseSetOverlap = 10;
  let minHybridSetOverlap = 10;
  let snippetsBitExact = 0;
  let nprobeMismatches = 0;
  const denseSwaps = [];
  const hybridSwaps = [];
  const snippetMismatches = [];

  for (let i = 0; i < golden.queries.length; i++) {
    const g = golden.queries[i];
    const d = denseResults[i];
    const h = hybridResults[i];
    if (d.nprobeUsed !== g.nprobe_auto_dense) nprobeMismatches += 1;
    if (h.nprobeUsed !== g.nprobe_auto_hybrid) nprobeMismatches += 1;

    const dSet = new Set(d.ids);
    const dOverlap = g.expected_dense_top10_ids.filter(id => dSet.has(id)).length;
    if (dOverlap < minDenseSetOverlap) minDenseSetOverlap = dOverlap;
    const dById = new Map(d.ids.map((id, k) => [id, d.scores[k]]));
    for (let k = 0; k < 10; k++) {
      const sc = dById.get(g.expected_dense_top10_ids[k]);
      if (sc !== undefined) {
        const diff = Math.abs(sc - g.expected_dense_top10_scores[k]);
        if (diff > worstDenseScoreDiff) worstDenseScoreDiff = diff;
      }
    }
    if (JSON.stringify(d.ids) === JSON.stringify(g.expected_dense_top10_ids)) {
      denseExactOrder += 1;
    } else {
      denseSwaps.push(i);
    }

    const hSet = new Set(h.ids);
    const hOverlap = g.expected_hybrid_top10_ids.filter(id => hSet.has(id)).length;
    if (hOverlap < minHybridSetOverlap) minHybridSetOverlap = hOverlap;
    const hById = new Map(h.ids.map((id, k) => [id, h.scores[k]]));
    for (let k = 0; k < 10; k++) {
      const sc = hById.get(g.expected_hybrid_top10_ids[k]);
      if (sc !== undefined) {
        const diff = Math.abs(sc - g.expected_hybrid_top10_scores[k]);
        if (diff > worstHybridScoreDiff) worstHybridScoreDiff = diff;
      }
    }
    if (JSON.stringify(h.ids) === JSON.stringify(g.expected_hybrid_top10_ids)) {
      hybridExactOrder += 1;
    } else {
      hybridSwaps.push(i);
    }

    const top3IdsMatch = JSON.stringify(h.ids.slice(0, 3)) === JSON.stringify(g.expected_hybrid_top10_ids.slice(0, 3));
    const top3SnipMatch = JSON.stringify(h.snippetsTop3) === JSON.stringify(g.expected_top3_snippets);
    if (top3IdsMatch && top3SnipMatch) {
      snippetsBitExact += 1;
    } else {
      snippetMismatches.push({ q: i, top3IdsMatch, top3SnipMatch });
    }
  }

  const n = golden.queries.length;
  return {
    queriesChecked: n,
    denseMinSetOverlap: minDenseSetOverlap,
    denseExactOrder,
    denseSwaps,
    worstDenseScoreDiff: Number(worstDenseScoreDiff.toExponential(4)),
    hybridMinSetOverlap: minHybridSetOverlap,
    hybridExactOrder,
    hybridSwaps,
    worstHybridScoreDiff: Number(worstHybridScoreDiff.toExponential(4)),
    nprobeMismatches,
    snippetsBitExact,
    snippetMismatches,
    pass:
      minDenseSetOverlap === 10 &&
      minHybridSetOverlap === 10 &&
      nprobeMismatches === 0 &&
      snippetsBitExact === n &&
      worstDenseScoreDiff <= 0.002,
  };
}

function checkTier1Parity(parityData, embeddings) {
  let worstCosFp32 = 1.0;
  let worstAbsFp32 = 0.0;
  let worstCosSimI16 = 1.0;
  let worstAbsSimI16 = 0.0;
  let zeroNormExactZero = false;
  let dimMismatches = 0;
  const perQuery = [];

  for (let i = 0; i < parityData.queries.length; i++) {
    const ref = parityData.queries[i];
    const got = embeddings[i];
    if (got.dim !== ref.outputDim) dimMismatches += 1;
    if (ref.l2Norm === 0) {
      zeroNormExactZero = got.embedding.every(v => v === 0);
      perQuery.push({ idx: i, zeroNorm: true, exactZero: zeroNormExactZero, encodeMs: got.encodeMs });
      continue;
    }
    const cosFp32 = cosineSim(got.embedding, ref.embeddingF32);
    const absFp32 = maxAbsDiff(got.embedding, ref.embeddingF32);
    if (cosFp32 < worstCosFp32) worstCosFp32 = cosFp32;
    if (absFp32 > worstAbsFp32) worstAbsFp32 = absFp32;

    let cosSim = null;
    let absSim = null;
    if (Array.isArray(ref.embeddingSimI16)) {
      cosSim = cosineSim(got.embedding, ref.embeddingSimI16);
      absSim = maxAbsDiff(got.embedding, ref.embeddingSimI16);
      if (cosSim < worstCosSimI16) worstCosSimI16 = cosSim;
      if (absSim > worstAbsSimI16) worstAbsSimI16 = absSim;
    }
    perQuery.push({
      idx: i,
      seqLen: ref.tokenIds.length,
      cosFp32: Number(cosFp32.toFixed(9)),
      maxAbsFp32: Number(absFp32.toExponential(3)),
      maxAbsSimI16: absSim !== null ? Number(absSim.toExponential(3)) : null,
      encodeMs: got.encodeMs,
    });
  }

  return {
    queriesChecked: parityData.queries.length,
    dimMismatches,
    zeroNormExactZero,
    minCosVsFp32: Number(worstCosFp32.toFixed(9)),
    maxAbsVsFp32: Number(worstAbsFp32.toExponential(3)),
    minCosVsSimI16: Number(worstCosSimI16.toFixed(9)),
    maxAbsVsSimI16: Number(worstAbsSimI16.toExponential(3)),
    perQuery,
    pass: dimMismatches === 0 && zeroNormExactZero && worstCosFp32 >= 0.9999 && worstAbsFp32 <= 2e-4,
  };
}

function summarizeBatchSamples(samples, B) {
  const s = summarizeMs(samples);
  const perQueryMs = s.p50Ms > 0 ? round(s.p50Ms / B, 4) : null;
  const qps = s.p50Ms > 0 ? round((B * 1000.0) / s.p50Ms, 1) : null;
  return {
    requested_B: B,
    admitted_B: B,
    observed_active_B: B,
    ...s,
    perQueryP50Ms: perQueryMs,
    qps,
  };
}

// Helper: run an async block while applying a CDP override to BOTH the page AND all Dedicated Workers
// (keeping worker CDP sessions attached until `restoreParams` is sent, since detach clears overrides!).
async function withCdpOverride(context, page, cdp, method, enableParams, restoreParams, fn) {
  const attached = [];
  await cdp.send(method, enableParams);
  for (const w of page.workers()) {
    try {
      const wCdp = await context.newCDPSession(w);
      if (method.startsWith("Network.")) await wCdp.send("Network.enable").catch(() => {});
      await wCdp.send(method, enableParams);
      attached.push(wCdp);
    } catch {
      // Chromium build propagates this domain from the page session directly.
    }
  }
  try {
    return await fn(attached.length);
  } finally {
    await cdp.send(method, restoreParams).catch(() => {});
    for (const wCdp of attached) {
      await wCdp.send(method, restoreParams).catch(() => {});
      await wCdp.detach().catch(() => {});
    }
  }
}

// ---------------------------------------------------------------------------
// Pass A: Playwright Chromium (COOP/COEP OFF)
// ---------------------------------------------------------------------------

async function runPassA({ chromium, opts, cdn, golden, parityData, tmpRoot, recordPeakRss }) {
  console.log("\n=== [Pass A] Chromium (COOP/COEP OFF) ===");
  const result = {
    pass: "pass_a_chromium_coop_off",
    coopCoepIsolated: false,
    crossOriginIsolated: null,
    httpProtocol: cdn.useHttp2 ? "h2" : "http/1.1",
    brotliSafety: null,
    tier1Parity: null,
    tier1Speed: null,
    tier1CpuThrottle4x: null,
    modeA: null,
    modeB20kExtraCodecs: {},
    modeBSample: null,
    modeBScale149m: null,
    warmOpfsReload: null,
    cdpPerformanceMetrics: null,
    chromeProcessRss: null,
    measureUserAgentSpecificMemory: { skipped: true, reason: "COOP/COEP disabled (crossOriginIsolated=false)" },
    pageErrors: [],
    consoleErrors: [],
  };

  const launchArgs = ["--enable-gpu"];
  if (cdn.useHttp2) launchArgs.push("--ignore-certificate-errors");
  const browser = await chromium.launch({ channel: "chrome", args: launchArgs });
  try {
    const context = await browser.newContext({ ignoreHTTPSErrors: true });
    const page = await context.newPage();
    page.on("pageerror", err => result.pageErrors.push(err.message));
    page.on("console", msg => {
      if (msg.type() === "error") result.consoleErrors.push(msg.text());
    });

    const cdp = await context.newCDPSession(page);
    await cdp.send("Performance.enable");

    cdn.setProfile("unthrottled");
    await page.goto(`${cdn.baseUrl}__blank__`, { waitUntil: "domcontentloaded" });

    // 1. Assert crossOriginIsolated === false (never call measureUserAgentSpecificMemory in Pass A!)
    const coi = await page.evaluate(() => window.crossOriginIsolated);
    result.crossOriginIsolated = coi;
    assert.equal(coi, false, `Pass A expected crossOriginIsolated=false, got ${coi}`);

    // 2. Verify Brotli safety on whole-file vs Range shard GETs directly in browser
    cdn.resetLog();
    const brCheck = await page.evaluate(async ({ hasFsq1, hasLut, hasBundle, hasWasm }) => {
      const out = {};
      if (hasWasm) {
        const r = await fetch("/wasm/vpack-core/vpack_core_bg.wasm");
        out.wasmStatus = r.status;
        await r.arrayBuffer();
      }
      if (hasFsq1) {
        const r = await fetch("/models/tier1.fsq1");
        out.fsq1Status = r.status;
        await r.arrayBuffer();
      }
      if (hasLut) {
        const r = await fetch("/models/tier0_lut.fslut");
        out.lutStatus = r.status;
        await r.arrayBuffer();
      }
      if (hasBundle) {
        for (const fn of ["ivf_rslm.clusters.bin", "sparse.postings.bin", "text.frames.bin"]) {
          const rRange = await fetch(`/bundle/${fn}`, { headers: { Range: "bytes=0-63" } });
          out[`range_${fn}`] = {
            status: rRange.status,
            contentEncoding: rRange.headers.get("content-encoding"),
            contentRange: rRange.headers.get("content-range"),
          };
          await rRange.arrayBuffer();
        }
      }
      return out;
    }, {
      hasFsq1: Boolean(opts.fsq1),
      hasLut: Boolean(opts.lut),
      hasBundle: Boolean(opts.bundle),
      hasWasm: Boolean(cdn.wasmMeta.wasmUrl),
    });
    const brLog = cdn.getLog().requests;
    const fsq1Req = brLog.find(r => r.path === "/models/tier1.fsq1");
    const lutReq = brLog.find(r => r.path === "/models/tier0_lut.fslut");
    const wasmReq = brLog.find(r => r.path === "/wasm/vpack-core/vpack_core_bg.wasm");
    const shardReqs = brLog.filter(r => isRangeShardPath(r.path));
    result.brotliSafety = {
      wasmBrServed: wasmReq?.contentEncoding === "br",
      wasmWireBytes: wasmReq?.sentBytes ?? null,
      wasmRawBytes: wasmReq?.uncompressedBytes ?? null,
      fsq1BrServed: fsq1Req?.contentEncoding === "br",
      fsq1WireBytes: fsq1Req?.sentBytes ?? null,
      fsq1RawBytes: fsq1Req?.uncompressedBytes ?? null,
      lutBrServed: lutReq ? lutReq.contentEncoding === "br" : null,
      shardRequestsCompressed: shardReqs.filter(r => r.contentEncoding !== null).length,
      shardStatus206Count: shardReqs.filter(r => r.status === 206).length,
      httpVersionObserved: wasmReq?.httpVersion || null,
      details: brCheck,
      pass:
        (!opts.wasmDir || wasmReq?.contentEncoding === "br") &&
        (!opts.fsq1 || !cdn.fsq1Meta?.brBytes || fsq1Req?.contentEncoding === "br") &&
        shardReqs.every(r => r.contentEncoding === null && r.status === 206),
    };
    console.log("[Pass A] brotliSafety:", JSON.stringify({
      pass: result.brotliSafety.pass,
      httpVersion: result.brotliSafety.httpVersionObserved,
      wasmBr: result.brotliSafety.wasmBrServed,
      fsq1Br: result.brotliSafety.fsq1BrServed,
      fsq1WireMB: result.brotliSafety.fsq1WireBytes ? round(result.brotliSafety.fsq1WireBytes / 1e6, 2) : null,
    }));

    // 3. Tier-1 Parity & Speed (S=16, S=32, Wave 1B mangrove query, B in {1,2,4,8,16}) + 4x CPU throttle
    if (opts.fsq1 && opts.parity && cdn.wasmMeta.encWasmJsUrl) {
      const t1Eval = await page.evaluate(async ({ parityQueries, encMeta, fsq1Url, fsq1Etag, baselineQuery, batchSizes, warmup, iters }) => {
        const { createSearchClient } = await import("/vpack.js");
        const client = createSearchClient();
        const loadRes = await client.loadTier1Encoder({
          encWasmJsUrl: encMeta.encWasmJsUrl,
          encWasmUrl: encMeta.encWasmUrl,
          fsq1Url,
          etag: fsq1Etag,
        });
        const parityEmbeddings = [];
        for (const pq of parityQueries) {
          const enc = await client.encodeTier1({ text: pq.query });
          parityEmbeddings.push({ dim: enc.dim, encodeMs: enc.encodeMs, embedding: Array.from(enc.embedding) });
        }

        // Exact token-ID benchmarks inside Dedicated Worker (bench_worker.js) so S=16, S=32, and baseline query
        // are timed cleanly across B in {1,2,4,8,16} using encodeIds / encodeBatchIds, AND also via search_worker.js!
        const bw = new Worker("/__chaos/bench_worker.js", { type: "module" });
        let bwId = 0;
        const bwCall = (type, payload) => new Promise((res, rej) => {
          const id = ++bwId;
          const onMsg = ev => {
            if (ev.data.id !== id) return;
            bw.removeEventListener("message", onMsg);
            if (ev.data.ok) res(ev.data.result);
            else rej(new Error(ev.data.error));
          };
          bw.addEventListener("message", onMsg);
          bw.postMessage({ id, type, payload });
        });
        await bwCall("init_enc", { encWasmJsUrl: encMeta.encWasmJsUrl, encWasmUrl: encMeta.encWasmUrl, fsq1Url });
        const tokInfo = await bwCall("tokenize_text", { text: baselineQuery });
        const seqBench = await bwCall("bench_enc_ids", { seqLens: [16, 32], batchSizes, warmup, iters });
        const baseBenchIds = await bwCall("bench_enc_ids", {
          seqLens: [tokInfo.length],
          batchSizes,
          warmup,
          iters,
          tokenIdsOverride: tokInfo.tokenIds,
        });

        // Also time real `search_worker.js` `encodeTier1` (includes WordPiece tokenize + postMessage!)
        const workerTextBench = {};
        for (let w = 0; w < warmup; w++) await client.encodeTier1({ text: baselineQuery });
        for (const B of batchSizes) {
          const wall = [], inner = [];
          const textsBatch = Array.from({ length: B }, () => baselineQuery);
          for (let it = 0; it < iters; it++) {
            const t0 = performance.now();
            const r = B === 1
              ? await client.encodeTier1({ text: baselineQuery })
              : await client.encodeTier1({ textsBatch });
            wall.push(performance.now() - t0);
            inner.push(r.encodeMs);
          }
          workerTextBench["B=" + B] = { wall, inner };
        }

        // Exact S=16 and S=32 via `search_worker.js` `encodeTier1({ tokenIds })` (B=1)
        const s16Tok = Uint32Array.from({ length: 16 }, (_, i) => i === 0 ? 101 : i === 15 ? 102 : 2100 + i * 73);
        const s32Tok = Uint32Array.from({ length: 32 }, (_, i) => i === 0 ? 101 : i === 31 ? 102 : 2100 + i * 73);
        const workerB1Seq = {};
        for (const [label, tok] of [["S=16", s16Tok], ["S=32", s32Tok]]) {
          for (let w = 0; w < warmup; w++) await client.encodeTier1({ tokenIds: tok });
          const wall = [], inner = [];
          for (let it = 0; it < iters; it++) {
            const t0 = performance.now();
            const r = await client.encodeTier1({ tokenIds: tok });
            wall.push(performance.now() - t0);
            inner.push(r.encodeMs);
          }
          workerB1Seq[label] = { wall, inner };
        }

        // Keep client & bw on window for the 4x CPU throttle step right after
        window.__t1Client = client;
        window.__t1Bw = bw;
        window.__t1BwCall = bwCall;
        window.__t1Toks = { s16: Array.from(s16Tok), s32: Array.from(s32Tok), baselineLen: tokInfo.length, baselineIds: tokInfo.tokenIds };
        return { loadRes, parityEmbeddings, tokInfo, seqBench, baseBenchIds, workerTextBench, workerB1Seq };
      }, {
        parityQueries: parityData.queries,
        encMeta: cdn.wasmMeta,
        fsq1Url: cdn.fsq1Meta.url,
        fsq1Etag: cdn.fsq1Meta.etag,
        baselineQuery: WAVE1B_QUERY,
        batchSizes: BATCH_SIZES,
        warmup: opts.warmup,
        iters: opts.iters,
      });

      result.tier1Parity = checkTier1Parity(parityData, t1Eval.parityEmbeddings);
      const fmtSeq = rawByB => Object.fromEntries(
        BATCH_SIZES.map(B => [`B=${B}`, summarizeBatchSamples(rawByB[`B=${B}`], B)]),
      );
      result.tier1Speed = {
        loadMs: t1Eval.loadRes.loadMs,
        baselineQuery: WAVE1B_QUERY,
        baselineQuerySeqLen: t1Eval.tokInfo.length,
        directWorkerEncodeBatchIds: {
          "S=16": fmtSeq(t1Eval.seqBench["S=16"]),
          "S=32": fmtSeq(t1Eval.seqBench["S=32"]),
          baselineQuery: fmtSeq(t1Eval.baseBenchIds[`S=${t1Eval.tokInfo.length}`]),
        },
        searchWorkerEncodeTextBaseline: Object.fromEntries(
          BATCH_SIZES.map(B => [`B=${B}`, {
            requested_B: B,
            admitted_B: B,
            observed_active_B: B,
            wall: summarizeMs(t1Eval.workerTextBench[`B=${B}`].wall),
            workerInner: summarizeMs(t1Eval.workerTextBench[`B=${B}`].inner),
            qpsWall: round((B * 1000) / summarizeMs(t1Eval.workerTextBench[`B=${B}`].wall).p50Ms, 1),
          }]),
        ),
        searchWorkerB1TokenIds: {
          "S=16": {
            wall: summarizeMs(t1Eval.workerB1Seq["S=16"].wall),
            workerInner: summarizeMs(t1Eval.workerB1Seq["S=16"].inner),
          },
          "S=32": {
            wall: summarizeMs(t1Eval.workerB1Seq["S=32"].wall),
            workerInner: summarizeMs(t1Eval.workerB1Seq["S=32"].inner),
          },
        },
      };

      // CDP 4x CPU Throttling: Chromium returns "Operation is only supported for pages, not workers"
      // on Dedicated Worker CDP targets, so we measure identical single-threaded vpack-enc.wasm
      // directly on the page main thread (rate=1 vs rate=4) to verify true ~4x throttling!
      await page.evaluate(() => {
        window.__t1Client?.close();
        window.__t1Bw?.terminate();
        delete window.__t1Client;
        delete window.__t1Bw;
        delete window.__t1BwCall;
      });
      await page.evaluate(async ({ encMeta, fsq1Url }) => {
        const mod = await import(encMeta.encWasmJsUrl);
        await mod.default({ module_or_path: encMeta.encWasmUrl });
        const raw = new Uint8Array(await (await fetch(fsq1Url)).arrayBuffer());
        window.__mainEnc = mod.Tier1EncoderHandle.fromFsq1Bytes(raw, undefined);
      }, { encMeta: cdn.wasmMeta, fsq1Url: cdn.fsq1Meta.url });

      const runMainEnc = async () => page.evaluate(({ baselineQuery, warmup, iters }) => {
        const enc = window.__mainEnc;
        const { s16, s32 } = window.__t1Toks;
        const out = new Float32Array(256);
        const s16Arr = Uint32Array.from(s16);
        const s32Arr = Uint32Array.from(s32);
        const measure = fn => {
          for (let w = 0; w < warmup; w++) fn();
          const samples = [];
          for (let it = 0; it < iters; it++) {
            const t0 = performance.now();
            fn();
            samples.push(performance.now() - t0);
          }
          return samples;
        };
        return {
          "S=16": measure(() => enc.encodeIds(s16Arr, out)),
          "S=32": measure(() => enc.encodeIds(s32Arr, out)),
          baselineQuery: measure(() => enc.encodeText(baselineQuery, out)),
        };
      }, { baselineQuery: WAVE1B_QUERY, warmup: opts.warmup, iters: opts.iters });

      const mainUnthrRaw = await runMainEnc();
      await cdp.send("Emulation.setCPUThrottlingRate", { rate: 4 });
      let mainThrRaw;
      try {
        mainThrRaw = await runMainEnc();
      } finally {
        await cdp.send("Emulation.setCPUThrottlingRate", { rate: 1 }).catch(() => {});
        await page.evaluate(() => {
          window.__mainEnc?.free();
          delete window.__mainEnc;
          delete window.__t1Toks;
        });
      }

      const mainUnthrS32 = summarizeMs(mainUnthrRaw["S=32"]);
      const thrS32 = summarizeMs(mainThrRaw["S=32"]);
      const thrS16 = summarizeMs(mainThrRaw["S=16"]);
      const thrBase = summarizeMs(mainThrRaw.baselineQuery);
      result.tier1CpuThrottle4x = {
        rate: 4,
        executionContext: "page_main_thread",
        note: "Chromium CDP Emulation.setCPUThrottlingRate rejects Dedicated Worker targets ('Operation is only supported for pages, not workers'); measured directly on page main thread with identical single-threaded vpack-enc.wasm (rate=1 vs rate=4).",
        mainThreadRate1Baseline: {
          "S=16": summarizeMs(mainUnthrRaw["S=16"]),
          "S=32": mainUnthrS32,
          baselineQuery: summarizeMs(mainUnthrRaw.baselineQuery),
        },
        observedSlowdownRatioS32: mainUnthrS32.p50Ms > 0 ? round(thrS32.p50Ms / mainUnthrS32.p50Ms, 2) : null,
        "S=16": { wall: thrS16 },
        "S=32": { wall: thrS32 },
        baselineQuery: { wall: thrBase },
        passBaselineLe60ms: thrBase.p50Ms <= 60.0,
        passS16Le60ms: thrS16.p50Ms <= 60.0,
        passS32Le60ms: thrS32.p50Ms <= 60.0,
      };
      console.log("[Pass A] Tier-1:", JSON.stringify({
        parityPass: result.tier1Parity.pass,
        minCos: result.tier1Parity.minCosVsFp32,
        maxAbsFp32: result.tier1Parity.maxAbsVsFp32,
        s16B1Ms: result.tier1Speed.searchWorkerB1TokenIds["S=16"].wall.p50Ms,
        s32B1Ms: result.tier1Speed.searchWorkerB1TokenIds["S=32"].wall.p50Ms,
        mangroveB1Ms: result.tier1Speed.searchWorkerEncodeTextBaseline["B=1"].wall.p50Ms,
        thr4xRatio: result.tier1CpuThrottle4x.observedSlowdownRatioS32,
        thr4xMangroveMs: thrBase.p50Ms,
        thr4xS32Ms: thrS32.p50Ms,
      }));
    }

    // 4. Mode A (50K FiQA offline osq_4b + sparse + Tier-1) paired ABBA vs scalar JS
    if (opts.modeAVpack && cdn.wasmMeta.wasmJsUrl) {
      const refData = opts.modeARef ? JSON.parse(await readFile(opts.modeARef, "utf8")) : null;
      let qFlatArr;
      if (opts.modeAQueries) {
        const qb = await readFile(opts.modeAQueries);
        qFlatArr = Array.from(new Float32Array(qb.buffer, qb.byteOffset, qb.byteLength / 4));
      } else if (refData) {
        qFlatArr = refData.queries.flat();
      } else {
        throw new Error("--mode-a-vpack requires --mode-a-queries or --mode-a-ref");
      }
      const signs256 = getFwhtSignsFromPython(opts.python, 256, 2026);

      // 4a. Verify Case 1 (streaming-ordered) & Case 2 (relocated Range) streaming Split-OSQ-4b + sparse hybrid
      const modeAStream = await page.evaluate(async ({
        wasmMeta, hasStream, hasSparse, hasFsq1, fsq1Etag, queries, batchSizes, warmup, iters,
      }) => {
        const { createSearchClient } = await import("/vpack.js");
        const cases = {};
        const targets = [["case2_relocated_range", "/mode-a/fiqa_50k.vpack"]];
        if (hasStream) targets.unshift(["case1_stream_ordered", "/mode-a/fiqa_50k.stream.vpack"]);
        for (const [label, url] of targets) {
          const c = createSearchClient();
          const init = await c.initOffline({
            wasmJsUrl: wasmMeta.wasmJsUrl,
            wasmUrl: wasmMeta.wasmUrl,
            vpackUrl: url,
            sparseUrl: hasSparse && label === "case2_relocated_range" ? "/mode-a/sparse.bin" : null,
            streamingSplitOsq: true,
          });
          let t1 = null;
          let hybridSample = null;
          const workerDenseWall = {};
          const workerDenseInner = {};
          if (label === "case2_relocated_range") {
            const q0 = Float32Array.from(queries[0]);
            for (let w = 0; w < warmup; w++) await c.search({ queryVec: q0, topK: 10, mode: "dense" });
            for (const B of batchSizes) {
              const wall = [], inner = [];
              const flat = new Float32Array(B * 256);
              for (let b = 0; b < B; b++) flat.set(queries[b % queries.length], b * 256);
              for (let it = 0; it < iters; it++) {
                const t0 = performance.now();
                const r = B === 1
                  ? await c.search({ queryVec: Float32Array.from(queries[0]), topK: 10, mode: "dense" })
                  : await c.search({ queriesBatch: { vecsFlat: new Float32Array(flat), batchSize: B }, topK: 10, mode: "dense" });
                wall.push(performance.now() - t0);
                inner.push(r.timingMs.denseScan);
              }
              workerDenseWall["B=" + B] = wall;
              workerDenseInner["B=" + B] = inner;
            }
            if (hasSparse) {
              const hr = await c.search({
                text: "term42 term120 term512 term900",
                queryVec: Float32Array.from(queries[0]),
                topK: 10,
                mode: "hybrid",
              });
              hybridSample = { count: hr.count, modeUsed: hr.modeUsed, timingMs: hr.timingMs };
            }
            if (hasFsq1) {
              t1 = await c.loadTier1Encoder({
                encWasmJsUrl: wasmMeta.encWasmJsUrl,
                encWasmUrl: wasmMeta.encWasmUrl,
                fsq1Url: "/models/tier1.fsq1",
                etag: fsq1Etag,
              });
            }
          }
          const st = await c.stats();
          c.close();
          cases[label] = {
            streamingSplitOsq: init.streamingSplitOsq,
            unpackPeakRatioEst: init.unpackPeakRatioEst,
            coldBytes: init.coldBytes,
            initMs: init.initMs,
            sparseKind: init.sparseKind,
            steadyRamBytes: init.denseMeta?.steadyRamBytes ?? null,
            tier1LoadMs: t1?.loadMs ?? null,
            hybridSample,
            workerDenseWall,
            workerDenseInner,
            queriesServed: st.queriesServed,
          };
        }
        return cases;
      }, {
        wasmMeta: cdn.wasmMeta,
        hasStream: Boolean(opts.modeAStreamVpack),
        hasSparse: Boolean(opts.modeASparse),
        hasFsq1: Boolean(opts.fsq1),
        fsq1Etag: cdn.fsq1Meta?.etag || null,
        queries: refData ? refData.queries.slice(0, 16) : Array.from({ length: 16 }, (_, i) => qFlatArr.slice(i * 256, (i + 1) * 256)),
        batchSizes: BATCH_SIZES,
        warmup: opts.warmup,
        iters: opts.iters,
      });

      // 4b. Paired ABBA inside same Dedicated Worker (scalar JS vs fromVpackBytes WASM vs Split-OSQ-4b WASM)
      const abbaRaw = await page.evaluate(async ({
        wasmMeta, signs, qFlatArr, refIds, refScores, batchSizes, warmup, iters, hasStream,
      }) => {
        const bw = new Worker("/__chaos/bench_worker.js", { type: "module" });
        let bwId = 0;
        const call = (type, payload) => new Promise((res, rej) => {
          const id = ++bwId;
          const onMsg = ev => {
            if (ev.data.id !== id) return;
            bw.removeEventListener("message", onMsg);
            if (ev.data.ok) res(ev.data.result);
            else rej(new Error(ev.data.error));
          };
          bw.addEventListener("message", onMsg);
          bw.postMessage({ id, type, payload });
        });
        await call("init_core", { wasmJsUrl: wasmMeta.wasmJsUrl, wasmUrl: wasmMeta.wasmUrl });
        const meta = await call("load_vpack", {
          vpackUrl: "/mode-a/fiqa_50k.vpack",
          streamVpackUrl: hasStream ? "/mode-a/fiqa_50k.stream.vpack" : null,
          signs,
        });
        const abba = await call("run_abba", {
          queriesFlat: qFlatArr,
          batchSizes,
          warmup,
          iters,
          refIds,
          refScores,
          topK: 10,
        });
        bw.terminate();
        return { meta, abba };
      }, {
        wasmMeta: cdn.wasmMeta,
        signs: signs256,
        qFlatArr,
        refIds: refData?.expectedIds || null,
        refScores: refData?.expectedScores || null,
        batchSizes: BATCH_SIZES,
        warmup: opts.warmup,
        iters: opts.iters,
        hasStream: Boolean(opts.modeAStreamVpack),
      });

      const abbaByBatch = {};
      for (const B of BATCH_SIZES) {
        const key = `B=${B}`;
        const cell = abbaRaw.abba.byBatch[key];
        const js = summarizeBatchSamples(cell.jsSamples, B);
        const wasm = summarizeBatchSamples(cell.wasmSamples, B);
        const split = cell.splitSamples ? summarizeBatchSamples(cell.splitSamples, B) : null;
        const workerWall = modeAStream.case2_relocated_range?.workerDenseWall?.[key]
          ? summarizeBatchSamples(modeAStream.case2_relocated_range.workerDenseWall[key], B)
          : null;
        abbaByBatch[key] = {
          requested_B: B,
          admitted_B: B,
          observed_active_B: B,
          scalarJs: js,
          wasmFull: wasm,
          wasmSplitOsq4b: split,
          searchWorkerSplitOsq4bWall: workerWall,
          speedupWasmFullVsJs: wasm.p50Ms > 0 ? round(js.p50Ms / wasm.p50Ms, 2) : null,
          speedupSplitOsq4bVsJs: split && split.p50Ms > 0 ? round(js.p50Ms / split.p50Ms, 2) : null,
          speedupWorkerWallVsJs: workerWall && workerWall.p50Ms > 0 ? round(js.p50Ms / workerWall.p50Ms, 2) : null,
        };
      }
      const c2 = modeAStream.case2_relocated_range;
      const c1 = modeAStream.case1_stream_ordered;
      result.modeA = {
        rows: abbaRaw.meta.rows,
        dim: abbaRaw.meta.dim,
        codec: abbaRaw.meta.codec,
        source: refData?.source || "custom",
        streamingCases: {
          case1_stream_ordered: c1 ? {
            streamingSplitOsq: c1.streamingSplitOsq,
            unpackPeakRatioEst: c1.unpackPeakRatioEst,
            coldBytes: c1.coldBytes,
            initMs: c1.initMs,
            steadyRamBytes: c1.steadyRamBytes,
          } : null,
          case2_relocated_range: c2 ? {
            streamingSplitOsq: c2.streamingSplitOsq,
            unpackPeakRatioEst: c2.unpackPeakRatioEst,
            coldBytes: c2.coldBytes,
            initMs: c2.initMs,
            sparseKind: c2.sparseKind,
            steadyRamBytes: c2.steadyRamBytes,
            tier1LoadMs: c2.tier1LoadMs,
            hybridSample: c2.hybridSample,
          } : null,
        },
        parity: abbaRaw.abba.parity,
        abbaByBatch,
        minSpeedupWasmFull: Math.min(...BATCH_SIZES.map(B => abbaByBatch[`B=${B}`].speedupWasmFullVsJs)),
        minSpeedupSplitOsq4b: opts.modeAStreamVpack
          ? Math.min(...BATCH_SIZES.map(B => abbaByBatch[`B=${B}`].speedupSplitOsq4bVsJs))
          : null,
        minSpeedupWorkerWall: Math.min(...BATCH_SIZES.map(B => abbaByBatch[`B=${B}`].speedupWorkerWallVsJs)),
      };
      console.log("[Pass A] Mode A 50K osq_4b:", JSON.stringify({
        parityWorstSplit: abbaRaw.abba.parity.worstSplitVsRef,
        parityWorstWasm: abbaRaw.abba.parity.worstWasmVsRef,
        splitIdMiss: abbaRaw.abba.parity.splitIdMiss,
        peakRatioC1: c1?.unpackPeakRatioEst,
        peakRatioC2: c2?.unpackPeakRatioEst,
        b1JsMs: abbaByBatch["B=1"].scalarJs.p50Ms,
        b1WasmFullMs: abbaByBatch["B=1"].wasmFull.p50Ms,
        b1SplitMs: abbaByBatch["B=1"].wasmSplitOsq4b?.p50Ms,
        minSpeedupWasmFull: result.modeA.minSpeedupWasmFull,
        minSpeedupSplitOsq4b: result.modeA.minSpeedupSplitOsq4b,
      }));
    }

    // 4c. Optional 20K pq4d_c16 & gw1b_fwht WASM vs scalar JS paired ABBA
    if (opts.benchQueries && cdn.wasmMeta.wasmJsUrl && (opts.benchPq4d || opts.benchGw1b)) {
      const bqBuf = await readFile(opts.benchQueries);
      const bqArr = Array.from(new Float32Array(bqBuf.buffer, bqBuf.byteOffset, bqBuf.byteLength / 4));
      const bRefs = opts.benchRefs ? JSON.parse(await readFile(opts.benchRefs, "utf8")) : {};
      const signs256 = getFwhtSignsFromPython(opts.python, 256, 2026);
      for (const [label, flag, url] of [
        ["pq4d_c16", opts.benchPq4d, "/bench/pq4d_20k.vpack"],
        ["gw1b_fwht", opts.benchGw1b, "/bench/gw1b_20k.vpack"],
      ]) {
        if (!flag) continue;
        const r = await page.evaluate(async ({ wasmMeta, url, signs, bqArr, ref, batchSizes, warmup, iters }) => {
          const bw = new Worker("/__chaos/bench_worker.js", { type: "module" });
          let bwId = 0;
          const call = (type, payload) => new Promise((res, rej) => {
            const id = ++bwId;
            const onMsg = ev => {
              if (ev.data.id !== id) return;
              bw.removeEventListener("message", onMsg);
              if (ev.data.ok) res(ev.data.result);
              else rej(new Error(ev.data.error));
            };
            bw.addEventListener("message", onMsg);
            bw.postMessage({ id, type, payload });
          });
          await call("init_core", { wasmJsUrl: wasmMeta.wasmJsUrl, wasmUrl: wasmMeta.wasmUrl });
          const meta = await call("load_vpack", { vpackUrl: url, signs });
          const abba = await call("run_abba", {
            queriesFlat: bqArr,
            batchSizes,
            warmup,
            iters,
            refIds: ref?.expectedIds || null,
            refScores: ref?.expectedScores || null,
            topK: 10,
          });
          bw.terminate();
          return { meta, abba };
        }, {
          wasmMeta: cdn.wasmMeta,
          url,
          signs: signs256,
          bqArr,
          ref: bRefs[label] || null,
          batchSizes: BATCH_SIZES,
          warmup: opts.warmup,
          iters: opts.iters,
        });
        const byB = {};
        for (const B of BATCH_SIZES) {
          const cell = r.abba.byBatch[`B=${B}`];
          const js = summarizeBatchSamples(cell.jsSamples, B);
          const wasm = summarizeBatchSamples(cell.wasmSamples, B);
          byB[`B=${B}`] = {
            requested_B: B,
            admitted_B: B,
            observed_active_B: B,
            scalarJs: js,
            wasm,
            speedup: wasm.p50Ms > 0 ? round(js.p50Ms / wasm.p50Ms, 2) : null,
            speedupFromMean: wasm.meanMs > 0 ? round(js.meanMs / wasm.meanMs, 2) : null,
            timerFloorNote: wasm.p50Ms === 0 ? "WASM p50 fell below 0.1 ms COOP-OFF performance.now() coarsening; use mean or B=16" : null,
          };
        }
        result.modeB20kExtraCodecs[label] = {
          rows: r.meta.rows,
          dim: r.meta.dim,
          parity: r.abba.parity,
          abbaByBatch: byB,
        };
      }
    }

    // 5. Mode B — sample_range_bundle (20/20 golden + cold start RTT rounds under wifi50 + wifi50/lte15)
    if (opts.bundle && golden && cdn.wasmMeta.wasmJsUrl) {
      cdn.setProfile("wifi50");
      cdn.resetLog();
      const sampleInit = await page.evaluate(async ({ wasmMeta }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient();
        const init = await c.initRange({
          wasmJsUrl: wasmMeta.wasmJsUrl,
          wasmUrl: wasmMeta.wasmUrl,
          manifestUrl: "/bundle/range_manifest.json",
          baseUrl: "/bundle/",
          autoLoadTier1: false,
          cacheOverrides: { disableOpfs: false },
        });
        await c.evictCache({ scope: "all", clearPinnedMeta: true });
        c.close();
        return init;
      }, { wasmMeta: cdn.wasmMeta });

      // True cold start after clearing OPFS in a fresh client
      cdn.resetLog();
      const sampleCold = await page.evaluate(async ({ wasmMeta }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient();
        const init = await c.initRange({
          wasmJsUrl: wasmMeta.wasmJsUrl,
          wasmUrl: wasmMeta.wasmUrl,
          manifestUrl: "/bundle/range_manifest.json",
          baseUrl: "/bundle/",
          autoLoadTier1: false,
          cacheOverrides: { disableOpfs: false },
        });
        window.__sampleClient = c;
        return init;
      }, { wasmMeta: cdn.wasmMeta });
      // Verify GET /__chaos/request-log endpoint returns matching log over HTTP
      const coldLog = await page.evaluate(async () => (await fetch("/__chaos/request-log")).json());
      const bundleReqs = coldLog.requests.filter(r => r.path.startsWith("/bundle/"));
      const serverColdRounds = computeRttRounds(bundleReqs);
      const serverColdWireBytes = bundleReqs.reduce((s, r) => s + r.sentBytes, 0);

      // 20/20 golden queries (unthrottled for exact parity)
      cdn.setProfile("unthrottled");
      cdn.resetLog();
      const goldenRun = await page.evaluate(async ({ queries }) => {
        const c = window.__sampleClient;
        const denseResults = [];
        const hybridResults = [];
        for (const q of queries) {
          const d = await c.search({
            queryVec: Float32Array.from(q.query_vec_256d_unit),
            topK: 10,
            mode: "dense",
            fetchTexts: false,
          });
          denseResults.push({ ids: Array.from(d.ids), scores: Array.from(d.scores), nprobeUsed: d.rangeTelemetry.nprobeUsed });
          const h = await c.search({
            text: q.query_text,
            queryVec: Float32Array.from(q.query_vec_256d_unit),
            topK: 10,
            denseCandK: 100,
            sparseCandK: 100,
            mode: "hybrid",
            fetchTexts: true,
          });
          hybridResults.push({
            ids: Array.from(h.ids),
            scores: Array.from(h.scores),
            snippetsTop3: h.texts.slice(0, 3),
            nprobeUsed: h.rangeTelemetry.nprobeUsed,
            tel: h.rangeTelemetry,
          });
        }
        const st = await c.stats();
        return { denseResults, hybridResults, stats: st };
      }, { queries: golden.queries });
      const gLog = cdn.getLog();
      const goldenCheck = checkGoldenResults(golden, goldenRun.denseResults, goldenRun.hybridResults);

      // wifi50 cold-LRU 2-RTT on sample_range_bundle (20 queries)
      cdn.setProfile("wifi50");
      cdn.resetLog();
      const sampleWifi = await page.evaluate(async ({ queries }) => {
        const c = window.__sampleClient;
        const rtt1 = [], total = [], r1Bytes = [], r2Bytes = [], r1Gets = [], r2Gets = [];
        for (const q of queries) {
          await c.evictCache({ scope: "lru" });
          const h = await c.search({
            text: q.query_text,
            queryVec: Float32Array.from(q.query_vec_256d_unit),
            topK: 10,
            mode: "hybrid",
            fetchTexts: true,
          });
          rtt1.push(h.timingMs.encode + h.timingMs.rtt1Fetch + h.timingMs.denseScan + h.timingMs.sparseScan + h.timingMs.fusion);
          total.push(h.timingMs.total);
          r1Bytes.push(h.rangeTelemetry.rtt1TotalBytes);
          r2Bytes.push(h.rangeTelemetry.rtt2TextBytes);
          r1Gets.push(h.rangeTelemetry.rtt1Gets);
          r2Gets.push(h.rangeTelemetry.rtt2Gets);
        }
        c.close();
        delete window.__sampleClient;
        return { rtt1, total, r1Bytes, r2Bytes, r1Gets, r2Gets };
      }, { queries: golden.queries });

      result.modeBSample = {
        initialBackendBeforeClear: sampleInit.cacheBackend,
        coldStart: {
          cacheBackend: sampleCold.cacheBackend,
          workerStartupRttRounds: sampleCold.startupRttRounds,
          serverObservedRttRounds: serverColdRounds,
          coldStartBytesWorker: sampleCold.coldStartBytes,
          coldStartWireBytesServer: serverColdWireBytes,
          initMsWifi50: sampleCold.initMs,
          headCalls: coldLog.requests.filter(r => r.method === "HEAD").length,
          multiRangeViolations: coldLog.multiRangeViolations.length,
        },
        golden: goldenCheck,
        goldenNetworkDiscipline: {
          headCalls: gLog.requests.filter(r => r.method === "HEAD").length,
          multiRangeViolations: gLog.multiRangeViolations.length,
        },
        wifi50ColdLru: {
          rtt1RankedIds: summarizeMs(sampleWifi.rtt1),
          total2RttSnippets: summarizeMs(sampleWifi.total),
          rtt1TotalKiB: summarizeScalar(sampleWifi.r1Bytes.map(b => b / 1024)),
          rtt2TextKiB: summarizeScalar(sampleWifi.r2Bytes.map(b => b / 1024)),
          rtt1Gets: summarizeScalar(sampleWifi.r1Gets, 1),
          rtt2Gets: summarizeScalar(sampleWifi.r2Gets, 1),
        },
        crossEngineFingerprint: {
          denseIds: goldenRun.denseResults.map(r => r.ids),
          hybridIds: goldenRun.hybridResults.map(r => r.ids),
          snippetsTop3: goldenRun.hybridResults.map(r => r.snippetsTop3),
        },
      };
      console.log("[Pass A] Mode B sample:", JSON.stringify({
        goldenPass: goldenCheck.pass,
        denseOrder: `${goldenCheck.denseExactOrder}/20`,
        hybridOrder: `${goldenCheck.hybridExactOrder}/20`,
        snippets: `${goldenCheck.snippetsBitExact}/20`,
        coldRounds: serverColdRounds,
        wifi50Rtt1P95: result.modeBSample.wifi50ColdLru.rtt1RankedIds.p95Ms,
        wifi50TotalP95: result.modeBSample.wifi50ColdLru.total2RttSnippets.p95Ms,
      }));
    }

    // 6. Mode B — 1.49M Scale Mock CDN (cold start, wifi50, B in {1,2,4,8,16}, CDP cross-check, lte15)
    if (opts.scaleBundle && cdn.wasmMeta.wasmJsUrl) {
      const sqBuf = await readFile(path.join(opts.scaleBundle, "scale_queries_256x256.f32"));
      const sqFlat = new Float32Array(sqBuf.buffer, sqBuf.byteOffset, sqBuf.byteLength / 4);
      const scaleVecs = Array.from({ length: 64 }, (_, i) => Array.from(sqFlat.subarray(i * 256, (i + 1) * 256)));
      const scaleTexts = golden ? golden.queries.map(q => q.query_text) : [WAVE1B_QUERY];

      // Clear any previous OPFS entries first in a clean context
      const sCtx = await browser.newContext({ ignoreHTTPSErrors: true });
      const sPage = await sCtx.newPage();
      sPage.on("pageerror", err => result.pageErrors.push(`[scale] ${err.message}`));
      const sCdp = await sCtx.newCDPSession(sPage);
      await sCdp.send("Network.enable");
      cdn.setProfile("unthrottled");
      await sPage.goto(`${cdn.baseUrl}__blank__`, { waitUntil: "domcontentloaded" });
      // Ensure clean OPFS
      await sPage.evaluate(async () => {
        try {
          const root = await navigator.storage.getDirectory();
          await root.removeEntry("vpack_cache_v1", { recursive: true }).catch(() => {});
        } catch {}
      });

      // Cold start under wifi50
      cdn.setProfile("wifi50");
      cdn.resetLog();
      const coldWifi = await sPage.evaluate(async ({ wasmMeta }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient();
        const init = await c.initRange({
          wasmJsUrl: wasmMeta.wasmJsUrl,
          wasmUrl: wasmMeta.wasmUrl,
          manifestUrl: "/scale-bundle/range_manifest.json",
          baseUrl: "/scale-bundle/",
          autoLoadTier1: false,
          cacheOverrides: { disableOpfs: false },
        });
        window.__scaleClient = c;
        return init;
      }, { wasmMeta: cdn.wasmMeta });
      const scLog = cdn.getLog();
      const scReqs = scLog.requests.filter(r => r.path.startsWith("/scale-bundle/"));
      const scWasmReqs = scLog.requests.filter(r => r.path.startsWith("/wasm/"));
      const scMetaWire = scReqs.reduce((s, r) => s + r.sentBytes, 0);
      const scWasmWire = scWasmReqs.reduce((s, r) => s + r.sentBytes, 0);
      const scColdRounds = computeRttRounds(scReqs);

      // Load Tier-1 encoder unthrottled so we don't wait for 10.75 MB download inside the benchmark loop
      cdn.setProfile("unthrottled");
      if (opts.fsq1 && cdn.wasmMeta.encWasmJsUrl) {
        await sPage.evaluate(async ({ wasmMeta, fsq1Url, fsq1Etag }) => {
          await window.__scaleClient.loadTier1Encoder({
            encWasmJsUrl: wasmMeta.encWasmJsUrl,
            encWasmUrl: wasmMeta.encWasmUrl,
            fsq1Url,
            etag: fsq1Etag,
          });
        }, { wasmMeta: cdn.wasmMeta, fsq1Url: cdn.fsq1Meta.url, fsq1Etag: cdn.fsq1Meta.etag });
      }

      // wifi50 B=1 Tier-0 (sparse-only) & Tier-1 (real text encode + hybrid 2-RTT) + B in {1,2,4,8,16}
      cdn.setProfile("wifi50");
      cdn.resetLog();
      const wifiBench = await sPage.evaluate(async ({ scaleVecs, scaleTexts, warmup, iters, hasTier1, batchSizes }) => {
        const c = window.__scaleClient;
        const runSingle = async (idx, opts) => {
          await c.evictCache({ scope: "lru" });
          const t0 = performance.now();
          const r = await c.search(opts);
          const wallMs = performance.now() - t0;
          const rtt1Ms = r.timingMs.encode + r.timingMs.rtt1Fetch + r.timingMs.denseScan + r.timingMs.sparseScan + r.timingMs.fusion;
          return {
            wallMs,
            rtt1Ms,
            totalMs: r.timingMs.total,
            encodeMs: r.timingMs.encode,
            rtt1FetchMs: r.timingMs.rtt1Fetch,
            rtt2FetchMs: r.timingMs.rtt2Fetch,
            textDecodeMs: r.timingMs.textDecode,
            count: r.count,
            textsLen: r.texts ? r.texts.length : 0,
            tel: r.rangeTelemetry,
          };
        };

        // Tier-0 sparse-only B=1
        const t0Rows = [];
        for (let i = 0; i < warmup + iters; i++) {
          const text = scaleTexts[i % scaleTexts.length];
          const row = await runSingle(i, { text, topK: 10, forceTier: 0, mode: "sparse", fetchTexts: true });
          if (i >= warmup) t0Rows.push(row);
        }

        // Tier-1 Hybrid B=1 (with real Tier-1 encodeText if loaded, else explicit 256D queryVec)
        const t1Rows = [];
        for (let i = 0; i < warmup + iters; i++) {
          const text = scaleTexts[i % scaleTexts.length];
          const payload = hasTier1
            ? { text, topK: 10, mode: "hybrid", fetchTexts: true }
            : { text, queryVec: Float32Array.from(scaleVecs[i % scaleVecs.length]), topK: 10, mode: "hybrid", fetchTexts: true };
          const row = await runSingle(i, payload);
          if (i >= warmup) t1Rows.push(row);
        }

        // Batch grid B in {1,2,4,8,16} (pre-encoded 256D vecs + text so network concurrency & maxParallelRanges=16 are isolated)
        const batchGrid = {};
        for (const B of batchSizes) {
          const nRuns = B === 1 ? iters : B <= 4 ? Math.min(iters, 10) : Math.min(iters, 6);
          const nWarm = B <= 4 ? warmup : 1;
          const rows = [];
          for (let i = 0; i < nWarm + nRuns; i++) {
            await c.evictCache({ scope: "lru" });
            const flat = new Float32Array(B * 256);
            const texts = [];
            for (let b = 0; b < B; b++) {
              const qi = (i * B + b) % scaleVecs.length;
              flat.set(scaleVecs[qi], b * 256);
              texts.push(scaleTexts[qi % scaleTexts.length]);
            }
            const t0 = performance.now();
            const r = B === 1
              ? await c.search({ text: texts[0], queryVec: flat, topK: 10, mode: "hybrid", fetchTexts: true })
              : await c.search({ queriesBatch: { texts, vecsFlat: flat, batchSize: B }, topK: 10, mode: "hybrid", fetchTexts: true });
            const wallMs = performance.now() - t0;
            const rtt1Ms = r.timingMs.encode + r.timingMs.rtt1Fetch + r.timingMs.denseScan + r.timingMs.sparseScan + r.timingMs.fusion;
            if (i >= nWarm) {
              rows.push({
                requestedB: r.requestedB,
                admittedB: r.admittedB,
                observedActiveB: r.observedActiveB,
                wallMs,
                rtt1Ms,
                totalMs: r.timingMs.total,
                tel: r.rangeTelemetry,
              });
            }
          }
          batchGrid["B=" + B] = rows;
        }
        return { t0Rows, t1Rows, batchGrid };
      }, {
        scaleVecs,
        scaleTexts,
        warmup: opts.warmup,
        iters: opts.iters,
        hasTier1: Boolean(opts.fsq1 && cdn.wasmMeta.encWasmJsUrl),
        batchSizes: BATCH_SIZES,
      });
      const wifiLog = cdn.getLog();

      // Cross-check wifi50 against CDP Network.emulateNetworkConditions
      cdn.setProfile("unthrottled");
      let cdpNetWorkerSessions = 0;
      const cdpWifiRows = await withCdpOverride(
        sCtx, sPage, sCdp,
        "Network.emulateNetworkConditions",
        { offline: false, latency: 30, downloadThroughput: 6_250_000, uploadThroughput: 6_250_000 },
        { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 },
        async nWorkers => {
          cdpNetWorkerSessions = nWorkers;
          return sPage.evaluate(async ({ scaleTexts, warmup, hasTier1, scaleVecs }) => {
            const c = window.__scaleClient;
            const rows = [];
            for (let i = 0; i < warmup + 10; i++) {
              await c.evictCache({ scope: "lru" });
              const text = scaleTexts[i % scaleTexts.length];
              const payload = hasTier1
                ? { text, topK: 10, mode: "hybrid", fetchTexts: true }
                : { text, queryVec: Float32Array.from(scaleVecs[i % scaleVecs.length]), topK: 10, mode: "hybrid", fetchTexts: true };
              const r = await c.search(payload);
              const rtt1Ms = r.timingMs.encode + r.timingMs.rtt1Fetch + r.timingMs.denseScan + r.timingMs.sparseScan + r.timingMs.fusion;
              if (i >= warmup) rows.push({ rtt1Ms, totalMs: r.timingMs.total });
            }
            return rows;
          }, { scaleTexts, warmup: opts.warmup, hasTier1: Boolean(opts.fsq1 && cdn.wasmMeta.encWasmJsUrl), scaleVecs });
        },
      );

      // lte15 (15 Mbps / 60 ms RTT): queries + cold-start timing
      cdn.setProfile("lte15");
      const lteRows = await sPage.evaluate(async ({ scaleTexts, hasTier1, scaleVecs }) => {
        const c = window.__scaleClient;
        const t0 = [], t1 = [];
        let timeouts = 0;
        for (let i = 0; i < 12; i++) {
          try {
            await c.evictCache({ scope: "lru" });
            const r0 = await c.search({ text: scaleTexts[i % scaleTexts.length], topK: 10, forceTier: 0, mode: "sparse", fetchTexts: true });
            const r0Rtt1 = r0.timingMs.encode + r0.timingMs.rtt1Fetch + r0.timingMs.sparseScan;
            if (i >= 2) t0.push({ rtt1Ms: r0Rtt1, totalMs: r0.timingMs.total });

            await c.evictCache({ scope: "lru" });
            const p1 = hasTier1
              ? { text: scaleTexts[i % scaleTexts.length], topK: 10, mode: "hybrid", fetchTexts: true }
              : { text: scaleTexts[i % scaleTexts.length], queryVec: Float32Array.from(scaleVecs[i % scaleVecs.length]), topK: 10, mode: "hybrid", fetchTexts: true };
            const r1 = await c.search(p1);
            const r1Rtt1 = r1.timingMs.encode + r1.timingMs.rtt1Fetch + r1.timingMs.denseScan + r1.timingMs.sparseScan + r1.timingMs.fusion;
            if (i >= 2) t1.push({ rtt1Ms: r1Rtt1, totalMs: r1.timingMs.total });
          } catch (err) {
            if (err.code === "FETCH_TIMEOUT" || err.name === "TimeoutError") timeouts += 1;
            else throw err;
          }
        }
        await c.evictCache({ scope: "all", clearPinnedMeta: true });
        c.close();
        delete window.__scaleClient;
        return { t0, t1, timeouts };
      }, { scaleTexts, hasTier1: Boolean(opts.fsq1 && cdn.wasmMeta.encWasmJsUrl), scaleVecs });

      // lte15 cold-start initRange (1.49M)
      const lteCold = await sPage.evaluate(async ({ wasmMeta }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient();
        try {
          const init = await c.initRange({
            wasmJsUrl: wasmMeta.wasmJsUrl,
            wasmUrl: wasmMeta.wasmUrl,
            manifestUrl: "/scale-bundle/range_manifest.json",
            baseUrl: "/scale-bundle/",
            autoLoadTier1: false,
            cacheOverrides: { disableOpfs: true },
          });
          return { ok: true, initMs: init.initMs, coldStartBytes: init.coldStartBytes };
        } catch (err) {
          return { ok: false, error: err.message, code: err.code || null };
        } finally {
          c.close();
        }
      }, { wasmMeta: cdn.wasmMeta });

      // Sample RSS & heap before closing scale context
      const rssNow = await collectChromeRss(browser);
      result.chromeProcessRss = rssNow;
      recordPeakRss(rssNow.totalChromeRssBytes + process.memoryUsage().rss);
      const { metrics } = await cdp.send("Performance.getMetrics");
      const mMap = Object.fromEntries(metrics.map(m => [m.name, m.value]));
      result.cdpPerformanceMetrics = {
        JSHeapUsedSize: mMap.JSHeapUsedSize ?? null,
        JSHeapUsedMiB: mMap.JSHeapUsedSize != null ? round(mMap.JSHeapUsedSize / ONE_MIB, 2) : null,
        JSHeapTotalSize: mMap.JSHeapTotalSize ?? null,
        JSHeapTotalMiB: mMap.JSHeapTotalSize != null ? round(mMap.JSHeapTotalSize / ONE_MIB, 2) : null,
      };
      await sCtx.close();

      const fmtRows = rows => ({
        rtt1RankedIds: summarizeMs(rows.map(r => r.rtt1Ms)),
        total2RttSnippets: summarizeMs(rows.map(r => r.totalMs)),
        encodeMs: summarizeMs(rows.map(r => r.encodeMs ?? 0)),
        rtt1FetchMs: summarizeMs(rows.map(r => r.rtt1FetchMs ?? 0)),
        rtt2FetchMs: summarizeMs(rows.map(r => r.rtt2FetchMs ?? 0)),
        textDecodeMs: summarizeMs(rows.map(r => r.textDecodeMs ?? 0)),
        rtt1DenseKiB: summarizeScalar(rows.map(r => (r.tel?.rtt1DenseBytes ?? 0) / 1024)),
        rtt1SparseKiB: summarizeScalar(rows.map(r => (r.tel?.rtt1SparseBytes ?? 0) / 1024)),
        rtt1TotalKiB: summarizeScalar(rows.map(r => (r.tel?.rtt1TotalBytes ?? 0) / 1024)),
        rtt2TextKiB: summarizeScalar(rows.map(r => (r.tel?.rtt2TextBytes ?? 0) / 1024)),
        rtt1Gets: summarizeScalar(rows.map(r => r.tel?.rtt1Gets ?? 0), 1),
        rtt2Gets: summarizeScalar(rows.map(r => r.tel?.rtt2Gets ?? 0), 1),
        minDecodedSnippets: Math.min(...rows.map(r => r.textsLen ?? 0)),
      });

      const batchOut = {};
      for (const B of BATCH_SIZES) {
        const rows = wifiBench.batchGrid[`B=${B}`];
        const tot = summarizeMs(rows.map(r => r.totalMs));
        const r1 = summarizeMs(rows.map(r => r.rtt1Ms));
        const r1Gets = summarizeScalar(rows.map(r => r.tel.rtt1Gets), 1);
        batchOut[`B=${B}`] = {
          requested_B: B,
          admitted_B: rows[0]?.admittedB ?? B,
          observed_active_B: rows[0]?.observedActiveB ?? B,
          rtt1RankedIds: r1,
          total2RttSnippets: tot,
          qps2Rtt: tot.p50Ms > 0 ? round((B * 1000) / tot.p50Ms, 2) : null,
          rtt1Gets: r1Gets,
          rtt2Gets: summarizeScalar(rows.map(r => r.tel.rtt2Gets), 1),
          rtt1TotalKiB: summarizeScalar(rows.map(r => r.tel.rtt1TotalBytes / 1024)),
          rtt2TextKiB: summarizeScalar(rows.map(r => r.tel.rtt2TextBytes / 1024)),
          clampNote: r1Gets.max > 16
            ? `range_client pools ${r1Gets.max} single-Range GETs through maxParallelRanges=16 concurrent sockets`
            : "all single-Range GETs fit within maxParallelRanges=16",
        };
      }

      const wifiT0 = fmtRows(wifiBench.t0Rows);
      const wifiT1 = fmtRows(wifiBench.t1Rows);
      result.modeBScale149m = {
        scaleProfile: cdn.scaleRingMeta ? {
          numDocs: cdn.scaleRingMeta.numDocs,
          nlist: cdn.scaleRingMeta.nlist,
          virtualClustersBytes: cdn.scaleRingMeta.virtualClustersBytes,
          virtualTextFramesBytes: cdn.scaleRingMeta.virtualTextFramesBytes,
        } : null,
        coldStartWifi50: {
          cacheBackend: coldWifi.cacheBackend,
          workerStartupRttRounds: coldWifi.startupRttRounds,
          serverObservedRttRounds: scColdRounds,
          coldStartMetaBytes: scMetaWire,
          coldStartWasmBrBytes: scWasmWire,
          coldStartTotalBytes: scMetaWire + scWasmWire,
          coldStartTotalDecimalMB: round((scMetaWire + scWasmWire) / 1e6, 3),
          initMs: coldWifi.initMs,
          headCalls: scLog.requests.filter(r => r.method === "HEAD").length,
          multiRangeViolations: scLog.multiRangeViolations.length,
        },
        wifi50ServerShaped: {
          maxInFlightRangesObserved: wifiLog.maxInFlightRanges,
          multiRangeViolations: wifiLog.multiRangeViolations.length,
          tier0Sparse: wifiT0,
          tier1Hybrid: wifiT1,
          batchGridHybridPreEncoded: batchOut,
        },
        wifi50CdpCrossCheck: {
          note: "CDP Network.emulateNetworkConditions(latency=30, downloadThroughput=6250000)",
          attachedWorkerSessions: cdpNetWorkerSessions,
          tier1Hybrid: {
            rtt1RankedIds: summarizeMs(cdpWifiRows.map(r => r.rtt1Ms)),
            total2RttSnippets: summarizeMs(cdpWifiRows.map(r => r.totalMs)),
          },
        },
        lte15ServerShaped: {
          coldStart: lteCold,
          timeouts: lteRows.timeouts,
          tier0Sparse: {
            rtt1RankedIds: summarizeMs(lteRows.t0.map(r => r.rtt1Ms)),
            total2RttSnippets: summarizeMs(lteRows.t0.map(r => r.totalMs)),
          },
          tier1Hybrid: {
            rtt1RankedIds: summarizeMs(lteRows.t1.map(r => r.rtt1Ms)),
            total2RttSnippets: summarizeMs(lteRows.t1.map(r => r.totalMs)),
          },
        },
      };
      console.log("[Pass A] Mode B 1.49M scale:", JSON.stringify({
        coldMB: result.modeBScale149m.coldStartWifi50.coldStartTotalDecimalMB,
        coldRounds: scColdRounds,
        wifi50MaxInFlight: wifiLog.maxInFlightRanges,
        t0Rtt1P95: wifiT0.rtt1RankedIds.p95Ms,
        t0TotalP95: wifiT0.total2RttSnippets.p95Ms,
        t1Rtt1P95: wifiT1.rtt1RankedIds.p95Ms,
        t1TotalP95: wifiT1.total2RttSnippets.p95Ms,
        t1Rtt1KiBP50: wifiT1.rtt1TotalKiB.p50,
        t1Rtt1KiBP95: wifiT1.rtt1TotalKiB.p95,
        t1Rtt2KiBP50: wifiT1.rtt2TextKiB.p50,
        cdpT1TotalP50: result.modeBScale149m.wifi50CdpCrossCheck.tier1Hybrid.total2RttSnippets.p50Ms,
        lteColdMs: lteCold.ok ? lteCold.initMs : lteCold.error,
        lteT1TotalP95: result.modeBScale149m.lte15ServerShaped.tier1Hybrid.total2RttSnippets.p95Ms,
        lteTimeouts: lteRows.timeouts,
      }));
    }

    if (!result.chromeProcessRss) {
      const rssNow = await collectChromeRss(browser);
      result.chromeProcessRss = rssNow;
      recordPeakRss(rssNow.totalChromeRssBytes + process.memoryUsage().rss);
    }
  } finally {
    cdn.setProfile("unthrottled");
    await browser.close();
  }

  // 7. Warm OPFS full-page reload startup (< 150 ms, 0 startup asset whole GETs!)
  if (opts.bundle && golden && cdn.wasmMeta.wasmJsUrl) {
    const userDataDir = await mkdtemp(path.join(tmpRoot, "opfs-reload-"));
    const reloadArgs = ["--enable-gpu"];
    if (cdn.useHttp2) reloadArgs.push("--ignore-certificate-errors");
    const ctx = await chromium.launchPersistentContext(userDataDir, {
      channel: "chrome",
      headless: true,
      ignoreHTTPSErrors: true,
      args: reloadArgs,
    });
    try {
      const page = await ctx.newPage();
      cdn.setProfile("unthrottled");
      await page.goto(`${cdn.baseUrl}__blank__`, { waitUntil: "domcontentloaded" });
      const cold = await page.evaluate(async ({ wasmMeta, q0 }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient();
        const init = await c.initRange({
          wasmJsUrl: wasmMeta.wasmJsUrl,
          wasmUrl: wasmMeta.wasmUrl,
          manifestUrl: "/bundle/range_manifest.json",
          baseUrl: "/bundle/",
          autoLoadTier1: false,
          cacheOverrides: { disableOpfs: false },
        });
        await c.search({
          text: q0.query_text,
          queryVec: Float32Array.from(q0.query_vec_256d_unit),
          topK: 10,
          mode: "hybrid",
          fetchTexts: true,
        });
        const st = await c.stats();
        c.close();
        return { init, wholeGets: st.cache.wholeGets };
      }, { wasmMeta: cdn.wasmMeta, q0: golden.queries[0] });

      await sleep(200); // Allow OPFS sync handles to flush & release before full-page reload
      await page.reload({ waitUntil: "domcontentloaded" });

      // Measure warm reload under unthrottled AND wifi50
      const measureWarm = async profileName => {
        cdn.setProfile(profileName);
        cdn.resetLog();
        const warm = await page.evaluate(async ({ wasmMeta, q0 }) => {
          const { createSearchClient } = await import("/vpack.js");
          const c = createSearchClient();
          const t0 = performance.now();
          const init = await c.initRange({
            wasmJsUrl: wasmMeta.wasmJsUrl,
            wasmUrl: wasmMeta.wasmUrl,
            manifestUrl: "/bundle/range_manifest.json",
            baseUrl: "/bundle/",
            autoLoadTier1: false,
            cacheOverrides: { disableOpfs: false },
          });
          const wallMs = performance.now() - t0;
          const r0 = await c.search({
            text: q0.query_text,
            queryVec: Float32Array.from(q0.query_vec_256d_unit),
            topK: 10,
            mode: "hybrid",
            fetchTexts: true,
          });
          const st = await c.stats();
          c.close();
          return { init, wallMs: Number(wallMs.toFixed(3)), wholeGets: st.cache.wholeGets, r0Tel: r0.rangeTelemetry };
        }, { wasmMeta: cdn.wasmMeta, q0: golden.queries[0] });
        const log = cdn.getLog().requests;
        const metaGets = log.filter(r => r.path.startsWith("/bundle/") && r.path.endsWith(".bin")).length;
        return {
          cacheBackend: warm.init.cacheBackend,
          startupRttRounds: warm.init.startupRttRounds,
          initMs: warm.init.initMs,
          wallMs: warm.wallMs,
          workerWholeGets: warm.wholeGets,
          serverMetaBinGets: metaGets,
          q0Rtt1Gets: warm.r0Tel.rtt1Gets,
          q0Rtt2Gets: warm.r0Tel.rtt2Gets,
          q0CacheHits: warm.r0Tel.cacheHits,
        };
      };

      const warmUnthr = await measureWarm("unthrottled");
      await sleep(200);
      await page.reload({ waitUntil: "domcontentloaded" });
      const warmWifi = await measureWarm("wifi50");

      result.warmOpfsReload = {
        coldBackend: cold.init.cacheBackend,
        coldWholeGets: cold.wholeGets,
        coldInitMs: cold.init.initMs,
        warmUnthrottled: warmUnthr,
        warmWifi50: warmWifi,
        pass:
          cold.init.cacheBackend === "opfs" &&
          warmUnthr.cacheBackend === "opfs" &&
          warmUnthr.workerWholeGets === 0 &&
          warmUnthr.serverMetaBinGets === 0 &&
          warmUnthr.q0Rtt1Gets === 0 &&
          warmUnthr.q0Rtt2Gets === 0 &&
          warmUnthr.initMs < 150 &&
          warmWifi.workerWholeGets === 0 &&
          warmWifi.serverMetaBinGets === 0 &&
          warmWifi.initMs < 150,
      };
      console.log("[Pass A] warmOpfsReload:", JSON.stringify({
        pass: result.warmOpfsReload.pass,
        warmUnthrMs: warmUnthr.initMs,
        warmWifi50Ms: warmWifi.initMs,
        metaGets: warmUnthr.serverMetaBinGets,
      }));
    } finally {
      cdn.setProfile("unthrottled");
      await ctx.close();
      await rm(userDataDir, { recursive: true, force: true });
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// Pass B: Playwright Chromium (COOP/COEP ON)
// ---------------------------------------------------------------------------

async function measureIsolatedTabMemory(browser, cdn, setupFn, setupArg, recordPeakRss, blankRendererRssMiB = null) {
  const context = await browser.newContext({ ignoreHTTPSErrors: true });
  try {
    const page = await context.newPage();
    const cdp = await context.newCDPSession(page);
    await cdp.send("Network.enable");
    const cdpReqs = new Map();
    cdp.on("Network.requestWillBeSent", ev => cdpReqs.set(ev.requestId, { url: ev.request.url, encoded: 0 }));
    cdp.on("Network.loadingFinished", ev => {
      const r = cdpReqs.get(ev.requestId);
      if (r) r.encoded = ev.encodedDataLength;
    });

    cdn.setProfile("unthrottled");
    cdn.resetLog();
    await page.goto(`${cdn.baseUrl}__blank__`, { waitUntil: "domcontentloaded" });
    const coi = await page.evaluate(() => window.crossOriginIsolated);
    assert.equal(coi, true, `Pass B expected crossOriginIsolated=true, got ${coi}`);

    const info = setupFn ? await page.evaluate(setupFn, setupArg) : null;
    const serverLog = cdn.getLog().requests;

    const wasmMem = setupFn ? await readWasmMemory(page) : null;

    const rss = await collectChromeRss(browser);
    recordPeakRss(rss.totalChromeRssBytes + process.memoryUsage().rss);

    const uaMem = await readUaMemory(page);

    let cdpWireBytes = 0;
    for (const r of cdpReqs.values()) {
      if (r.url.startsWith("http")) cdpWireBytes += r.encoded;
    }
    const serverWireBytes = serverLog.reduce((s, r) => s + r.sentBytes, 0);
    const wholeAssets = serverLog
      .filter(r => !r.rangeHeader && r.path !== "/__blank__" && r.path !== "/__chaos/wasm_mem_probe.js")
      .map(r => (r.path === "/__chaos/mem_probed_worker.js" ? { ...r, path: "/search_worker.js" } : r));
    const serverStartupWireBytes = wholeAssets.reduce((s, r) => s + r.sentBytes, 0);
    const isTier1Asset = p => p.includes("vpack-enc") || p.includes("vpack_enc") || p === "/models/tier1.fsq1";
    const coldTier0WireBytes = wholeAssets.filter(r => !isTier1Asset(r.path)).reduce((s, r) => s + r.sentBytes, 0);
    const asyncTier1WireBytes = wholeAssets.filter(r => isTier1Asset(r.path)).reduce((s, r) => s + r.sentBytes, 0);

    return {
      crossOriginIsolated: coi,
      info,
      wireBytes: {
        serverTotalWireBytes: serverWireBytes,
        serverTotalDecimalMB: round(serverWireBytes / 1e6, 3),
        serverWholeAssetWireBytes: serverStartupWireBytes,
        serverWholeAssetDecimalMB: round(serverStartupWireBytes / 1e6, 3),
        coldTier0WireBytes,
        coldTier0DecimalMB: round(coldTier0WireBytes / 1e6, 3),
        asyncTier1WireBytes,
        asyncTier1DecimalMB: round(asyncTier1WireBytes / 1e6, 3),
        cdpMainThreadEncodedBytes: cdpWireBytes,
        byAsset: wholeAssets
          .map(r => ({
            path: r.path,
            contentEncoding: r.contentEncoding,
            sentBytes: r.sentBytes,
            uncompressedBytes: r.uncompressedBytes,
          })),
      },
      chromeProcessRss: rss,
      rendererRssDeltaVsBlankMiB: blankRendererRssMiB !== null ? round(rss.rendererRssMiB - blankRendererRssMiB, 2) : null,
      ...summarizeTabMemory(uaMem, wasmMem),
    };
  } finally {
    await context.close();
  }
}

async function verifyWebGpuTopR({ chromium, opts, recordPeakRss }) {
  const out = {};
  for (const [label, extraArgs, isPq4d] of [
    ["pq4d_c16", ["--isolate", "--web-search", "--gpu", "--wasm-dir", opts.wasmDir], true],
    ["gw1b_fwht", ["--isolate", "--gpu", "--wasm-dir", opts.wasmDir], false],
  ]) {
    const srv = await startServePy(opts.python, extraArgs);
    const browser = await chromium.launch({ channel: "chrome", args: ["--enable-gpu"] });
    try {
      const page = await browser.newPage();
      await page.addInitScript(() => {
        window.__gpuCopySizes = [];
        window.__gpuMapRanges = [];
        if (typeof GPUCommandEncoder !== "undefined") {
          const origCopy = GPUCommandEncoder.prototype.copyBufferToBuffer;
          GPUCommandEncoder.prototype.copyBufferToBuffer = function patchedCopy(...args) {
            const dst = args[2];
            const size = args[4];
            if (dst && (dst.usage & GPUBufferUsage.MAP_READ)) {
              window.__gpuCopySizes.push(size ?? dst.size);
            }
            return origCopy.apply(this, args);
          };
        }
        if (typeof GPUBuffer !== "undefined") {
          const origRange = GPUBuffer.prototype.getMappedRange;
          GPUBuffer.prototype.getMappedRange = function patchedRange(offset = 0, size) {
            const buf = origRange.call(this, offset, size);
            if (this.usage & GPUBufferUsage.MAP_READ) {
              window.__gpuMapRanges.push(buf.byteLength);
            }
            return buf;
          };
        }
      });
      await page.goto(srv.url, { waitUntil: "domcontentloaded" });
      const res = await page.evaluate(async ({ isPq4d }) => {
        const coi = window.crossOriginIsolated;
        const { loadSearch } = await import("/vpack.js");
        const { info, search, close } = await loadSearch();
        const hits10 = await search(info.sample.query);
        const copySizes = [...window.__gpuCopySizes];
        const mapRanges = [...window.__gpuMapRanges];

        // Also dispatch the Top-R shader directly at R=384 and compare ALL 384 hits against vpack-core.wasm CPU!
        const R = Math.min(384, info.rows);
        const wasmMod = await import(info.wasmJsUrl);
        await wasmMod.default({ module_or_path: info.wasmUrl });
        const vpackBytes = new Uint8Array(await (await fetch(info.vpackUrl)).arrayBuffer());
        const idx = wasmMod.VpackIndexHandle.fromVpackBytes(vpackBytes, undefined);
        if (!isPq4d) {
          idx.setGw1bQueryBits(1);
          idx.setConeMode(true);
        }
        const cpuIds = new Int32Array(R);
        const cpuScores = new Float32Array(R);
        const gotCpu = idx.search(Float32Array.from(info.sample.query), R, 0, undefined, cpuIds, cpuScores);
        idx.free();
        const cpuTopR = Array.from({ length: gotCpu }, (_, i) => ({ row: cpuIds[i], score: cpuScores[i] }));

        // Force R=384 readback using loadSearch's shader module directly
        const adapter = await navigator.gpu.requestAdapter();
        const [codesBuf, normsBuf] = await Promise.all([
          (await fetch("/codes.bin")).arrayBuffer(),
          (await fetch("/norms.bin")).arrayBuffer(),
        ]);
        const shaderPath = isPq4d ? "/topk_pq4d.wgsl" : "/topk_scan.wgsl";
        const shaderCode = await (await fetch(shaderPath)).text();
        const { rows, dimensions, mean, signs, codebook } = info;
        const f32 = Math.fround;
        const BLOCK = 128;
        const hadamard = v => {
          const sc = f32(1 / Math.sqrt(BLOCK));
          for (let b = 0; b < v.length; b += BLOCK) {
            for (let st = 1; st < BLOCK; st *= 2) {
              for (let p = b; p < b + BLOCK; p += 2 * st) {
                for (let i = p; i < p + st; i++) {
                  const l = v[i], r = v[i + st];
                  v[i] = l + r; v[i + st] = l - r;
                }
              }
            }
            for (let i = b; i < b + BLOCK; i++) v[i] *= sc;
          }
        };
        const qIn = Float32Array.from(info.sample.query);
        let sq = 0; for (let i = 0; i < dimensions; i++) sq += f32(qIn[i] * qIn[i]);
        const qn = f32(Math.sqrt(f32(sq)));
        let nSq = 0, muN2 = 0, qDotMu = 0;
        for (let i = 0; i < dimensions; i++) {
          qIn[i] = qn > 1e-12 ? f32(qIn[i] / qn) : 0;
          nSq += f32(qIn[i] * qIn[i]);
          muN2 += mean[i] * mean[i];
          qDotMu += qIn[i] * mean[i];
        }
        let coneScale = 1, biasOv = null;
        if (muN2 > 1e-4 && nSq >= 1e-12) {
          const a = qDotMu / muN2;
          if (Math.abs(a - 1) > 0.05) {
            coneScale = f32(Math.min(2, Math.max(0.15, a)));
            biasOv = f32(qDotMu / coneScale + 0.5 * (1 - muN2));
          }
        }
        const invC = coneScale === 1 ? 1 : f32(1 / coneScale);
        const p1 = new Float32Array(dimensions), p2 = new Float32Array(dimensions);
        let cSq = 0;
        for (let i = 0; i < dimensions; i++) {
          const c = f32((coneScale === 1 ? qIn[i] : f32(qIn[i] * invC)) - mean[i]);
          cSq += f32(c * c);
          p1[i] = c * signs[0][i];
        }
        hadamard(p1);
        const bc = dimensions / BLOCK;
        for (let i = 0; i < dimensions; i++) p2[i] = p1[(i % bc) * BLOCK + Math.floor(i / bc)] * signs[1][i];
        hadamard(p2);
        const bias = biasOv ?? f32((nSq < 1e-12 ? 0.5 : 1) - 0.5 * f32(cSq));
        let wordsData, qNorm = 0;
        if (isPq4d) {
          wordsData = new Float32Array(dimensions * 4);
          for (let i = 0; i < dimensions; i += 4) {
            for (let c = 0; c < 16; c++) {
              let dot = 0;
              for (let j = 0; j < 4; j++) dot += p2[i + j] * codebook[c][j];
              wordsData[i * 4 + c] = dot;
            }
          }
        } else {
          wordsData = new Uint32Array(dimensions / 32);
          for (let i = 0; i < dimensions; i++) if (p2[i] >= 0) wordsData[i >>> 5] |= 1 << (i % 32);
          qNorm = f32(Math.sqrt(f32(cSq)));
        }

        const numBlocks = Math.min(Math.max(1, Math.ceil(rows / 512)), 32);
        const readbackBytes = 16 + R * 8;
        const paddedNorms = Math.ceil(normsBuf.byteLength / 4) * 4;
        const device = await adapter.requestDevice();
        const mod = device.createShaderModule({ code: shaderCode });
        const [pipe1, pipe2] = await Promise.all([
          device.createComputePipelineAsync({ layout: "auto", compute: { module: mod, entryPoint: "stage1" } }),
          device.createComputePipelineAsync({ layout: "auto", compute: { module: mod, entryPoint: "stage2" } }),
        ]);
        const up = (data, sz) => {
          const b = device.createBuffer({ size: Math.max(sz, 4), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
          new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));
          b.unmap();
          return b;
        };
        const bCodes = up(codesBuf, codesBuf.byteLength);
        const bNorms = up(normsBuf, paddedNorms);
        const bWords = device.createBuffer({ size: wordsData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const bParams = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const bS1 = device.createBuffer({ size: numBlocks * R * 8, usage: GPUBufferUsage.STORAGE });
        const bErr = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const bOut = device.createBuffer({ size: readbackBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const bRb = device.createBuffer({ size: readbackBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const uBuf = new ArrayBuffer(32);
        const uDv = new DataView(uBuf);
        uDv.setUint32(0, rows, true);
        uDv.setUint32(4, dimensions / 32, true);
        uDv.setUint32(8, R, true);
        uDv.setUint32(12, numBlocks, true);
        uDv.setFloat32(16, qNorm, true);
        uDv.setFloat32(20, bias, true);
        uDv.setFloat32(24, coneScale, true);
        uDv.setUint32(28, 0, true);
        device.queue.writeBuffer(bParams, 0, uBuf);
        device.queue.writeBuffer(bErr, 0, new Uint32Array(1));
        device.queue.writeBuffer(bWords, 0, wordsData);
        const bg1 = device.createBindGroup({
          layout: pipe1.getBindGroupLayout(0),
          entries: [bCodes, bNorms, bWords, bParams, bS1, bErr].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const bg2 = device.createBindGroup({
          layout: pipe2.getBindGroupLayout(0),
          entries: [
            { binding: 3, resource: { buffer: bParams } },
            { binding: 4, resource: { buffer: bS1 } },
            { binding: 5, resource: { buffer: bErr } },
            { binding: 6, resource: { buffer: bOut } },
          ],
        });
        const enc = device.createCommandEncoder();
        const cp1 = enc.beginComputePass(); cp1.setPipeline(pipe1); cp1.setBindGroup(0, bg1); cp1.dispatchWorkgroups(numBlocks); cp1.end();
        const cp2 = enc.beginComputePass(); cp2.setPipeline(pipe2); cp2.setBindGroup(0, bg2); cp2.dispatchWorkgroups(1); cp2.end();
        enc.copyBufferToBuffer(bOut, 0, bRb, 0, readbackBytes);
        device.queue.submit([enc.finish()]);
        await bRb.mapAsync(GPUMapMode.READ);
        const dv = new DataView(bRb.getMappedRange(0, readbackBytes));
        const cnt = dv.getUint32(0, true);
        const inv = dv.getUint32(4, true);
        const gpuTopR = [];
        for (let i = 0; i < cnt; i++) gpuTopR.push({ row: dv.getUint32(16 + i * 8, true), score: dv.getFloat32(20 + i * 8, true) });
        bRb.unmap();
        device.destroy();
        close();

        // Exact FP32 JS reference across all rows (isolates WGSL shader accuracy from WASM band_quic shortlist)
        const f16Decode = buf => {
          const v = new DataView(buf);
          const o = new Float32Array(buf.byteLength / 2);
          for (let i = 0; i < o.length; i++) {
            const w = v.getUint16(i * 2, true);
            const e = (w >>> 10) & 31, f = w & 1023;
            const val = e ? (1024 + f) * 2 ** (e - 25) : f * 2 ** -24;
            o[i] = w & 0x8000 ? -val : val;
          }
          return o;
        };
        const codesU32 = new Uint32Array(codesBuf);
        const paramsF32 = f16Decode(normsBuf);
        const stride = dimensions / 32;
        const pop32 = x => {
          x -= (x >>> 1) & 0x55555555;
          x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
          return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
        };
        const allJs = new Array(rows);
        for (let r = 0; r < rows; r++) {
          let s = 0;
          const off = r * stride;
          if (isPq4d) {
            const rb = paramsF32[2 * r + 1];
            if (rb <= 0) {
              let sum = 0;
              for (let i = 0; i < stride; i++) {
                let w = codesU32[off + i];
                for (let j = 0; j < 8; j++, w >>>= 4) sum += wordsData[(8 * i + j) * 16 + (w & 15)];
              }
              s = f32((bias + rb + paramsF32[2 * r] * sum) * coneScale);
            }
          } else {
            const norm = paramsF32[r];
            if (norm >= 0) {
              let diff = 0;
              for (let i = 0; i < stride; i++) diff += pop32(codesU32[off + i] ^ wordsData[i]);
              s = f32((bias + qNorm * norm * Math.cos(diff * Math.PI / dimensions) - 0.5 * norm * norm) * coneScale);
            }
          }
          allJs[r] = { row: r, score: s };
        }
        allJs.sort((a, b) => b.score - a.score || a.row - b.row);
        const jsExactTopR = allJs.slice(0, R);

        return {
          coi,
          backend: info.backend,
          gpuReadbackBytes: info.gpuReadbackBytes,
          observedCopySizes: copySizes,
          observedMapRanges: mapRanges,
          directR: R,
          directReadbackBytes: readbackBytes,
          directInvalidFlag: inv,
          hits10,
          ref10: info.sample.reference,
          cpuTopR,
          gpuTopR,
          jsExactTopR,
        };
      }, { isPq4d });

      const rss = await collectChromeRss(browser);
      recordPeakRss(rss.totalChromeRssBytes + process.memoryUsage().rss);

      if (opts.injectFaults.has("topr-parity") && res.gpuTopR.length > 0) {
        res.gpuTopR[0].score += 1e-3; // self-test: 50x the 2e-5 parity tolerance
      }
      // The WASM CPU top-R comes from an approximate shortlist (fs-nund), so its overlap is reported
      // apart from the exact FP32 comparison and the final top-10.
      const topRParity = verifyTopRParity(res.cpuTopR, res.gpuTopR, 2e-5);
      const topRParityExactJs = verifyTopRParity(res.jsExactTopR, res.gpuTopR, 2e-5);
      const top10Parity = verifyTopRParity(res.ref10, res.hits10, 2e-5);
      const maxCopy = res.observedCopySizes.length ? Math.max(...res.observedCopySizes) : null;
      out[label] = {
        crossOriginIsolated: res.coi,
        backend: res.backend,
        shader: isPq4d ? "topk_pq4d.wgsl" : "topk_scan.wgsl",
        loadSearchReadbackBytes: res.gpuReadbackBytes,
        observedCopyBufferBytes: maxCopy,
        directR: res.directR,
        directReadbackBytes: res.directReadbackBytes,
        directInvalidFlag: res.directInvalidFlag,
        readbackPass:
          res.coi === true &&
          res.backend === "webgpu" &&
          res.gpuReadbackBytes > 0 &&
          res.gpuReadbackBytes <= MAX_GPU_READBACK_BYTES &&
          maxCopy === res.gpuReadbackBytes &&
          res.directReadbackBytes === MAX_GPU_READBACK_BYTES &&
          res.directInvalidFlag === 0,
        topRParityVsWasmCpu: topRParity,
        topRParityVsExactJsFp32: topRParityExactJs,
        top10ParityVsPythonRef: top10Parity,
      };
      console.log(`[Pass B] WebGPU Top-R (${label}):`, JSON.stringify({
        readbackPass: out[label].readbackPass,
        passVsExactJs: topRParityExactJs.pass,
        passTop10VsPython: top10Parity.pass,
        readbackB: res.gpuReadbackBytes,
        directReadbackB: res.directReadbackBytes,
        maxAbsVsExactJs: topRParityExactJs.maxAbsDiff,
        approxOverlapVsWasm: `${topRParity.setOverlap}/${topRParity.total}`,
        approxExactPrefixVsWasm: `${topRParity.exactOrder}/${topRParity.total}`,
        approxMaxAbsVsWasm: topRParity.maxAbsDiff,
      }));
    } finally {
      await browser.close();
      await srv.close();
    }
    // Independent final result of the production CPU path (serve.py --no-gpu, WASM worker with
    // Packed10 refinement for PQ4D) against the Python reference, apart from every GPU check.
    const cpuSrv = await startServePy(opts.python, extraArgs.map(a => (a === "--gpu" ? "--no-gpu" : a)));
    const cpuBrowser = await chromium.launch({ channel: "chrome", args: ["--disable-gpu"] });
    try {
      const page = await cpuBrowser.newPage();
      await page.goto(cpuSrv.url, { waitUntil: "domcontentloaded" });
      const r = await page.evaluate(async () => {
        const { loadSearch } = await import("/vpack.js");
        let detail = null;
        const { info, search, close } = await loadSearch({ onBackend: (_, d) => { detail = d || null; } });
        const hits = await search(info.sample.query);
        const res = { backend: info.backend, detail, hits, ref10: info.sample.reference };
        close();
        return res;
      });
      out[label].wasmCpuFinal = {
        backend: r.backend,
        detail: r.detail,
        top10ParityVsPythonRef: verifyTopRParity(r.ref10, r.hits, 2e-5),
      };
      console.log(`[Pass B] WASM CPU final (${label}):`, JSON.stringify({
        backend: r.backend, detail: r.detail, pass: out[label].wasmCpuFinal.top10ParityVsPythonRef.pass,
      }));
    } finally {
      await cpuBrowser.close();
      await cpuSrv.close();
    }
  }
  // Also check `auto` mode `preferGpu()` when `serve.py --web-search` is launched WITH `--wasm-dir`
  {
    const srv = await startServePy(opts.python, ["--isolate", "--web-search", "--wasm-dir", opts.wasmDir]);
    const browser = await chromium.launch({ channel: "chrome", args: ["--enable-gpu"] });
    try {
      const page = await browser.newPage();
      await page.goto(srv.url, { waitUntil: "domcontentloaded" });
      out.pq4dAutoModeWithWasmDir = await page.evaluate(async () => {
        const { loadSearch } = await import("/vpack.js");
        let detail = null;
        const { info, close } = await loadSearch({ onBackend: (_, d) => { detail = d || null; } });
        const r = { backend: info.backend, detail, scanMs: info.scanMs ?? null, gpuReadbackBytes: info.gpuReadbackBytes ?? null };
        close();
        return r;
      });
    } finally {
      await browser.close();
      await srv.close();
    }
  }
  return out;
}

async function runPassB({ chromium, opts, cdn, golden, baseline, recordPeakRss }) {
  console.log("\n=== [Pass B] Chromium (COOP/COEP ON) ===");
  const result = {
    pass: "pass_b_chromium_coop_on",
    coopCoepIsolated: true,
    crossOriginIsolated: null,
    modeBSampleTier1: null,
    modeBScale149mTier1: null,
    modeAFiqa50kTier1: null,
    webgpuTopR: null,
    wireComparisonVsWave1B: null,
  };

  const launchArgs = ["--enable-gpu"];
  if (cdn.useHttp2) launchArgs.push("--ignore-certificate-errors");
  const browser = await chromium.launch({ channel: "chrome", args: launchArgs });
  try {
    // Baseline blank isolated tab (for honest renderer RSS delta alongside UA + WASM linear memory)
    const blankMem = await measureIsolatedTabMemory(browser, cdn, null, null, recordPeakRss, null);
    result.blankIsolatedBaseline = {
      uaDecimalMB: blankMem.measureUserAgentSpecificMemory.decimalMB ?? null,
      uaStatus: blankMem.measureUserAgentSpecificMemory.status,
      rendererRssMiB: blankMem.chromeProcessRss.rendererRssMiB,
    };
    const blankRss = blankMem.chromeProcessRss.rendererRssMiB;
    result.memoryMethodologyNote = "Chrome measureUserAgentSpecificMemory() counts JS/ArrayBuffer/DOM/Shared heaps but excludes Dedicated Worker WebAssembly.Memory pages. Both raw UA memory AND combined (UA + live WebAssembly.Memory) are reported alongside renderer RSS delta vs blank isolated tab.";

    if (opts.bundle && golden && cdn.wasmMeta.wasmJsUrl) {
      result.modeBSampleTier1 = await measureIsolatedTabMemory(
        browser,
        cdn,
        async ({ wasmMeta, fsq1Meta, queries }) => {
          const { createSearchClient } = await import("/vpack.js");
          const c = createSearchClient({ workerUrl: "/__chaos/mem_probed_worker.js" });
          const init = await c.initRange({
            wasmJsUrl: wasmMeta.wasmJsUrl,
            wasmUrl: wasmMeta.wasmUrl,
            manifestUrl: "/bundle/range_manifest.json",
            baseUrl: "/bundle/",
            autoLoadTier1: false,
            cacheOverrides: { disableOpfs: false },
          });
          let t1 = null;
          if (fsq1Meta && wasmMeta.encWasmJsUrl) {
            t1 = await c.loadTier1Encoder({
              encWasmJsUrl: wasmMeta.encWasmJsUrl,
              encWasmUrl: wasmMeta.encWasmUrl,
              fsq1Url: fsq1Meta.url,
              etag: fsq1Meta.etag,
            });
          }
          for (let i = 0; i < 20; i++) {
            const q = queries[i % queries.length];
            await c.search({ text: q.query_text, topK: 10, mode: "hybrid", fetchTexts: true });
          }
          const st = await c.stats();
          window.__keepClient = c;
          return { cacheBackend: init.cacheBackend, tier: st.tier, queriesServed: st.queriesServed, tier1LoadMs: t1?.loadMs ?? null };
        },
        { wasmMeta: cdn.wasmMeta, fsq1Meta: cdn.fsq1Meta, queries: golden.queries.map(q => ({ query_text: q.query_text })) },
        recordPeakRss,
        blankRss,
      );
      result.crossOriginIsolated = result.modeBSampleTier1.crossOriginIsolated;
      console.log("[Pass B] Mode B sample + Tier-1:", JSON.stringify({
        uaMB: result.modeBSampleTier1.measureUserAgentSpecificMemory.decimalMB,
        wasmMB: result.modeBSampleTier1.wasmLinearMemory?.decimalMB ?? null,
        combinedMB: result.modeBSampleTier1.combinedUaPlusWasmDecimalMB,
        rssDeltaMiB: result.modeBSampleTier1.rendererRssDeltaVsBlankMiB,
        wireDecimalMB: result.modeBSampleTier1.wireBytes.serverWholeAssetDecimalMB,
        passLt80MB: result.modeBSampleTier1.passLt80MB,
      }));
    }

    if (opts.scaleBundle && cdn.wasmMeta.wasmJsUrl) {
      const texts = golden ? golden.queries.map(q => q.query_text) : [WAVE1B_QUERY];
      result.modeBScale149mTier1 = await measureIsolatedTabMemory(
        browser,
        cdn,
        async ({ wasmMeta, fsq1Meta, texts }) => {
          const { createSearchClient } = await import("/vpack.js");
          const c = createSearchClient({ workerUrl: "/__chaos/mem_probed_worker.js" });
          const init = await c.initRange({
            wasmJsUrl: wasmMeta.wasmJsUrl,
            wasmUrl: wasmMeta.wasmUrl,
            manifestUrl: "/scale-bundle/range_manifest.json",
            baseUrl: "/scale-bundle/",
            autoLoadTier1: false,
            cacheOverrides: { disableOpfs: false },
          });
          let t1 = null;
          if (fsq1Meta && wasmMeta.encWasmJsUrl) {
            t1 = await c.loadTier1Encoder({
              encWasmJsUrl: wasmMeta.encWasmJsUrl,
              encWasmUrl: wasmMeta.encWasmUrl,
              fsq1Url: fsq1Meta.url,
              etag: fsq1Meta.etag,
            });
          }
          for (let i = 0; i < 20; i++) {
            await c.search({ text: texts[i % texts.length], topK: 10, mode: "hybrid", fetchTexts: true });
          }
          const st = await c.stats();
          window.__keepClient = c;
          return { cacheBackend: init.cacheBackend, tier: st.tier, queriesServed: st.queriesServed, tier1LoadMs: t1?.loadMs ?? null };
        },
        { wasmMeta: cdn.wasmMeta, fsq1Meta: cdn.fsq1Meta, texts },
        recordPeakRss,
        blankRss,
      );
      console.log("[Pass B] Mode B 1.49M + Tier-1:", JSON.stringify({
        uaMB: result.modeBScale149mTier1.measureUserAgentSpecificMemory.decimalMB,
        wasmMB: result.modeBScale149mTier1.wasmLinearMemory?.decimalMB ?? null,
        combinedMB: result.modeBScale149mTier1.combinedUaPlusWasmDecimalMB,
        rssDeltaMiB: result.modeBScale149mTier1.rendererRssDeltaVsBlankMiB,
        wireDecimalMB: result.modeBScale149mTier1.wireBytes.serverWholeAssetDecimalMB,
        passLt80MB: result.modeBScale149mTier1.passLt80MB,
      }));
    }

    if (opts.modeAVpack && cdn.wasmMeta.wasmJsUrl) {
      result.modeAFiqa50kTier1 = await measureIsolatedTabMemory(
        browser,
        cdn,
        async ({ wasmMeta, fsq1Meta, hasSparse }) => {
          const { createSearchClient } = await import("/vpack.js");
          const c = createSearchClient({ workerUrl: "/__chaos/mem_probed_worker.js" });
          const init = await c.initOffline({
            wasmJsUrl: wasmMeta.wasmJsUrl,
            wasmUrl: wasmMeta.wasmUrl,
            vpackUrl: "/mode-a/fiqa_50k.vpack",
            sparseUrl: hasSparse ? "/mode-a/sparse.bin" : null,
            streamingSplitOsq: true,
          });
          let t1 = null;
          if (fsq1Meta && wasmMeta.encWasmJsUrl) {
            t1 = await c.loadTier1Encoder({
              encWasmJsUrl: wasmMeta.encWasmJsUrl,
              encWasmUrl: wasmMeta.encWasmUrl,
              fsq1Url: fsq1Meta.url,
              etag: fsq1Meta.etag,
            });
          }
          for (let i = 0; i < 20; i++) {
            await c.search({
              text: "How do mangroves protect coastal communities during storms? term42 term120",
              topK: 10,
              mode: hasSparse ? "hybrid" : "dense",
            });
          }
          const st = await c.stats();
          window.__keepClient = c;
          return {
            streamingSplitOsq: init.streamingSplitOsq,
            sparseKind: init.sparseKind,
            tier: st.tier,
            queriesServed: st.queriesServed,
            tier1LoadMs: t1?.loadMs ?? null,
          };
        },
        { wasmMeta: cdn.wasmMeta, fsq1Meta: cdn.fsq1Meta, hasSparse: Boolean(opts.modeASparse) },
        recordPeakRss,
        blankRss,
      );
      if (result.crossOriginIsolated === null) result.crossOriginIsolated = result.modeAFiqa50kTier1.crossOriginIsolated;
      console.log("[Pass B] Mode A 50K + Tier-1:", JSON.stringify({
        uaMB: result.modeAFiqa50kTier1.measureUserAgentSpecificMemory.decimalMB,
        wasmMB: result.modeAFiqa50kTier1.wasmLinearMemory?.decimalMB ?? null,
        combinedMB: result.modeAFiqa50kTier1.combinedUaPlusWasmDecimalMB,
        rssDeltaMiB: result.modeAFiqa50kTier1.rendererRssDeltaVsBlankMiB,
        wireDecimalMB: result.modeAFiqa50kTier1.wireBytes.serverTotalDecimalMB,
        passLt80MB: result.modeAFiqa50kTier1.passLt80MB,
      }));
    }
  } finally {
    await browser.close();
  }

  // WebGPU Top-R (R=384) verification
  if (opts.python && opts.wasmDir) {
    result.webgpuTopR = await verifyWebGpuTopR({ chromium, opts, recordPeakRss });
  }

  // Comparison vs Wave 1B baseline
  if (baseline) {
    const bWire = baseline.passA?.wireTransfer?.totalWireBytes ?? 51_828_821;
    const bMemMB = baseline.passB?.measureUserAgentSpecificMemory?.decimalMB ?? 128.64;
    const sampleWire = result.modeBSampleTier1?.wireBytes?.serverWholeAssetWireBytes ?? null;
    const scaleWire = result.modeBScale149mTier1?.wireBytes?.serverWholeAssetWireBytes ?? null;
    const modeAWire = result.modeAFiqa50kTier1?.wireBytes?.serverTotalWireBytes ?? null;
    result.wireComparisonVsWave1B = {
      baselineWireBytes: bWire,
      baselineWireDecimalMB: round(bWire / 1e6, 2),
      baselineTabMemoryDecimalMB: bMemMB,
      modeBSamplePlusTier1ReductionX: sampleWire ? round(bWire / sampleWire, 2) : null,
      modeBScale149mPlusTier1ReductionX: scaleWire ? round(bWire / scaleWire, 2) : null,
      modeA50kPlusTier1ReductionX: modeAWire ? round(bWire / modeAWire, 2) : null,
    };
  }

  return result;
}

// ---------------------------------------------------------------------------
// Pass C: Playwright Chromium (Adversarial Fault & Sentinel Chaos)
// ---------------------------------------------------------------------------

async function runPassC({ chromium, opts, cdn, golden, tmpRoot, recordPeakRss }) {
  console.log("\n=== [Pass C] Chromium (Adversarial Fault & Sentinel Chaos) ===");
  const result = {
    pass: "pass_c_chromium_chaos",
    opfsDeniedFallback: null,
    etagRotation: null,
    shardChurnOver32MiB: null,
    webgpuMapAsyncFailover: null,
    sentinels: null,
    pageErrors: [],
  };

  const launchArgs = ["--enable-gpu"];
  if (cdn.useHttp2) launchArgs.push("--ignore-certificate-errors");
  const browser = await chromium.launch({ channel: "chrome", args: launchArgs });
  try {
    const context = await browser.newContext({ ignoreHTTPSErrors: true });
    const page = await context.newPage();
    page.on("pageerror", err => result.pageErrors.push(err.message));
    cdn.setProfile("unthrottled");
    await page.goto(`${cdn.baseUrl}__blank__`, { waitUntil: "domcontentloaded" });

    // 1. OPFS denied (SecurityError injected inside Worker)
    if (opts.bundle && golden && cdn.wasmMeta.wasmJsUrl) {
      const denied = await page.evaluate(async ({ wasmMeta, queries }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient({ workerUrl: "/__chaos/opfs_denied_worker.js" });
        const init = await c.initRange({
          wasmJsUrl: wasmMeta.wasmJsUrl,
          wasmUrl: wasmMeta.wasmUrl,
          manifestUrl: "/bundle/range_manifest.json",
          baseUrl: "/bundle/",
          autoLoadTier1: false,
          cacheOverrides: { disableOpfs: false }, // Must fail over via injected SecurityError, not override!
        });
        const denseResults = [], hybridResults = [];
        for (const q of queries) {
          const d = await c.search({ queryVec: Float32Array.from(q.query_vec_256d_unit), topK: 10, mode: "dense", fetchTexts: false });
          denseResults.push({ ids: Array.from(d.ids), scores: Array.from(d.scores), nprobeUsed: d.rangeTelemetry.nprobeUsed });
          const h = await c.search({
            text: q.query_text,
            queryVec: Float32Array.from(q.query_vec_256d_unit),
            topK: 10,
            mode: "hybrid",
            fetchTexts: true,
          });
          hybridResults.push({
            ids: Array.from(h.ids),
            scores: Array.from(h.scores),
            snippetsTop3: h.texts.slice(0, 3),
            nprobeUsed: h.rangeTelemetry.nprobeUsed,
          });
        }
        const st = await c.stats();
        c.close();
        return { init, denseResults, hybridResults, cache: st.cache };
      }, { wasmMeta: cdn.wasmMeta, queries: golden.queries });
      const gCheck = checkGoldenResults(golden, denied.denseResults, denied.hybridResults);
      result.opfsDeniedFallback = {
        cacheBackend: denied.cache.backend,
        initCacheBackend: denied.init.cacheBackend,
        lruBytes: denied.cache.lruBytes,
        pinnedBytes: denied.cache.pinnedBytes,
        pinnedEvictions: denied.cache.pinnedEvictions,
        goldenPass: gCheck.pass,
        goldenSnippetsBitExact: gCheck.snippetsBitExact,
        pass:
          denied.cache.backend === "ram_fallback" &&
          denied.init.cacheBackend === "ram_fallback" &&
          gCheck.pass &&
          denied.cache.lruBytes <= 32 * ONE_MIB &&
          denied.cache.pinnedEvictions === 0,
      };
      console.log("[Pass C] OPFS denied:", JSON.stringify({
        pass: result.opfsDeniedFallback.pass,
        backend: denied.cache.backend,
        lruBytes: denied.cache.lruBytes,
        pinnedEvictions: denied.cache.pinnedEvictions,
      }));
    }

    // 2. Live ETag rotation (POST /__chaos/rotate-etag -> v2 If-Range 200 auto + v3 explicit refresh)
    if (opts.bundle && golden && cdn.wasmMeta.wasmJsUrl) {
      const q0 = golden.queries[0];
      const q1 = golden.queries[1];
      const top1DocId = q0.expected_hybrid_top10_ids[0];
      const v1 = await page.evaluate(async ({ wasmMeta, q0 }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient();
        await c.initRange({
          wasmJsUrl: wasmMeta.wasmJsUrl,
          wasmUrl: wasmMeta.wasmUrl,
          manifestUrl: "/chaos-bundle/range_manifest.json",
          baseUrl: "/chaos-bundle/",
          autoLoadTier1: false,
          cacheOverrides: { disableOpfs: true },
        });
        const r = await c.search({
          text: q0.query_text,
          queryVec: Float32Array.from(q0.query_vec_256d_unit),
          topK: 10,
          mode: "hybrid",
          fetchTexts: true,
        });
        window.__rotClient = c;
        return { snippet: r.texts[0], top1Id: r.ids[0] };
      }, { wasmMeta: cdn.wasmMeta, q0 });

      // Trigger v1 -> v2 via POST /__chaos/rotate-etag
      const rotV2 = await page.evaluate(async docId => {
        const r = await fetch("/__chaos/rotate-etag", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ docId }),
        });
        return r.json();
      }, top1DocId);

      // (a) Uncached frame on q1 triggers If-Range HTTP 200 -> EtagMismatchError -> auto-purge + refresh + retry!
      cdn.resetLog();
      const afterV2 = await page.evaluate(async ({ q0, q1 }) => {
        const c = window.__rotClient;
        await c.search({
          text: q1.query_text,
          queryVec: Float32Array.from(q1.query_vec_256d_unit),
          topK: 10,
          mode: "hybrid",
          fetchTexts: true,
        });
        const r0 = await c.search({
          text: q0.query_text,
          queryVec: Float32Array.from(q0.query_vec_256d_unit),
          topK: 10,
          mode: "hybrid",
          fetchTexts: true,
        });
        const st = await c.stats();
        return { snippet: r0.texts[0], etagInvalidations: st.cache.etagInvalidations };
      }, { q0, q1 });
      const rotLogV2 = cdn.getLog().requests;
      const v2TextFramesRequests = rotLogV2
        .filter(r => r.path.endsWith("text.frames.bin"))
        .map(r => ({ status: r.status, range: r.rangeHeader, hasIfRange: Boolean(r.ifRangeHeader), aborted: r.aborted }));
      const sawIfRange200 = rotLogV2.some(r => r.path.endsWith("text.frames.bin") && r.rangeHeader && r.ifRangeHeader && r.status === 200);

      // (b) v2 -> v3 with direct `refreshManifest: true` on exact same cached q0
      const rotV3 = await page.evaluate(async docId => {
        const r = await fetch("/__chaos/rotate-etag", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ docId }),
        });
        return r.json();
      }, top1DocId);
      const afterV3 = await page.evaluate(async ({ q0 }) => {
        const c = window.__rotClient;
        const r0 = await c.search({
          text: q0.query_text,
          queryVec: Float32Array.from(q0.query_vec_256d_unit),
          topK: 10,
          mode: "hybrid",
          fetchTexts: true,
          refreshManifest: true,
        });
        const st = await c.stats();
        c.close();
        delete window.__rotClient;
        return { snippet: r0.texts[0], etagInvalidations: st.cache.etagInvalidations };
      }, { q0 });

      result.etagRotation = {
        targetDocId: top1DocId,
        v1MatchesGolden: v1.snippet === q0.expected_top3_snippets[0],
        v2RotateResponse: rotV2,
        v2SawIfRangeHttp200: sawIfRange200,
        v2TextFramesRequests,
        v2HasCanary: afterV2.snippet.startsWith("[ETAG_V2_CANARY] "),
        v2EtagInvalidations: afterV2.etagInvalidations,
        v3RotateResponse: rotV3,
        v3HasCanary: afterV3.snippet.startsWith("[ETAG_V3_CANARY] "),
        v3EtagInvalidations: afterV3.etagInvalidations,
        pass:
          v1.snippet === q0.expected_top3_snippets[0] &&
          rotV2.ok === true &&
          sawIfRange200 &&
          afterV2.etagInvalidations > 0 &&
          afterV2.snippet.startsWith("[ETAG_V2_CANARY] ") &&
          rotV3.ok === true &&
          afterV3.snippet.startsWith("[ETAG_V3_CANARY] ") &&
          afterV3.etagInvalidations > afterV2.etagInvalidations,
      };
      console.log("[Pass C] ETag rotation:", JSON.stringify({
        pass: result.etagRotation.pass,
        sawIfRange200,
        v2Inv: afterV2.etagInvalidations,
        v3Inv: afterV3.etagInvalidations,
      }));
    }

    // 3. Sentinels: zero-norm doc, 0-posting FSSP0002, "", "   ", OOV, zero-vec, NaN, Infinity, topK=0, recovery
    const sentinels = {};
    if (opts.goldenZeroNorm && opts.goldenVpackRef && cdn.wasmMeta.wasmJsUrl) {
      const vRef = JSON.parse(await readFile(opts.goldenVpackRef, "utf8")).fixtures.zero_norm;
      const znRes = await page.evaluate(async ({ wasmMeta, vRef }) => {
        const { createSearchClient } = await import("/vpack.js");
        const out = {};
        for (const stream of [true, false]) {
          const c = createSearchClient();
          const init = await c.initOffline({
            wasmJsUrl: wasmMeta.wasmJsUrl,
            wasmUrl: wasmMeta.wasmUrl,
            vpackUrl: "/golden/zero_norm.vpack",
            streamingSplitOsq: stream,
          });
          const q0 = Float32Array.from(vRef.queries_f32[0]);
          const r = await c.search({ queryVec: q0, topK: vRef.numDocs, mode: "dense" });
          const scoreById = new Map();
          for (let i = 0; i < r.count; i++) scoreById.set(r.ids[i], r.scores[i]);
          const zeroScores = vRef.zeroDocIds.map(id => ({ id, score: scoreById.get(id) }));
          const muScores = vRef.interiorMuDocIds.map(id => ({ id, score: scoreById.get(id) }));
          c.close();
          out[stream ? "streaming" : "direct"] = { streamingSplitOsq: init.streamingSplitOsq, count: r.count, zeroScores, muScores };
        }
        return out;
      }, { wasmMeta: cdn.wasmMeta, vRef });
      const checkMode = m =>
        m.zeroScores.every(z => z.score === 0.0) &&
        m.muScores.every(z => Number.isFinite(z.score) && z.score !== 0.0);
      sentinels.zeroNormDoc = {
        ...znRes,
        pass: checkMode(znRes.streaming) && checkMode(znRes.direct),
      };
    }

    if (opts.goldenFssp2 && opts.goldenSparseRef && cdn.wasmMeta.wasmJsUrl) {
      const sRef = JSON.parse(await readFile(opts.goldenSparseRef, "utf8")).fssp0002_meta;
      const fsspGot = await page.evaluate(async ({ wasmMeta, queries }) => {
        const bw = new Worker("/__chaos/bench_worker.js", { type: "module" });
        let bwId = 0;
        const call = (type, payload) => new Promise((res, rej) => {
          const id = ++bwId;
          const onMsg = ev => {
            if (ev.data.id !== id) return;
            bw.removeEventListener("message", onMsg);
            if (ev.data.ok) res(ev.data.result);
            else rej(new Error(ev.data.error));
          };
          bw.addEventListener("message", onMsg);
          bw.postMessage({ id, type, payload });
        });
        await call("init_core", { wasmJsUrl: wasmMeta.wasmJsUrl, wasmUrl: wasmMeta.wasmUrl });
        const r = await call("eval_fssp2", { fssp2Url: "/golden/fssp0002_offline.bin", queries });
        bw.terminate();
        return r;
      }, { wasmMeta: cdn.wasmMeta, queries: sRef.expected_queries.map(q => q.query) });
      const emptySet = new Set(sRef.empty_doc_sentinels);
      let idMismatches = 0;
      let worstScoreDiff = 0;
      let emptyDocLeaks = 0;
      for (let i = 0; i < sRef.expected_queries.length; i++) {
        const exp = sRef.expected_queries[i];
        const got = fsspGot[i];
        if (JSON.stringify(got.ids) !== JSON.stringify(exp.top_ids)) idMismatches += 1;
        for (let k = 0; k < Math.min(got.scores.length, exp.top_scores.length); k++) {
          worstScoreDiff = Math.max(worstScoreDiff, Math.abs(got.scores[k] - exp.top_scores[k]));
        }
        for (const id of got.ids) if (emptySet.has(id)) emptyDocLeaks += 1;
      }
      sentinels.fssp0002EmptyDocs = {
        queriesChecked: sRef.expected_queries.length,
        emptyDocSentinels: sRef.empty_doc_sentinels,
        idMismatches,
        emptyDocLeaks,
        worstScoreDiff: Number(worstScoreDiff.toExponential(3)),
        pass: idMismatches === 0 && emptyDocLeaks === 0 && worstScoreDiff <= 1e-5,
      };
    }

    if (opts.bundle && golden && cdn.wasmMeta.wasmJsUrl) {
      const q0 = golden.queries[0];
      const modeBSent = await page.evaluate(async ({ wasmMeta, q0 }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient();
        await c.initRange({
          wasmJsUrl: wasmMeta.wasmJsUrl,
          wasmUrl: wasmMeta.wasmUrl,
          manifestUrl: "/bundle/range_manifest.json",
          baseUrl: "/bundle/",
          autoLoadTier1: false,
          cacheOverrides: { disableOpfs: true },
        });
        const empty = await c.search({ text: "", topK: 10, fetchTexts: true });
        const space = await c.search({ text: "   ", topK: 10, fetchTexts: true });
        const oov = await c.search({ text: "xyzzy999", topK: 10, forceTier: 0, fetchTexts: true });
        const zeroVecDense = await c.search({ queryVec: new Float32Array(256), topK: 10, mode: "dense", fetchTexts: true });
        const zeroVecHybrid = await c.search({ text: q0.query_text, queryVec: new Float32Array(256), topK: 10, mode: "hybrid", fetchTexts: false });
        const topK0 = await c.search({ text: q0.query_text, queryVec: Float32Array.from(q0.query_vec_256d_unit), topK: 0, mode: "hybrid", fetchTexts: true });
        const catchErr = async fn => {
          try { await fn(); return null; } catch (e) { return { code: e.code || null, message: e.message }; }
        };
        const nanErr = await catchErr(() => {
          const v = new Float32Array(256); v[5] = Number.NaN;
          return c.search({ queryVec: v, topK: 10, mode: "dense" });
        });
        const infErr = await catchErr(() => {
          const v = new Float32Array(256); v[2] = Number.POSITIVE_INFINITY;
          return c.search({ queryVec: v, topK: 10, mode: "dense" });
        });
        const negInfErr = await catchErr(() => {
          const v = new Float32Array(256); v[9] = Number.NEGATIVE_INFINITY;
          return c.search({ queryVec: v, topK: 10, mode: "dense" });
        });
        const recovery = await c.search({
          text: q0.query_text,
          queryVec: Float32Array.from(q0.query_vec_256d_unit),
          topK: 10,
          mode: "hybrid",
          fetchTexts: true,
        });
        c.close();
        return {
          empty: { count: empty.count, gets: empty.rangeTelemetry.rtt1Gets + empty.rangeTelemetry.rtt2Gets },
          space: { count: space.count, gets: space.rangeTelemetry.rtt1Gets + space.rangeTelemetry.rtt2Gets },
          oov: { count: oov.count, gets: oov.rangeTelemetry.rtt1Gets + oov.rangeTelemetry.rtt2Gets },
          zeroVecDense: { count: zeroVecDense.count, gets: zeroVecDense.rangeTelemetry.rtt1Gets },
          zeroVecHybrid: { count: zeroVecHybrid.count, modeUsed: zeroVecHybrid.modeUsed },
          topK0: { count: topK0.count, idsLen: topK0.ids.length, gets: topK0.rangeTelemetry.rtt1Gets + topK0.rangeTelemetry.rtt2Gets },
          nanErr,
          infErr,
          negInfErr,
          recoveryIds: Array.from(recovery.ids),
          recoveryTop3Snippets: recovery.texts.slice(0, 3),
        };
      }, { wasmMeta: cdn.wasmMeta, q0 });
      sentinels.modeBQueries = {
        ...modeBSent,
        recoveryMatchesGolden:
          JSON.stringify(modeBSent.recoveryIds) === JSON.stringify(q0.expected_hybrid_top10_ids) &&
          JSON.stringify(modeBSent.recoveryTop3Snippets) === JSON.stringify(q0.expected_top3_snippets),
        pass:
          modeBSent.empty.count === 0 && modeBSent.empty.gets === 0 &&
          modeBSent.space.count === 0 && modeBSent.space.gets === 0 &&
          modeBSent.oov.count === 0 && modeBSent.oov.gets === 0 &&
          modeBSent.zeroVecDense.count === 0 && modeBSent.zeroVecDense.gets === 0 &&
          modeBSent.zeroVecHybrid.count > 0 &&
          modeBSent.topK0.count === 0 && modeBSent.topK0.idsLen === 0 && modeBSent.topK0.gets === 0 &&
          modeBSent.nanErr?.code === "INVALID_QUERY_VECTOR" &&
          modeBSent.infErr?.code === "INVALID_QUERY_VECTOR" &&
          modeBSent.negInfErr?.code === "INVALID_QUERY_VECTOR" &&
          JSON.stringify(modeBSent.recoveryIds) === JSON.stringify(q0.expected_hybrid_top10_ids) &&
          JSON.stringify(modeBSent.recoveryTop3Snippets) === JSON.stringify(q0.expected_top3_snippets),
      };
    }
    sentinels.pass = Object.values(sentinels).every(v => v && v.pass === true);
    result.sentinels = sentinels;
    console.log("[Pass C] Sentinels:", JSON.stringify({
      pass: sentinels.pass,
      zeroNorm: sentinels.zeroNormDoc?.pass,
      fssp2: sentinels.fssp0002EmptyDocs?.pass,
      modeB: sentinels.modeBQueries?.pass,
    }));

    const rss = await collectChromeRss(browser);
    recordPeakRss(rss.totalChromeRssBytes + process.memoryUsage().rss);
  } finally {
    await browser.close();
  }

  // 4. Shard churn > 32 MiB distinct shard reads on default 32 MiB OPFS AND RAM fallback
  if (opts.scaleBundle && cdn.wasmMeta.wasmJsUrl) {
    const sqBuf = await readFile(path.join(opts.scaleBundle, "scale_queries_256x256.f32"));
    const sqFlat = new Float32Array(sqBuf.buffer, sqBuf.byteOffset, sqBuf.byteLength / 4);
    const churnVecs = Array.from({ length: 120 }, (_, i) => Array.from(sqFlat.subarray(i * 256, (i + 1) * 256)));
    const runChurn = async (label, disableOpfs) => {
      const userDataDir = await mkdtemp(path.join(tmpRoot, `opfs-churn-${label}-`));
      const cArgs = ["--enable-gpu"];
      if (cdn.useHttp2) cArgs.push("--ignore-certificate-errors");
      const ctx = await chromium.launchPersistentContext(userDataDir, {
        channel: "chrome",
        headless: true,
        ignoreHTTPSErrors: true,
        args: cArgs,
      });
      try {
        const page = await ctx.newPage();
        cdn.setProfile("unthrottled");
        await page.goto(`${cdn.baseUrl}__blank__`, { waitUntil: "domcontentloaded" });
        const out = await page.evaluate(async ({ wasmMeta, churnVecs, disableOpfs }) => {
          const { createSearchClient } = await import("/vpack.js");
          const c = createSearchClient();
          const init = await c.initRange({
            wasmJsUrl: wasmMeta.wasmJsUrl,
            wasmUrl: wasmMeta.wasmUrl,
            manifestUrl: "/scale-bundle/range_manifest.json",
            baseUrl: "/scale-bundle/",
            autoLoadTier1: false,
            cacheOverrides: { disableOpfs }, // Full default 32 MiB budget!
          });
          let queriesRun = 0;
          const targetBytes = 38 * 1024 * 1024;
          let st = await c.stats();
          for (let i = 0; i < churnVecs.length && st.cache.rangeBytes < targetBytes; i++) {
            await c.search({
              queryVec: Float32Array.from(churnVecs[i]),
              topK: 10,
              nprobe: 96,
              maxNprobe: 96,
              mode: "dense",
              fetchTexts: false,
            });
            queriesRun += 1;
            if (queriesRun % 5 === 0 || i === churnVecs.length - 1) st = await c.stats();
          }
          // Verify pinned meta + text hydration still works after >32 MiB churn!
          const post = await c.search({
            text: "operating margin company",
            queryVec: Float32Array.from(churnVecs[0]),
            topK: 10,
            mode: "hybrid",
            fetchTexts: true,
          });
          st = await c.stats();
          c.close();
          return {
            initBackend: init.cacheBackend,
            queriesRun,
            cache: st.cache,
            postCount: post.count,
            postTextsLen: post.texts ? post.texts.length : 0,
          };
        }, { wasmMeta: cdn.wasmMeta, churnVecs, disableOpfs });
        const c = out.cache;
        const maxLruAllowed = c.opfsMaxBytes - c.pinFloorBytes;
        return {
          ...out,
          rangeMiB: round(c.rangeBytes / ONE_MIB, 2),
          lruMiB: round(c.lruBytes / ONE_MIB, 2),
          pinnedMiB: round(c.pinnedBytes / ONE_MIB, 2),
          maxLruAllowedBytes: maxLruAllowed,
          pass:
            c.rangeBytes > 32 * ONE_MIB &&
            c.evictions > 0 &&
            c.lruBytes <= maxLruAllowed &&
            c.pinnedEvictions === 0 &&
            out.postCount > 0 &&
            out.postTextsLen === out.postCount,
        };
      } finally {
        await ctx.close();
        await rm(userDataDir, { recursive: true, force: true });
      }
    };
    const opfsChurn = await runChurn("opfs", false);
    const ramChurn = await runChurn("ram", true);
    result.shardChurnOver32MiB = {
      opfs: opfsChurn,
      ramFallback: ramChurn,
      pass: opfsChurn.pass && ramChurn.pass,
    };
    console.log("[Pass C] Shard churn >32 MiB:", JSON.stringify({
      pass: result.shardChurnOver32MiB.pass,
      opfs: { backend: opfsChurn.cache.backend, rangeMiB: opfsChurn.rangeMiB, evictions: opfsChurn.cache.evictions, lruMiB: opfsChurn.lruMiB, pinnedEv: opfsChurn.cache.pinnedEvictions },
      ram: { backend: ramChurn.cache.backend, rangeMiB: ramChurn.rangeMiB, evictions: ramChurn.cache.evictions, lruMiB: ramChurn.lruMiB, pinnedEv: ramChurn.cache.pinnedEvictions },
    }));
  }

  // 5. Forced GPUBuffer.prototype.mapAsync crash mid-query -> live failover without reload
  if (opts.python && opts.wasmDir) {
    const srv = await startServePy(opts.python, ["--web-search", "--gpu", "--no-isolate", "--wasm-dir", opts.wasmDir]);
    const browser = await chromium.launch({ channel: "chrome", args: ["--enable-gpu"] });
    try {
      const page = await browser.newPage();
      await page.goto(srv.url, { waitUntil: "domcontentloaded" });
      const fo = await page.evaluate(async () => {
        const { loadSearch } = await import("/vpack.js");
        const events = [];
        const { info, search, close } = await loadSearch({ onBackend: (b, d) => events.push({ b, d }) });
        const beforeBackend = info.backend;
        const beforeHits = await search(info.sample.query);
        // Inject mid-query mapAsync crash
        GPUBuffer.prototype.mapAsync = async function crash() {
          throw new Error("chaos injected GPUBuffer.mapAsync crash");
        };
        const afterHits = await search(info.sample.query);
        const afterBackend = info.backend;
        close();
        return { beforeBackend, afterBackend, beforeHits, afterHits, events };
      });
      const sameIds = JSON.stringify(fo.beforeHits.map(h => h.row)) === JSON.stringify(fo.afterHits.map(h => h.row));
      const worstScoreDiff = Math.max(...fo.beforeHits.map((h, i) => Math.abs(h.score - fo.afterHits[i].score)));
      result.webgpuMapAsyncFailover = {
        beforeBackend: fo.beforeBackend,
        afterBackend: fo.afterBackend,
        sameTop10Ids: sameIds,
        worstScoreDiff: Number(worstScoreDiff.toExponential(3)),
        events: fo.events,
        pass: fo.beforeBackend === "webgpu" && fo.afterBackend === "cpu" && sameIds && worstScoreDiff <= 2e-6,
      };
      console.log("[Pass C] mapAsync failover:", JSON.stringify({
        pass: result.webgpuMapAsyncFailover.pass,
        before: fo.beforeBackend,
        after: fo.afterBackend,
        sameIds,
      }));
    } finally {
      await browser.close();
      await srv.close();
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// Pass D: Playwright WebKit (Safari Engine Gate)
// ---------------------------------------------------------------------------

async function runPassD({ webkit, opts, cdn, golden, parityData, chromiumFingerprint, recordPeakRss }) {
  console.log("\n=== [Pass D] WebKit (Safari Engine Gate) ===");
  const result = {
    pass: "pass_d_webkit_safari_gate",
    httpProtocol: cdn.useHttp2 ? "h2" : "http/1.1",
    wasmCompileErrors: [],
    wasmFeatures: null,
    cacheBackend: null,
    tier1Parity: null,
    tier1Speed: null,
    goldenSample: null,
    crossEngineVsChromium: null,
    wifi50Scale149m: null,
    headCalls: 0,
    multiRangeViolations: 0,
    pageErrors: [],
    consoleErrors: [],
  };

  const browser = await webkit.launch({});
  try {
    const context = await browser.newContext({ ignoreHTTPSErrors: true });
    const page = await context.newPage();
    page.on("pageerror", err => {
      result.pageErrors.push(err.message);
      if (/CompileError|WebAssembly/i.test(err.message)) result.wasmCompileErrors.push(err.message);
    });
    page.on("console", msg => {
      if (msg.type() === "error") {
        const txt = msg.text();
        result.consoleErrors.push(txt);
        if (/CompileError|WebAssembly/i.test(txt)) result.wasmCompileErrors.push(txt);
      }
    });

    cdn.setProfile("unthrottled");
    cdn.resetLog();
    await page.goto(`${cdn.baseUrl}__blank__`, { waitUntil: "domcontentloaded" });

    // 1. Sample bundle 20/20 + zdict_32k DecompressionStream + Tier-1 8/8 parity + speed
    const wkEval = await page.evaluate(async ({
      wasmMeta, fsq1Meta, queries, parityQueries, baselineQuery, warmup, iters,
    }) => {
      const { createSearchClient } = await import("/vpack.js");
      const c = createSearchClient();
      const init = await c.initRange({
        wasmJsUrl: wasmMeta.wasmJsUrl,
        wasmUrl: wasmMeta.wasmUrl,
        manifestUrl: "/bundle/range_manifest.json",
        baseUrl: "/bundle/",
        autoLoadTier1: false,
      });

      const denseResults = [], hybridResults = [];
      for (const q of queries) {
        const d = await c.search({ queryVec: Float32Array.from(q.query_vec_256d_unit), topK: 10, mode: "dense", fetchTexts: false });
        denseResults.push({ ids: Array.from(d.ids), scores: Array.from(d.scores), nprobeUsed: d.rangeTelemetry.nprobeUsed });
        const h = await c.search({
          text: q.query_text,
          queryVec: Float32Array.from(q.query_vec_256d_unit),
          topK: 10,
          denseCandK: 100,
          sparseCandK: 100,
          mode: "hybrid",
          fetchTexts: true,
        });
        hybridResults.push({
          ids: Array.from(h.ids),
          scores: Array.from(h.scores),
          snippetsTop3: h.texts.slice(0, 3),
          nprobeUsed: h.rangeTelemetry.nprobeUsed,
        });
      }

      const t1Load = await c.loadTier1Encoder({
        encWasmJsUrl: wasmMeta.encWasmJsUrl,
        encWasmUrl: wasmMeta.encWasmUrl,
        fsq1Url: fsq1Meta.url,
        etag: fsq1Meta.etag,
      });
      const parityEmbeddings = [];
      for (const pq of parityQueries) {
        const enc = await c.encodeTier1({ text: pq.query });
        parityEmbeddings.push({ dim: enc.dim, encodeMs: enc.encodeMs, embedding: Array.from(enc.embedding) });
      }

      // Warm 1t Tier-1 encode latency in WebKit (S=16, S=32, baseline mangrove query)
      const s16 = Uint32Array.from({ length: 16 }, (_, i) => i === 0 ? 101 : i === 15 ? 102 : 2100 + i * 73);
      const s32 = Uint32Array.from({ length: 32 }, (_, i) => i === 0 ? 101 : i === 31 ? 102 : 2100 + i * 73);
      const benchOne = async fn => {
        for (let w = 0; w < warmup; w++) await fn();
        const wall = [], inner = [];
        for (let it = 0; it < iters; it++) {
          const t0 = performance.now();
          const r = await fn();
          wall.push(performance.now() - t0);
          inner.push(r.encodeMs);
        }
        return { wall, inner };
      };
      const t1Speed = {
        "S=16": await benchOne(() => c.encodeTier1({ tokenIds: s16 })),
        "S=32": await benchOne(() => c.encodeTier1({ tokenIds: s32 })),
        baselineQuery: await benchOne(() => c.encodeTier1({ text: baselineQuery })),
      };
      const st = await c.stats();
      c.close();
      return { init, denseResults, hybridResults, t1Load, parityEmbeddings, t1Speed, stats: st };
    }, {
      wasmMeta: cdn.wasmMeta,
      fsq1Meta: cdn.fsq1Meta,
      queries: golden.queries,
      parityQueries: parityData.queries,
      baselineQuery: WAVE1B_QUERY,
      warmup: opts.warmup,
      iters: opts.iters,
    });

    result.wasmFeatures = wkEval.init.wasmFeatures;
    result.cacheBackend = wkEval.init.cacheBackend;
    result.pinnedEvictions = wkEval.stats.cache.pinnedEvictions;
    result.tier1LoadMs = wkEval.t1Load.loadMs;
    result.tier1Parity = checkTier1Parity(parityData, wkEval.parityEmbeddings);
    result.tier1Speed = {
      "S=16": { wall: summarizeMs(wkEval.t1Speed["S=16"].wall), workerInner: summarizeMs(wkEval.t1Speed["S=16"].inner) },
      "S=32": { wall: summarizeMs(wkEval.t1Speed["S=32"].wall), workerInner: summarizeMs(wkEval.t1Speed["S=32"].inner) },
      baselineQuery: { wall: summarizeMs(wkEval.t1Speed.baselineQuery.wall), workerInner: summarizeMs(wkEval.t1Speed.baselineQuery.inner) },
    };
    result.goldenSample = checkGoldenResults(golden, wkEval.denseResults, wkEval.hybridResults);

    if (chromiumFingerprint) {
      const wkDense = wkEval.denseResults.map(r => r.ids);
      const wkHybrid = wkEval.hybridResults.map(r => r.ids);
      const wkSnips = wkEval.hybridResults.map(r => r.snippetsTop3);
      const denseMatch = JSON.stringify(wkDense) === JSON.stringify(chromiumFingerprint.denseIds);
      const hybridMatch = JSON.stringify(wkHybrid) === JSON.stringify(chromiumFingerprint.hybridIds);
      const snipsMatch = JSON.stringify(wkSnips) === JSON.stringify(chromiumFingerprint.snippetsTop3);
      result.crossEngineVsChromium = {
        denseIdsBitExact: denseMatch,
        hybridIdsBitExact: hybridMatch,
        snippetsBitExact: snipsMatch,
        pass: denseMatch && hybridMatch && snipsMatch,
      };
    }

    // 2. WebKit wifi50 2-RTT on 1.49M scale mock bundle (or sample bundle if no scale bundle)
    if (opts.scaleBundle) {
      const texts = golden.queries.map(q => q.query_text);
      cdn.setProfile("unthrottled");
      await page.evaluate(async ({ wasmMeta, fsq1Meta }) => {
        const { createSearchClient } = await import("/vpack.js");
        const c = createSearchClient();
        await c.initRange({
          wasmJsUrl: wasmMeta.wasmJsUrl,
          wasmUrl: wasmMeta.wasmUrl,
          manifestUrl: "/scale-bundle/range_manifest.json",
          baseUrl: "/scale-bundle/",
          autoLoadTier1: false,
        });
        await c.loadTier1Encoder({
          encWasmJsUrl: wasmMeta.encWasmJsUrl,
          encWasmUrl: wasmMeta.encWasmUrl,
          fsq1Url: fsq1Meta.url,
          etag: fsq1Meta.etag,
        });
        window.__wkScale = c;
      }, { wasmMeta: cdn.wasmMeta, fsq1Meta: cdn.fsq1Meta });

      cdn.setProfile("wifi50");
      const wkWifi = await page.evaluate(async ({ texts, warmup, iters }) => {
        const c = window.__wkScale;
        const t0Rows = [], t1Rows = [];
        for (let i = 0; i < warmup + iters; i++) {
          const text = texts[i % texts.length];
          await c.evictCache({ scope: "lru" });
          const r0 = await c.search({ text, topK: 10, forceTier: 0, mode: "sparse", fetchTexts: true });
          if (i >= warmup) {
            t0Rows.push({
              rtt1Ms: r0.timingMs.encode + r0.timingMs.rtt1Fetch + r0.timingMs.sparseScan,
              totalMs: r0.timingMs.total,
            });
          }
          await c.evictCache({ scope: "lru" });
          const r1 = await c.search({ text, topK: 10, mode: "hybrid", fetchTexts: true });
          if (i >= warmup) {
            t1Rows.push({
              rtt1Ms: r1.timingMs.encode + r1.timingMs.rtt1Fetch + r1.timingMs.denseScan + r1.timingMs.sparseScan + r1.timingMs.fusion,
              totalMs: r1.timingMs.total,
              textsLen: r1.texts ? r1.texts.length : 0,
            });
          }
        }
        c.close();
        delete window.__wkScale;
        return { t0Rows, t1Rows };
      }, { texts, warmup: opts.warmup, iters: opts.iters });

      result.wifi50Scale149m = {
        tier0Sparse: {
          rtt1RankedIds: summarizeMs(wkWifi.t0Rows.map(r => r.rtt1Ms)),
          total2RttSnippets: summarizeMs(wkWifi.t0Rows.map(r => r.totalMs)),
        },
        tier1Hybrid: {
          rtt1RankedIds: summarizeMs(wkWifi.t1Rows.map(r => r.rtt1Ms)),
          total2RttSnippets: summarizeMs(wkWifi.t1Rows.map(r => r.totalMs)),
          minDecodedSnippets: Math.min(...wkWifi.t1Rows.map(r => r.textsLen)),
        },
      };
    }

    const wkLog = cdn.getLog();
    result.headCalls = wkLog.requests.filter(r => r.method === "HEAD").length;
    result.multiRangeViolations = wkLog.multiRangeViolations.length;
    result.httpVersionsObserved = [...new Set(wkLog.requests.map(r => r.httpVersion))];
    result.maxInFlightRangesObserved = wkLog.maxInFlightRanges;

    const proc = browser.process?.();
    if (proc?.pid) {
      const tree = queryProcessTreeRssKb([proc.pid]);
      result.webkitProcessTreeRssMiB = round(tree.totalKb / 1024, 2);
      recordPeakRss(tree.totalKb * 1024 + process.memoryUsage().rss);
    }

    console.log("[Pass D] WebKit:", JSON.stringify({
      cacheBackend: result.cacheBackend,
      httpVersions: result.httpVersionsObserved,
      wasmCompileErrors: result.wasmCompileErrors.length,
      tier1Parity: result.tier1Parity.pass,
      s16Ms: result.tier1Speed["S=16"].wall.p50Ms,
      s32Ms: result.tier1Speed["S=32"].wall.p50Ms,
      mangroveMs: result.tier1Speed.baselineQuery.wall.p50Ms,
      goldenPass: result.goldenSample.pass,
      crossEngine: result.crossEngineVsChromium?.pass ?? null,
      wifi50T0P95: result.wifi50Scale149m?.tier0Sparse.total2RttSnippets.p95Ms ?? null,
      wifi50T1P95: result.wifi50Scale149m?.tier1Hybrid.total2RttSnippets.p95Ms ?? null,
      pageErrors: result.pageErrors.length,
      consoleErrors: result.consoleErrors.length,
    }));
  } finally {
    cdn.setProfile("unthrottled");
    await browser.close();
  }

  return result;
}

// ---------------------------------------------------------------------------
// Gate Summary Computation (100% Honest, Zero Fudging)
// ---------------------------------------------------------------------------

// A gate is "passed", "failed" (measured and missed its limit) or "missing" (no result to judge).
// Required gates decide the exit status; advisory gates are reported but never block.
const sampleNote = s => (s?.status === "measured" ? "measured" : `${s?.status ?? "missing"}: ${s?.reason ?? "no sample"}`);
const parityNote = p => (p
  ? { maxAbs: p.maxAbsDiff, setOverlap: `${p.setOverlap}/${p.total}`, exactPrefix: `${p.exactOrder}/${p.total}`, reason: p.reason }
  : null);

export function buildGateSummary({ passA, passB, passC, passD, payload = null }) {
  const gates = {};
  const set = (k, passed, observed, target, required = true) => {
    const status = passed === null || passed === undefined ? "missing" : passed ? "passed" : "failed";
    gates[k] = { passed: status === "passed", status, required, observed, target };
  };
  const memoryGates = (k, m) => {
    const ua = m.measureUserAgentSpecificMemory;
    set(`${k}_ua_lt_80mb`, m.passUaOnlyLt80MB,
      ua?.status === "measured" ? { bytes: ua.bytes, decimalMB: ua.decimalMB } : sampleNote(ua),
      "< 80,000,000 B (UA only)");
    set(`${k}_combined_lt_80mb`, m.passCombinedLt80MB,
      m.combinedUaPlusWasmBytes != null
        ? { bytes: m.combinedUaPlusWasmBytes, decimalMB: m.combinedUaPlusWasmDecimalMB }
        : { ua: sampleNote(ua), wasm: sampleNote(m.wasmLinearMemory) },
      "< 80,000,000 B (UA + WASM linear)");
  };

  for (const mod of payload ?? []) {
    set(`payload_wasm_${mod.module.replace(/[^A-Za-z0-9]+/g, "_")}_gzip_lt_200kb`,
      mod.gzip9Bytes < WASM_GZIP_LIMIT_BYTES, { gzip9Bytes: mod.gzip9Bytes, rawBytes: mod.rawBytes },
      "< 200,000 B gzip -9 (fs-foeq)");
  }

  if (passA) {
    set("passA_coop_off_crossOriginIsolated_false", passA.crossOriginIsolated === false, passA.crossOriginIsolated, false);
    if (passA.brotliSafety) {
      set("passA_brotli_whole_yes_shards_never", passA.brotliSafety.pass, {
        fsq1Br: passA.brotliSafety.fsq1BrServed,
        wasmBr: passA.brotliSafety.wasmBrServed,
        shardCompressed: passA.brotliSafety.shardRequestsCompressed,
      }, "whole=br, shards=0");
    }
    if (passA.tier1Parity) {
      set("passA_tier1_parity_8of8", passA.tier1Parity.pass, {
        minCos: passA.tier1Parity.minCosVsFp32,
        maxAbsFp32: passA.tier1Parity.maxAbsVsFp32,
        zeroNormExact: passA.tier1Parity.zeroNormExactZero,
      }, "min_cos>=0.9999, max_abs_fp32<=2e-4");
    }
    if (passA.tier1Speed) {
      const s16 = passA.tier1Speed.searchWorkerB1TokenIds["S=16"].wall.p50Ms;
      const s32 = passA.tier1Speed.searchWorkerB1TokenIds["S=32"].wall.p50Ms;
      const mg = passA.tier1Speed.searchWorkerEncodeTextBaseline["B=1"].wall.p50Ms;
      set("passA_tier1_s16_1t_p50_le_15ms", s16 <= 15.0, s16, "<= 15.0 ms");
      set("passA_tier1_mangrove_1t_p50_le_15ms", mg <= 15.0, mg, "<= 15.0 ms (beats 20.7 ms Wave 1B)");
      set("passA_tier1_s32_1t_p50_le_15ms_stretch", s32 <= 15.0, s32, "<= 15.0 ms");
      set("passA_tier1_s32_1t_p50_le_25ms_kill", s32 <= 25.0, s32, "<= 25.0 ms");
    }
    if (passA.tier1CpuThrottle4x) {
      const mg4 = passA.tier1CpuThrottle4x.baselineQuery.wall.p50Ms;
      const s324 = passA.tier1CpuThrottle4x["S=32"].wall.p50Ms;
      set("passA_tier1_4x_throttle_mangrove_le_60ms", mg4 <= 60.0, mg4, "<= 60.0 ms");
      set("passA_tier1_4x_throttle_s32_le_60ms", s324 <= 60.0, s324, "<= 60.0 ms");
    }
    if (passA.modeA) {
      const p = passA.modeA.parity;
      set("passA_modeA_osq4b_parity_le_1e4",
        p.wasmIdMiss === 0 && p.worstWasmVsRef <= 1e-4 && p.splitIdMiss === 0 && p.worstSplitVsRef <= 1e-4,
        { worstWasm: p.worstWasmVsRef, worstSplit: p.worstSplitVsRef, splitIdMiss: p.splitIdMiss },
        "<= 1e-4, 0 ID misses");
      set("passA_modeA_wasm_full_speedup_ge_4x", passA.modeA.minSpeedupWasmFull >= 4.0, passA.modeA.minSpeedupWasmFull, ">= 4.0x across B=1..16");
      if (passA.modeA.minSpeedupSplitOsq4b !== null) {
        set("passA_modeA_split_osq4b_speedup_ge_4x", passA.modeA.minSpeedupSplitOsq4b >= 4.0, passA.modeA.minSpeedupSplitOsq4b, ">= 4.0x across B=1..16");
      }
      const rC2 = passA.modeA.streamingCases.case2_relocated_range?.unpackPeakRatioEst;
      set("passA_modeA_streaming_unpack_peak_le_1_15x",
        passA.modeA.streamingCases.case2_relocated_range?.streamingSplitOsq === true && rC2 <= 1.15,
        rC2, "<= 1.15x");
    }
    if (passA.modeBSample) {
      set("passA_modeB_sample_golden_20of20", passA.modeBSample.golden.pass, {
        denseMinOverlap: passA.modeBSample.golden.denseMinSetOverlap,
        hybridMinOverlap: passA.modeBSample.golden.hybridMinSetOverlap,
        snippetsBitExact: passA.modeBSample.golden.snippetsBitExact,
      }, "10/10 overlap & 20/20 snippets");
      const cs = passA.modeBSample.coldStart;
      set("passA_modeB_sample_cold_rounds_le_2_zero_head_multirange",
        cs.serverObservedRttRounds <= 2 && cs.headCalls === 0 && cs.multiRangeViolations === 0,
        { rounds: cs.serverObservedRttRounds, head: cs.headCalls, multiRange: cs.multiRangeViolations },
        "<= 2 rounds, 0 HEAD, 0 multi-range");
    }
    if (passA.modeBScale149m) {
      const cs = passA.modeBScale149m.coldStartWifi50;
      set("passA_modeB_149m_cold_rounds_le_2_le_15mb",
        cs.serverObservedRttRounds <= 2 && cs.headCalls === 0 && cs.multiRangeViolations === 0 && cs.coldStartTotalDecimalMB <= 15.0,
        { rounds: cs.serverObservedRttRounds, coldMB: cs.coldStartTotalDecimalMB, head: cs.headCalls, multiRange: cs.multiRangeViolations },
        "<= 2 rounds, <= 15.0 MB");
      const w = passA.modeBScale149m.wifi50ServerShaped;
      set("passA_modeB_149m_wifi50_t0_rtt1_p95_le_180ms", w.tier0Sparse.rtt1RankedIds.p95Ms <= 180.0, w.tier0Sparse.rtt1RankedIds.p95Ms, "<= 180.0 ms");
      set("passA_modeB_149m_wifi50_t0_2rtt_p95_le_250ms", w.tier0Sparse.total2RttSnippets.p95Ms <= 250.0, w.tier0Sparse.total2RttSnippets.p95Ms, "<= 250.0 ms");
      set("passA_modeB_149m_wifi50_t1_rtt1_p95_le_180ms", w.tier1Hybrid.rtt1RankedIds.p95Ms <= 180.0, w.tier1Hybrid.rtt1RankedIds.p95Ms, "<= 180.0 ms");
      set("passA_modeB_149m_wifi50_t1_2rtt_p95_le_275ms", w.tier1Hybrid.total2RttSnippets.p95Ms <= 275.0, w.tier1Hybrid.total2RttSnippets.p95Ms, "<= 275.0 ms");
      const lte = passA.modeBScale149m.lte15ServerShaped;
      set("passA_modeB_149m_lte15_zero_timeouts", lte.timeouts === 0 && lte.coldStart?.ok === true, { timeouts: lte.timeouts, coldOk: lte.coldStart?.ok }, "0 timeouts");
    }
    if (passA.warmOpfsReload) {
      set("passA_warm_opfs_reload_lt_150ms_zero_meta_gets", passA.warmOpfsReload.pass, {
        unthrMs: passA.warmOpfsReload.warmUnthrottled.initMs,
        wifi50Ms: passA.warmOpfsReload.warmWifi50.initMs,
        metaGets: passA.warmOpfsReload.warmUnthrottled.serverMetaBinGets,
      }, "< 150 ms, 0 startup meta GETs");
    }
  }

  if (passB) {
    set("passB_coop_on_crossOriginIsolated_true", passB.crossOriginIsolated === true, passB.crossOriginIsolated, true);
    if (passB.modeBSampleTier1) memoryGates("passB_mem_modeB_sample_tier1", passB.modeBSampleTier1);
    if (passB.modeBScale149mTier1) memoryGates("passB_mem_modeB_149m_tier1", passB.modeBScale149mTier1);
    if (passB.modeAFiqa50kTier1) memoryGates("passB_mem_modeA_50k_tier1", passB.modeAFiqa50kTier1);
    if (passB.webgpuTopR) {
      for (const [k, v] of Object.entries(passB.webgpuTopR)) {
        if (!v || !v.shader) continue;
        set(`passB_webgpu_topR_${k}_readback_le_3088b`, v.readbackPass, {
          backend: v.backend,
          readbackB: v.loadSearchReadbackBytes,
          observedCopyB: v.observedCopyBufferBytes,
          directR384ReadbackB: v.directReadbackBytes,
          invalidFlag: v.directInvalidFlag,
        }, "webgpu, <= 3,088 B readback, R=384 direct = 3,088 B");
        set(`passB_webgpu_topR_${k}_vs_exact_js_fp32`, v.topRParityVsExactJsFp32?.pass,
          parityNote(v.topRParityVsExactJsFp32), "R=384 within 2e-5 of exact FP32 scan");
        set(`passB_webgpu_topR_${k}_top10_vs_python_ref`, v.top10ParityVsPythonRef?.pass,
          parityNote(v.top10ParityVsPythonRef), "final top-10 within 2e-5 of Python reference");
        set(`passB_webgpu_topR_${k}_vs_wasm_cpu`, v.topRParityVsWasmCpu?.pass,
          parityNote(v.topRParityVsWasmCpu), "approximate WASM CPU shortlist overlap (reported only)", false);
        const cf = v.wasmCpuFinal;
        set(`passB_wasm_cpu_${k}_final_top10_vs_python_ref`,
          cf ? cf.backend === "cpu" && cf.detail === "WASM CPU" && cf.top10ParityVsPythonRef?.pass === true : null,
          cf ? { backend: cf.backend, detail: cf.detail, ...parityNote(cf.top10ParityVsPythonRef) } : null,
          "WASM CPU final top-10 within 2e-5 of Python reference");
      }
      if (passB.webgpuTopR.pq4dAutoModeWithWasmDir) {
        const am = passB.webgpuTopR.pq4dAutoModeWithWasmDir;
        set(
          "passB_pq4d_auto_mode_with_wasm_dir",
          am.detail !== "WebGPU failed the CPU score check" && am.scanMs !== null,
          am,
          "preferGpu() passes exact FP32 check and completes timing race",
        );
      }
    }
  }

  if (passC) {
    if (passC.opfsDeniedFallback) set("passC_opfs_denied_ram_fallback", passC.opfsDeniedFallback.pass, passC.opfsDeniedFallback.cacheBackend, "ram_fallback & 20/20 golden");
    if (passC.etagRotation) set("passC_etag_rotation_zero_stale", passC.etagRotation.pass, {
      sawIfRange200: passC.etagRotation.v2SawIfRangeHttp200,
      v2Inv: passC.etagRotation.v2EtagInvalidations,
      v3Inv: passC.etagRotation.v3EtagInvalidations,
    }, "etagInvalidations>0 & canary returned");
    if (passC.shardChurnOver32MiB) set("passC_shard_churn_over_32mib_pin_floor", passC.shardChurnOver32MiB.pass, {
      opfsRangeMiB: passC.shardChurnOver32MiB.opfs.rangeMiB,
      opfsEvictions: passC.shardChurnOver32MiB.opfs.cache.evictions,
      opfsPinnedEvictions: passC.shardChurnOver32MiB.opfs.cache.pinnedEvictions,
      ramEvictions: passC.shardChurnOver32MiB.ramFallback.cache.evictions,
    }, ">32 MiB, evictions>0, pinnedEvictions=0");
    if (passC.webgpuMapAsyncFailover) set("passC_webgpu_mapAsync_failover", passC.webgpuMapAsyncFailover.pass, {
      before: passC.webgpuMapAsyncFailover.beforeBackend,
      after: passC.webgpuMapAsyncFailover.afterBackend,
      sameIds: passC.webgpuMapAsyncFailover.sameTop10Ids,
    }, "webgpu -> cpu, identical top-10");
    if (passC.sentinels) set("passC_sentinels_all", passC.sentinels.pass, {
      zeroNorm: passC.sentinels.zeroNormDoc?.pass,
      fssp2: passC.sentinels.fssp0002EmptyDocs?.pass,
      modeB: passC.sentinels.modeBQueries?.pass,
    }, "all sentinels clean & recovery exact");
  }

  if (passD) {
    set("passD_webkit_zero_wasm_compile_errors", passD.wasmCompileErrors.length === 0, passD.wasmCompileErrors.length, 0);
    set("passD_webkit_tier1_parity_8of8", passD.tier1Parity?.pass, {
      minCos: passD.tier1Parity?.minCosVsFp32,
      maxAbsFp32: passD.tier1Parity?.maxAbsVsFp32,
    }, "min_cos>=0.9999, max_abs_fp32<=2e-4");
    set("passD_webkit_golden_20of20_zdict_bit_exact", passD.goldenSample?.pass, {
      snippets: passD.goldenSample?.snippetsBitExact,
      denseOverlap: passD.goldenSample?.denseMinSetOverlap,
      hybridOverlap: passD.goldenSample?.hybridMinSetOverlap,
    }, "20/20 overlap & bit-exact zdict_32k");
    if (passD.crossEngineVsChromium) {
      set("passD_webkit_vs_chromium_bit_exact", passD.crossEngineVsChromium.pass, passD.crossEngineVsChromium, "all true");
    }
    set("passD_webkit_zero_errors_head_multirange",
      passD.pageErrors.length === 0 && passD.consoleErrors.length === 0 && passD.headCalls === 0 && passD.multiRangeViolations === 0,
      { pageErrors: passD.pageErrors.length, consoleErrors: passD.consoleErrors.length, head: passD.headCalls, multiRange: passD.multiRangeViolations },
      "all 0");
  }

  const allEntries = Object.entries(gates);
  const missed = required => allEntries.filter(([, v]) => v.required === required && !v.passed).map(([k]) => k);
  const failedGates = missed(true);
  return {
    ok: allEntries.length > 0 && failedGates.length === 0,
    totalGates: allEntries.length,
    passedGates: allEntries.filter(([, v]) => v.passed).length,
    failedGates,
    advisoryMisses: missed(false),
    gates,
  };
}

// Print one actionable line per gate that did not pass; return the process exit status.
export function reportGateSummary(summary, log = console.log) {
  log(`\n=== GATE SUMMARY (${summary.passedGates}/${summary.totalGates} passed) ===`);
  for (const [k, g] of Object.entries(summary.gates)) {
    if (g.passed) continue;
    const label = !g.required ? "ADVISORY" : g.status === "missing" ? "MISSING" : "FAILED";
    log(`${label} ${k}: observed ${JSON.stringify(g.observed)}; target ${JSON.stringify(g.target)}`);
  }
  const why = summary.totalGates === 0
    ? "no gate ran; pass fixtures for at least one check"
    : `${summary.failedGates.length} required gate(s) did not pass`;
  log(summary.ok ? "RESULT: PASS" : `RESULT: FAIL (${why})`);
  return summary.ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Main Entrypoint
// ---------------------------------------------------------------------------

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const { chromium, webkit } = require("playwright");

  const tStart = performance.now();
  const swapStartMiB = readSwapUsedMiB();
  let peakJobRssBytes = process.memoryUsage().rss;
  const recordPeakRss = bytes => {
    if (Number.isFinite(bytes) && bytes > peakJobRssBytes) peakJobRssBytes = bytes;
  };

  const baseTmp = opts.workDir ? path.resolve(opts.workDir) : os.tmpdir();
  await mkdir(baseTmp, { recursive: true });
  const tmpRoot = await mkdtemp(path.join(baseTmp, "vpack-chaos-3b-"));

  let tlsCreds = null;
  if (!opts.http1) {
    try {
      tlsCreds = generateSelfSignedCert(tmpRoot);
    } catch (err) {
      console.warn(`[warn] openssl unavailable (${err.message}); falling back to HTTP/1.1 loopback`);
    }
  }

  const golden = opts.bundle
    ? JSON.parse(await readFile(path.join(opts.bundle, "golden_queries.json"), "utf8"))
    : null;
  const parityData = opts.parity ? JSON.parse(await readFile(opts.parity, "utf8")) : null;
  const baseline = opts.baselineReceipt ? JSON.parse(await readFile(opts.baselineReceipt, "utf8")) : null;

  let chaosBundleDir = null;
  if (opts.bundle && opts.passes.has("C")) {
    chaosBundleDir = path.join(tmpRoot, "chaos_bundle_copy");
    await cp(opts.bundle, chaosBundleDir, { recursive: true });
  }

  let passA = null;
  let passB = null;
  let passC = null;
  let passD = null;
  let wasmBrSizes = null;

  try {
    // Non-isolated Mock CDN (COOP/COEP OFF) for Pass A, Pass C, Pass D
    if (opts.passes.has("A") || opts.passes.has("C") || opts.passes.has("D")) {
      const cdnOff = await createMockCdnServer({
        opts,
        isolate: false,
        tlsCreds,
        chaosBundleDir,
        python: opts.python,
      });
      wasmBrSizes = cdnOff.getWasmBrSizes();
      try {
        if (opts.passes.has("A")) {
          passA = await runPassA({ chromium, opts, cdn: cdnOff, golden, parityData, tmpRoot, recordPeakRss });
        }
        if (opts.passes.has("C")) {
          passC = await runPassC({ chromium, opts, cdn: cdnOff, golden, tmpRoot, recordPeakRss });
        }
        if (opts.passes.has("D")) {
          passD = await runPassD({
            webkit,
            opts,
            cdn: cdnOff,
            golden,
            parityData,
            chromiumFingerprint: passA?.modeBSample?.crossEngineFingerprint || null,
            recordPeakRss,
          });
        }
      } finally {
        await cdnOff.close();
      }
    }

    // Isolated Mock CDN (COOP/COEP ON) for Pass B
    if (opts.passes.has("B")) {
      const cdnOn = await createMockCdnServer({
        opts,
        isolate: true,
        tlsCreds,
        chaosBundleDir: null,
        python: opts.python,
      });
      if (!wasmBrSizes) wasmBrSizes = cdnOn.getWasmBrSizes();
      try {
        passB = await runPassB({ chromium, opts, cdn: cdnOn, golden, baseline, recordPeakRss });
      } finally {
        await cdnOn.close();
      }
    }
  } finally {
    await rm(tmpRoot, { recursive: true, force: true });
  }

  const nodeMaxRssBytes = (process.resourceUsage().maxRSS || 0) * 1024;
  recordPeakRss(nodeMaxRssBytes);
  const swapEndMiB = readSwapUsedMiB();
  const swapDeltaMiB = round(swapEndMiB - swapStartMiB, 2);
  const elapsedSec = round((performance.now() - tStart) / 1000, 2);

  // Strip bulky snippet arrays from crossEngineFingerprint before writing final JSON receipt
  if (passA?.modeBSample?.crossEngineFingerprint) {
    delete passA.modeBSample.crossEngineFingerprint;
  }

  const wasmPayload = opts.wasmDir ? measureWasmPayload(opts.wasmDir) : null;
  const gateSummary = buildGateSummary({ passA, passB, passC, passD, payload: wasmPayload });
  const receipt = {
    // v2: gates carry status/required, failedGates lists only required gates, and memory samples
    // carry a status instead of null/0 for missing readings.
    schema: "wave3b_chaos_e2e_receipt.v2",
    timestampUtc: new Date().toISOString(),
    elapsedSec,
    environment: {
      platform: `${process.platform}/${process.arch}`,
      chip: readChipName(),
      cpuCores: os.cpus().length,
      totalMemGB: round(os.totalmem() / 1e9, 2),
      nodeVersion: process.version,
      http2Enabled: Boolean(tlsCreds && !opts.http1),
    },
    config: {
      passesRequested: [...opts.passes],
      warmupIters: opts.warmup,
      measuredIters: opts.iters,
      batchSizes: BATCH_SIZES,
      injectedFaults: [...opts.injectFaults],
    },
    wasmBrSizes,
    wasmPayload,
    passA,
    passB,
    passC,
    passD,
    hostMemoryAndUma: {
      peakJobRssBytes,
      peakJobRssMiB: round(peakJobRssBytes / ONE_MIB, 2),
      peakJobRssDecimalGB: round(peakJobRssBytes / 1e9, 4),
      nodeMaxRssMiB: round(nodeMaxRssBytes / ONE_MIB, 2),
      swapStartMiB: round(swapStartMiB, 2),
      swapEndMiB: round(swapEndMiB, 2),
      swapDeltaMiB,
      swapDeltaLeZero: swapDeltaMiB <= 0.0,
      umaBuckets: buildUmaBuckets(peakJobRssBytes),
    },
    gate_summary: gateSummary,
  };

  if (opts.out) {
    await mkdir(path.dirname(path.resolve(opts.out)), { recursive: true });
    await writeFile(opts.out, JSON.stringify(receipt, null, 2) + "\n", "utf8");
    console.log(`\nWrote receipt to ${opts.out}`);
  }
  const injected = [...opts.injectFaults].join(", ");
  console.log(`\nElapsed ${elapsedSec}s${injected ? `; injected faults: ${injected}` : ""}`);
  process.exitCode = reportGateSummary(gateSummary);
}

const invokedPath = process.argv[1] && fs.existsSync(process.argv[1]) ? fs.realpathSync(process.argv[1]) : null;
if (invokedPath === fs.realpathSync(fileURLToPath(import.meta.url))) {
  main().catch(err => {
    console.error("[chaos_e2e] FATAL:", err);
    process.exit(1);
  });
}
