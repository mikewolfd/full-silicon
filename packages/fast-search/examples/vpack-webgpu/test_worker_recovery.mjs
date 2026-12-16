// Browser regression for fs-jhsm. Pass a web-target wasm-bindgen output directory.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";

const { chromium, webkit } = createRequire(import.meta.url)("playwright");
const wasmDir = process.argv[2];
if (!wasmDir) throw Error("Usage: node test_worker_recovery.mjs <wasm-bindgen-directory>");

const files = new Map();
for (const name of ["vpack.js", "search_worker.js", "container.js", "opfs_cache.js", "range_client.js"]) {
  files.set("/" + name, readFileSync(new URL(name, import.meta.url)));
}
for (const name of ["vpack_wasm.js", "vpack_wasm_bg.wasm"]) {
  files.set("/" + name, readFileSync(join(wasmDir, name)));
}

// Use the real on-disk formats and identical queries with different expected winners.
const tmp = mkdtempSync(join(tmpdir(), "worker-retry-"));
try {
  execFileSync(process.env.PYTHON || "python3", ["-c", `
import numpy as np
from pathlib import Path
from fast_search.vpack import write_vpack_v3
from fast_search.range_bundle import pack_range_bundle
x = np.random.default_rng(4427).normal(size=(128, 128)).astype("f")
x /= np.linalg.norm(x, axis=1, keepdims=True)
for winner in (7, 51):
    folder = Path(str(winner))
    vectors = np.roll(x, winner, axis=0)
    pack_range_bundle(vectors, [f"document {i} of {winner}" for i in range(len(x))],
                      folder, nlist=4, kmeans_iters=3, max_workers=1, bundle_id=str(winner))
    write_vpack_v3(folder / "dense.vpack", vectors, codec="osq_4b", use_metal=False)
x[0].tofile("query")
`], { cwd: tmp });
  files.set("/query", readFileSync(join(tmp, "query")));
  for (const id of ["7", "51"]) {
    for (const name of readdirSync(join(tmp, id))) {
      files.set("/" + id + "/" + name, readFileSync(join(tmp, id, name)));
    }
  }
} finally {
  rmSync(tmp, { recursive: true, force: true });
}

for (const fault of ["parse", "cache", "hold", "invalid-id"]) {
  const manifest = JSON.parse(files.get("/7/range_manifest.json"));
  if (fault === "cache") manifest.assets.ivfMeta.fileId = "inject-cache-failure";
  else if (fault === "invalid-id") manifest.bundleId = { toString: null };
  else {
    if (fault === "hold") Object.assign(manifest.assets.ivfMeta, { url: "/range-sibling", etag: null });
    const asset = manifest.assets.textMeta;
    asset.url = "/" + fault;
    asset.etag = null;
    asset.nbytes = 1;
  }
  files.set("/" + fault + ".json", Buffer.from(JSON.stringify(manifest)));
}
files.set("/parse", Buffer.of(0));
// A tiny encoder double lets us hold a model load across a collection swap.
files.set("/encoder.js", Buffer.from(`
export default function init() {}
export const Tier1EncoderHandle = {
  fromFsq1Bytes: () => ({ metaJson: () => '{"outputDim":128}', free() {} }),
};
`));
files.set("/", Buffer.from("<!doctype html><title>Worker recovery</title>"));

// Instrument lifecycle calls inside a real module worker, without modifying production sources.
files.set("/probe.js", Buffer.from(`
import * as wasm from "./vpack_wasm.js";
import { OpfsLruCache } from "./opfs_cache.js";
import "./search_worker.js";
let handles = 0, caches = 0, release;
for (const [type, method] of [[wasm.VpackIndexHandle, "fromVpackBytes"],
                              [wasm.IvfRslmShardEngine, "fromMetaBytes"],
                              [wasm.SparseEngineHandle, "fromRangeMetaBytes"]]) {
  const create = type[method];
  type[method] = function (...args) {
    const handle = create.apply(type, args);
    handles++;
    const free = handle.free.bind(handle);
    handle.free = () => { free(); handles--; };
    return handle;
  };
}
const open = OpfsLruCache.open;
OpfsLruCache.open = async options => {
  const cache = await open(options);
  caches++;
  const close = cache.close.bind(cache);
  cache.close = () => { close(); caches--; };
  const reconcile = cache.reconcileAssetEtag.bind(cache);
  cache.reconcileAssetEtag = async (id, etag) => {
    if (id === "inject-cache-failure") throw Error("injected cache failure");
    return reconcile(id, etag);
  };
  return cache;
};
const fetchAsset = self.fetch.bind(self);
self.fetch = async (url, options) => {
  const path = new URL(url).pathname;
  if (path.endsWith("-sibling")) {
    // Keep another body open until the failed initializer cancels its downloads.
    return new Response(new ReadableStream({
      start(controller) {
        options.signal.addEventListener("abort", () => {
          postMessage({ event: "cancelled", data: path });
          controller.error(options.signal.reason);
        }, { once: true });
      },
    }));
  }
  if (path === "/late-encoder") {
    // Send the headers now, then finish a pending read even if the load is aborted.
    return new Response(new ReadableStream({
      async start(controller) {
        postMessage({ event: "paused" });
        await new Promise(resolve => { release = resolve; });
        controller.enqueue(new Uint8Array([1]));
        controller.close();
      },
    }));
  }
  if (path === "/hold") {
    postMessage({ event: "paused" });
    await new Promise(resolve => { release = resolve; });
    return new Response(null, { status: 503 });
  }
  return fetchAsset(url, options);
};
self.addEventListener("message", ({ data }) => {
  if (data.type !== "stats") return;
  postMessage({ event: "resources", data: { handles, caches } });
  if (data.payload.release) release();
}, { capture: true });
`));

const server = createServer((req, res) => {
  const bytes = files.get(req.url);
  if (!bytes) return res.writeHead(404).end();
  res.setHeader("Content-Type", req.url === "/" ? "text/html" : req.url.endsWith(".js")
    ? "text/javascript" : req.url.endsWith(".wasm") ? "application/wasm" : "application/octet-stream");
  const range = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range || "");
  if (!range) return res.end(bytes);
  const [, lo, hi] = range;
  res.writeHead(206, { "Content-Range": "bytes " + lo + "-" + hi + "/" + bytes.length });
  res.end(bytes.subarray(+lo, +hi + 1));
});

async function exercise() {
  const { createSearchClient } = await import("/vpack.js");
  const failures = [], ready = [], cancelled = [], progress = [];
  const check = (ok, detail) => { if (!ok) failures.push(detail); };
  const c = createSearchClient({ workerUrl: "/probe.js" });
  c.on("tier0_ready", e => ready.push(e.mode));
  c.on("cancelled", path => cancelled.push(path));
  c.on("tier1_progress", e => progress.push(e));
  const wasmJsUrl = "/vpack_wasm.js";
  const offline = (id, extra = {}) => c.initOffline({
    wasmJsUrl, vpackUrl: "/" + id + "/dense.vpack", streamingSplitOsq: false, ...extra,
  });
  const range = (id, fault) => c.initRange({
    wasmJsUrl, manifestUrl: fault ? "/" + fault + ".json" : "/" + id + "/range_manifest.json",
    baseUrl: "/" + id + "/", autoLoadTier1: false,
  });
  const queryVec = new Float32Array(await (await fetch("/query")).arrayBuffer());
  const search = () => c.search({ queryVec, topK: 1, mode: "dense", fetchTexts: false, nprobe: 4 });
  async function winner(id) {
    const { ids } = await search();
    check(ids.length === 1 && ids[0] === id, "expected " + id + ", got " + ids);
  }
  async function unavailable(label, disposed) {
    const code = await search().then(() => "success", e => e.code);
    check(code === "NOT_INITIALIZED", label + " search: " + code);
    const counts = new Promise(resolve => {
      const off = c.on("resources", data => { off(); resolve(data); });
    });
    const stats = await c.stats({ includeAssets: true });
    const { handles, caches } = await counts;
    check(!stats.mode && !stats.cache && !stats.denseMeta && !stats.assets, label + " leaked metadata");
    if (disposed) check(!handles && !caches, label + " leaked handles/cache: " + handles + "/" + caches);
  }
  try {
    for (const init of [offline, range]) {
      await init(7);
      await winner(7);
      const name = init === range ? "range" : "offline";
      const paused = new Promise(resolve => c.on("paused", resolve));
      const first = init === range ? range(7, "hold") : offline(7, {
        textMetaUrl: "/hold", textFramesUrl: "/offline-sibling",
      });
      const failed = first.catch(e => e.message);
      await Promise.race([paused, first]);
      await unavailable(name + " pending", false);
      const retry = init(51);
      await c.stats({ release: true });
      check(String(await failed).includes("503"), name + " expected fetch failure");
      await retry;
      check(cancelled.includes("/" + name + "-sibling"), name + " left a sibling download running");
      await winner(51);
      const invalid = init === range ? range(7, "parse") : offline(7, { textMetaUrl: "/parse" });
      const message = await invalid.then(() => "", e => e.message);
      check(message.includes("Container truncated"), name + " expected parse failure: " + message);
      await unavailable(name + " parse failure", true);
    }
    const error = await range(7, "cache").then(() => "", e => e.message);
    check(error === "injected cache failure", "cache injection: " + error);
    await unavailable("cache failure", true);
    const before = ready.length;
    const rejected = await range(7, "invalid-id").then(() => false, () => true);
    check(rejected && ready.length === before, "malformed bundle ID published ready");
    await unavailable("malformed bundle ID", true);
    await offline(51);
    await winner(51);
    const paused = new Promise(resolve => c.on("paused", resolve));
    const encoder = c.loadTier1Encoder({ encWasmJsUrl: "/encoder.js", fsq1Url: "/late-encoder" });
    await Promise.race([paused, encoder]);
    await range(7);
    const progressBeforeRelease = progress.length;
    await c.stats({ release: true });
    const stale = await encoder.then(() => "success", e => e.code);
    check(stale === "REINITIALIZED", "late encoder returned " + stale);
    check(progress.length === progressBeforeRelease, "late encoder emitted progress after collection change");
    check((await c.stats()).tier === 0, "late encoder activated for a different collection");
    await winner(7);
    await c.loadTier1Encoder({ encWasmJsUrl: "/encoder.js", fsq1Url: "/query" });
    check((await c.stats()).tier === 1, "replacement encoder unavailable");
    await offline(51);
    check((await c.stats()).tier === 0, "old encoder carried into offline collection");
    await winner(51);
    check(ready.join() === "offline,offline,range,range,offline,range,offline", "ready events: " + ready);
    return { failures, ready };
  } finally {
    c.close();
  }
}

await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
const timer = setTimeout(() => { throw Error("Worker test timed out"); }, 60000);
try {
  const failures = [];
  for (const engine of [chromium, webkit]) {
    const opts = engine === chromium && process.env.CHROME_BIN
      ? { executablePath: process.env.CHROME_BIN } : {};
    const browser = await engine.launch(opts);
    try {
      const page = await browser.newPage();
      await page.goto("http://127.0.0.1:" + server.address().port);
      const result = await page.evaluate(exercise);
      console.log(engine.name(), browser.version(), JSON.stringify(result));
      failures.push(...result.failures);
    } finally {
      await browser.close();
    }
  }
  assert.deepEqual(failures, []);
} finally {
  clearTimeout(timer);
  server.close();
}
