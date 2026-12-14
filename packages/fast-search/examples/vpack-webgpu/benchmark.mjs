// Run with Node and Playwright. Each browser opens the same local VPack demo.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { once } from "node:events";
import { createInterface } from "node:readline";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const [python, pack, casesPath] = process.argv.slice(2);
assert.ok(python && Boolean(pack) === Boolean(casesPath), "Pass python [pack cases.json]");
const cases = casesPath && JSON.parse(await readFile(casesPath, "utf8"));
const serverScript = fileURLToPath(new URL("./serve.py", import.meta.url));

async function run(mode, { text = false, oneBit = false } = {}) {
  const args = [serverScript, "--port", "0"];
  if (!oneBit) args.push("--web-search");
  if (text) args.push("--bge");
  if (pack && !text && !oneBit) args.push("--pack", pack);
  if (mode === "webgpu") args.push("--gpu");
  if (mode === "cpu") args.push("--no-gpu");
  const server = spawn(python, args, { stdio: ["ignore", "pipe", "inherit"] });
  const lines = createInterface({ input: server.stdout });
  let browser;
  try {
    const { value } = await lines[Symbol.asyncIterator]().next();
    assert.match(value || "", /^VPack search ready at http:\/\/127\.0\.0\.1:/);
    const disable = mode === "cpu" || mode === "unavailable";
    browser = await chromium.launch({
      channel: "chrome",
      args: disable ? ["--disable-gpu", "--disable-features=WebGPU"] : ["--enable-gpu"],
    });
    const page = await browser.newPage();
    if (disable) await page.addInitScript(() => {
      delete DataView.prototype.getFloat16;
      Object.defineProperty(navigator, "gpu", { value: undefined });
    });
    page.on("pageerror", error => console.error(error.message));
    await page.goto(value.split(" ").pop());
    await page.waitForFunction(() => !document.querySelector("#search").disabled ||
      !document.querySelector("#status").textContent.startsWith("Loading"));
    assert.equal(await page.locator("#search").isEnabled(), true, await page.locator("#status").textContent());
    if (text || oneBit || !pack) {
      await page.locator("#search").click();
      await page.waitForFunction(() => !document.querySelector("#search").disabled);
      const status = await page.locator("#status").textContent();
      assert.equal(status, text ? "Search complete." : "Top 10 matches native VPack.");
      if (text) assert.equal(await page.locator("tbody td").first().textContent(), "0");
      return { mode, text, oneBit, status, backend: await page.locator("#adapter").textContent() };
    }

    const result = await page.evaluate(async queries => {
      const { loadSearch } = await import("/vpack.js");
      let detail;
      const { info, search } = await loadSearch({ onBackend: (_, message) => { detail = message; } });
      await search(queries[0]);
      const ms = [], ids = [];
      for (const q of queries) {
        const t = performance.now();
        const hits = await search(q);
        ms.push(performance.now() - t);
        ids.push(hits.map(hit => hit.row));
      }
      ms.sort((a, b) => a - b);
      const backend = info.backend;
      if (backend === "webgpu") {
        // Fail readback on the next request and verify it retries without reloading the pack.
        GPUBuffer.prototype.mapAsync = async () => { throw new Error("test readback failure"); };
        const retry = await search(queries[0]);
        if (info.backend !== "cpu" || retry.some((hit, i) => hit.row !== ids[0][i])) {
          throw new Error("CPU retry lost the original query");
        }
      }
      return { ids, backend, scanMs: info.scanMs, rows: info.rows,
        detail: backend === "webgpu" ? "CPU retry verified" : detail,
        medianMs: ms[Math.floor(ms.length / 2)], p95Ms: ms[Math.ceil(ms.length * 0.95) - 1] };
    }, cases.vec);
    if (disable) assert.equal(result.backend, "cpu");
    if (result.scanMs) assert.equal(result.backend, result.scanMs.cpu <= result.scanMs.webgpu ? "cpu" : "webgpu");
    const common = result.ids.reduce((n, ids, i) => n + ids.filter(id => cases.ids[i].includes(id)).length, 0);
    return { mode, ...result, common, total: cases.ids.length * 10 };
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

let cpu;
for (const mode of ["cpu", "unavailable", "webgpu", "auto"]) {
  const { ids, ...summary } = await run(mode);
  console.log(JSON.stringify(summary));
  if (mode === "cpu") cpu = ids;
  else assert.deepEqual(ids, cpu);
}
for (const options of [{ text: true }, { oneBit: true }]) {
  for (const mode of ["unavailable", "webgpu"]) console.log(JSON.stringify(await run(mode, options)));
}
