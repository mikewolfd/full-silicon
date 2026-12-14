import { env, pipeline } from "/runtime/transformers.js";

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = "/models/";
env.backends.onnx.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
env.backends.onnx.wasm.wasmPaths = {
  mjs: "/runtime/ort-wasm-simd-threaded.mjs",
  wasm: "/runtime/ort-wasm-simd-threaded.wasm",
};

export async function loadEmbedder(queryPrefix) {
  const encoder = await pipeline("feature-extraction", "Xenova/bge-small-en-v1.5", {
    device: "wasm", dtype: "q8",
  });
  return async text => {
    const embedding = await encoder(queryPrefix + text, { pooling: "cls", normalize: true });
    return Array.from(embedding.data);
  };
}
