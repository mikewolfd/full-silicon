# Full Silicon

Run language models, embeddings, document recognition and decision scoring on Apple Silicon. The runtime accepts local checkpoints and compatible prebuilt models.

## Getting started

Use Python 3.13, uv and the Xcode command line tools. Set up the small embedding model and start the local API.

```sh
make build
make serve
```

For the complete development environment, run `make uv-sync`. Use `.venv/bin/full-silicon models` to list the models available locally. Model downloads may require accepting separate terms with their publishers.

| Task | Commands |
| --- | --- |
| Serve or inspect models | `full-silicon`, `full-silicon-serve` |
| Generate or extract text | `gemma4`, `gpt-oss`, `fast-qwen3`, `fast-qwen4` |
| Encode documents | `bge-small`, `embeddinggemma-2`, `fast-pplx` |
| Search vectors and text | [fast-search](packages/fast-search/README.md) |
| Read documents and score decisions | [fast-ocr](packages/fast-ocr/README.md), [decision-models](packages/fast-decision-models/README.md) |
| Manage local workloads | [fast-worker](packages/fast-worker/README.md), [fast-agent](packages/fast-agent/README.md) |

Use `--help` on each command for setup, supported inputs and runtime options. Run `make leak-check` and `make test-cpu-pausable` before submitting changes.

## Compatibility

Fast Search keeps normalized float32 vectors as the default and reads existing NumPy index directories. For smaller indexes, see [compressed search and reranking](packages/fast-search/README.md#compressed-search). Keep the original vectors until you verify retrieval quality for your workload.

Use standard checkpoints supported by the selected engine. If a loader rejects a specialized checkpoint, select a compatible model. Long-context and high-batch requests may have different memory requirements. Confirm headroom and output quality before deploying large workloads.

## License

The [MIT license](LICENSE) applies to the distributed source subject to the notices in each package. Model weights, datasets and other third-party material retain their own terms.
