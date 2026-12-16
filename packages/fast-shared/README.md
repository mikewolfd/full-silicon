# fast-shared

Shared runtime for the Full Silicon model engines. It includes hardware checks, memory budgeting, batch processing, model serving, structured decoding and live attention caches.

## Getting started

Use Python 3.12 or newer. The GPU and Core ML components require Apple Silicon. From the repository root, run the following commands.

```sh
uv sync --package fast-shared --inexact
.venv/bin/full-silicon-hw-check
.venv/bin/full-silicon --help
```

The package loads platform-specific modules only when requested. Use `fast_search` for indexing and retrieval.

## Acknowledgments

[`zm2231/pplx-context-mlx`](https://github.com/zm2231/pplx-context-mlx) (Copyright 2026 Merchantry LLC, MIT License) inspired the `proc_pid_rusage` OS footprint helpers, memmap `.safetensors` loader (`MappedEmbedding`), `tile_aligned_slices`, and MLX cache discipline.

[MIT license](LICENSE)
