# Perplexity contextual embeddings

Run from a configured Apple Silicon environment with the local workspace installed. The setup command downloads the prebuilt model assets. Use `--local-files-only` to use an existing model cache.

```sh
fast-pplx setup-weights
fast-pplx embed "A sample document"
fast-pplx index --input corpus.jsonl --output documents
fast-pplx search --index documents --retrieval-mode hybrid "sample"
```

Use JSON Lines records with `text` and optional `id` and `title` fields. The index command creates a new directory with uncompressed NumPy vectors and a document sidecar. Use `--no-docs-sidecar` to omit plain text if you need only vector search. The ID table is always retained. Rebuild earlier index files or directories from their original corpus.

The package uses the MIT license. Model weights and datasets retain their upstream terms.

## Credits

Parts of the embedding and attention runtime derive from [zm2231/pplx-context-mlx](https://github.com/zm2231/pplx-context-mlx), Copyright 2026 Merchantry LLC, MIT. The Metal GDN kernels draw from [MLX LM](https://github.com/ml-explore/mlx-lm), MIT.
