# EmbeddingGemma 2

Run from a configured Apple Silicon environment with the local workspace installed. The setup command downloads the prebuilt model assets. Use `--local-files-only` to use an existing model cache.

```sh
embeddinggemma-2 setup-weights
embeddinggemma-2 embed "A sample document"
embeddinggemma-2 index --input corpus.jsonl --output documents
embeddinggemma-2 search --index documents --retrieval-mode hybrid "sample"
```

Use JSON Lines records with `text` and optional `id` and `title` fields. The index command creates a new directory with uncompressed NumPy vectors and a document sidecar. Use `--no-docs-sidecar` to omit plain text if you need only vector search. The ID table is always retained. Rebuild earlier index files or directories from their original corpus.

The package uses the MIT license. Model weights and datasets retain their upstream terms.
