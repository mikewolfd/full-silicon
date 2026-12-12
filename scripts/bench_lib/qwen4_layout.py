"""Predict native Qwen4 loader order and pending tensor bytes without reading tensor payloads.

The defaults pin the oQ3e checkpoint in docs/benchmarks/codec-screen/startup-control.json.
The output models logical bytes only. It does not measure physical allocation or cached pages.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re


INDEX_SHA256 = "f9ee3f3968bc95d3b30fe86ea11dc5434c5214643f1c67db0cdbe386751df7fe"
CONFIG_SHA256 = "8bba34b6e1de72d0c1f3bf350d4e24379e9443bf75c03e3ffcc641d2d8973fc4"
MAX_METADATA = 8 << 20
WIDTH = {
    "BOOL": 1, "U8": 1, "I8": 1,
    "U16": 2, "I16": 2, "BF16": 2, "F16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate metadata key {key}")
        obj[key] = value
    return obj


def _metadata(path, digest):
    with path.open("rb") as f:
        data = f.read(MAX_METADATA + 1)
    if len(data) > MAX_METADATA or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"size or digest mismatch for {path.name}")
    return json.loads(data, object_pairs_hook=_unique)


def _natural(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _header(path, keys):
    # Unbuffered positional reads keep Python from reading ahead into tensor data.
    with path.open("rb", buffering=0) as f:
        fd = f.fileno()
        size = os.fstat(fd).st_size
        length = int.from_bytes(os.pread(fd, 8, 0), "little")
        if not 0 < length <= min(size - 8, MAX_METADATA):
            raise ValueError(f"invalid header length for {path.name}")
        raw = os.pread(fd, length, 8)
        if len(raw) != length:
            raise ValueError("truncated shard header")
    tensors = json.loads(raw, object_pairs_hook=_unique)
    tensors.pop("__metadata__", None)
    if tensors.keys() != keys:
        raise ValueError(f"index and header keys differ for {path.name}")
    ranges = []
    for name, info in tensors.items():
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        width = WIDTH.get(info.get("dtype"))
        if (not width or not isinstance(shape, list) or not all(_natural(d) and d > 0 for d in shape)
                or not isinstance(offsets, list) or len(offsets) != 2 or not all(map(_natural, offsets))
                or offsets[1] - offsets[0] != width * math.prod(shape)):
            raise ValueError(f"invalid tensor metadata for {name}")
        ranges.append((*offsets, name))
    cursor = 0
    sizes = {}
    for start, end, name in sorted(ranges):
        if start != cursor:
            raise ValueError(f"noncontiguous tensor offsets in {path.name}")
        sizes[name] = end - start
        cursor = end
    if cursor + length + 8 != size:
        raise ValueError(f"tensor payload size mismatch for {path.name}")
    return sizes, dict(shard=path.name, file_bytes=size, header_bytes=length + 8,
                       header_sha256=hashlib.sha256(raw).hexdigest())


def _components(index, config):
    # Mirror _checkpoint.py with no MTP, no overlays and no cold expert offload.
    cfg = {**config, **(config.get("text_config") or {})}
    layers = cfg["num_hidden_layers"]
    if not _natural(layers) or not 0 < layers <= len(index):
        raise ValueError("invalid layer count")
    required = {"embed_tokens", "hyper_connection_mixer", *(f"layers.{i}" for i in range(layers))}
    if not cfg.get("tie_word_embeddings", False):
        required.add("lm_head")
    shards = defaultdict(set)
    names, locations, seen = {}, defaultdict(set), set()
    for original, file in index.items():
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError("invalid checkpoint shard name")
        shards[file].add(original)
        key = re.sub(r"^(?:(?:language_model|model)\.)+", "", original)
        if key.startswith(("visual.", "vision_tower.", "vision_model.", "mtp.")) or ".ple.ple_embedding." in key:
            continue
        if key in seen:
            raise ValueError(f"duplicate canonical tensor {key}")
        seen.add(key)
        match = re.match(r"layers\.\d+\.", key)
        component = match[0][:-1] if match else key.partition(".")[0]
        names[original] = component
        locations[component].add(file)
    if required - locations.keys() or locations.keys() - required - {"lm_head"}:
        raise ValueError("missing or unexpected native component")
    return shards, names, locations


def inspect_layout(root, *, index_sha256=INDEX_SHA256, config_sha256=CONFIG_SHA256):
    index = _metadata(root / "model.safetensors.index.json", index_sha256)
    config = _metadata(root / "config.json", config_sha256)
    shards, names, locations = _components(index["weight_map"], config)
    histogram = Counter(str(len(files)) for k, files in locations.items() if k.startswith("layers."))
    records = []
    pending = Counter()
    selected = peak = partial_layers = 0
    for file, keys in sorted(shards.items()):
        sizes, record = _header(root / file, keys)
        added, counts = Counter(), Counter()
        for key, size in sizes.items():
            if key in names:
                added[names[key]] += size
                counts[names[key]] += 1
        events = []
        # All selected references enter the lazy dictionary before the first eval.
        staged_bytes = pending.total() + added.total()
        # The loader sorts component names lexically, including layer numbers.
        for component, size in sorted(added.items()):
            locations[component].remove(file)
            selected += size
            if component == "embed_tokens" and "lm_head" not in locations and not locations[component]:
                events.append(dict(shard=file, component=component, operation="head",
                                   new_tensors=0, new_bytes=0, component_bytes=pending[component] + size,
                                   pending_bytes=pending.total()))
            total = pending.pop(component, 0) + size
            if locations[component]:
                operation = "partial"
                pending[component] = total
                partial_layers += int(component.startswith("layers."))
            else:
                operation = "head" if component == "lm_head" else "complete"
            peak = max(peak, pending.total())
            events.append(dict(shard=file, component=component, operation=operation,
                               new_tensors=counts[component], new_bytes=size,
                               component_bytes=total, pending_bytes=pending.total()))
        records.append(dict(**record, events=events, loader_opens=bool(events),
                            staged_bytes=staged_bytes, pending_bytes=pending.total(),
                            pending_components=dict(pending)))
    file_bytes = sum(s["file_bytes"] for s in records)
    # The pinned MLX export includes the 8-byte length and JSON in its index total.
    if index["metadata"]["total_size"] != file_bytes:
        raise ValueError("aggregate file size differs from index")
    return dict(diagnostic_only=True, deployment_approved=False, model="native_no_mtp_no_offload",
                index_sha256=index_sha256, config_sha256=config_sha256,
                byte_basis="logical bytes, staged includes lazy references, pending counts evaluated partials only",
                file_bytes=file_bytes, selected_bytes=selected, peak_pending_bytes=peak,
                layers_by_shard_count=dict(histogram), predicted_partial_layer_evaluations=partial_layers,
                shards=records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--index-sha256", default=INDEX_SHA256)
    cli.add_argument("--config-sha256", default=CONFIG_SHA256)
    args = cli.parse_args()
    report = inspect_layout(args.model, index_sha256=args.index_sha256, config_sha256=args.config_sha256)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
