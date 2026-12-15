"""Pure-CPU tests for Wave 3C (`fs-w2en`) interactive 16 GB Qwen4-35B-A3B residency.

Covers:
  1. `MMapEmbeddingTable` + `ColdLMHeadWrapper` (`BitWovenQ8ColdLMHead` hybrid/pure-SSD & raw `ColdLMHead`)
     with strict zero-`mx.load` verification and `wired_bytes` checks.
  2. Default `load_qwen4_model` backward compatibility (`W3-S1`: wired `HeadRows`, zero disk reads).
  3. `_activation_dtype()`, empty `parameters()`, idempotent `close()` (`_cold_lm_head = None`), and `W3-S7`.
  4. `ColdLMHeadWrapper` caller parity (1D/2D/3D/empty, exact 1-pass `B=4` tile streaming, `select`,
     `sample_indices`, `lm_head_argmax` `topk_exact` + `NaN -> -1` + `telemetry` + `valid_mask`,
     `lm_head_argmax_rows`, `lm_head_topk_row`, `UmaCandidateHeadView.supported is False`, and
     end-to-end `FastQwen4Engine` + `FastQwen4RollingEngine` `B=1` & `B=4` greedy/grammar/sampled).
  5. `pack_omx_xort_checkpoint` (`bitwoven_lm_head` chunked atomic `.partial/*.tmp` -> `os.replace`,
     protected trunk compression via `2A` `allocate_joint_trunk_moe_rushton`, `mmap_embeddings_default`,
     `fp32_router=True` metadata/warnings, fail-closed guards, `--resume`, and `0 B` `HF_HOME` leak).
  6. Integer-byte decimal `GB` vs `GiB` residency cap math (`12,480,000,000 B` @ 78%).
"""

from __future__ import annotations

from dataclasses import asdict
import http.server
import json
import os
from pathlib import Path
import socketserver
import threading
from typing import Any
import warnings

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import (
    FastQwen4Engine,
    FastQwen4RollingEngine,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4Tokenizer,
    load_qwen4_model,
)
from fast_qwen4 import _checkpoint as q4_ckpt
from fast_qwen4 import packager as q4_pkg
from fast_qwen4._head import (
    HeadRows,
    _argmax_bf16_single_pass,
    lm_head_argmax_rows,
    lm_head_topk_row,
)
from fast_qwen4.model import ColdLMHeadWrapper
from fast_qwen4.packager import (
    MixedBitCalibration,
    PackOmxReport,
    pack_omx_xort_checkpoint,
)
from fast_shared.cold_head import (
    BitWovenQ8ColdLMHead,
    ColdLMHead,
    MMapEmbeddingTable,
    SafeTensorMMap,
    UmaCandidateHeadView,
    pack_q8_g64_to_hi4_lo4,
    save_q8_g64_bitwoven_safetensors,
)
from fast_shared.mixed_bit_calibrator import classify_protected_trunk_tensor
from fast_shared.safetensors_stream import (
    PackResumeIntegrityError,
    PackResumeMismatchError,
    array_to_raw_tensor,
    scan_checkpoint_tensors,
    write_safetensors_raw_atomic,
)

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _mini_cfg(
    *,
    num_layers: int = 3,
    num_experts: int = 4,
    hidden_size: int = 128,
    vocab_size: int = 64,
    tie_word_embeddings: bool = False,
    ple_layer_ids: list[int] | None = None,
    layer_types: list[str] | None = None,
    eos_id: int = 0,
) -> Qwen4Config:
    if layer_types is None:
        base_types = ["linear_attention", "full_attention", "linear_attention", "linear_attention"]
        layer_types = base_types[:num_layers]
    kw: dict[str, Any] = {}
    if ple_layer_ids:
        kw.update(
            ple_layer_ids=list(ple_layer_ids),
            ple_embed_dim=128,
            heads_per_ngram=1,
            ngram_vocab_size_base=11,
            make_ngram_vocab_size_divisible_by=1,
        )
    else:
        kw["ple_layer_ids"] = []
    return Qwen4Config(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_hidden_layers=num_layers,
        layer_types=layer_types,
        hc_lowrank=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_budget=16,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        eos_token_id=eos_id,
        bos_token_id=eos_id,
        tie_word_embeddings=tie_word_embeddings,
        num_experts=num_experts,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        **kw,
    )


def _canonical(k: str) -> str:
    while k.startswith(("language_model.", "model.")):
        k = k.split(".", 1)[1]
    return k


def _write_sharded_checkpoint(
    directory: Path,
    cfg: Qwen4Config,
    *,
    embed_mode: str = "bf16",
    lm_head_mode: str = "bf16",
    trunk_q8: bool = False,
    moe_q4: bool = False,
    unpinned_override_bits: dict[str, int] | None = None,
    key_prefix: str = "language_model.model.",
    wrap_text_config: bool = True,
    separate_shards: bool = True,
    add_bitwoven: bool = False,
    bitwoven_hi4_resident: bool = True,
    stamp_bitwoven_cfg: bool = False,
    omit_raw_lm_head: bool = False,
    stamp_mmap_cfg: bool = False,
    cold_head_resident_cfg: bool | None = None,
    add_ple_table: bool = False,
    add_mtp_vision: bool = False,
    quantize_router_q8: bool = False,
    seed: int = 12345,
) -> dict[str, Any]:
    """Write a deterministic sharded Qwen4 checkpoint for CPU residency & packager tests."""
    rng = np.random.default_rng(seed)
    model = Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: mx.array((rng.standard_normal(w.shape) * 0.04).astype(np.float32), dtype=mx.bfloat16)
        if w.dtype in (mx.float32, mx.bfloat16, mx.float16)
        else w
    )
    mx.eval(model.parameters())
    flat = dict(tree_flatten(model.parameters()))
    raw_tensors: dict[str, mx.array] = {}
    q_overrides: dict[str, dict[str, Any]] = {}
    lm_ref_bf16: mx.array | None = None
    embed_ref_bf16: mx.array | None = None
    lm_q8_tuple: tuple[mx.array, mx.array, mx.array] | None = None
    unpinned_override_bits = dict(unpinned_override_bits or {})

    for rel_k, val in flat.items():
        if rel_k.startswith("lm_head.") and cfg.tie_word_embeddings:
            continue
        full_k = key_prefix + rel_k
        if rel_k == "embed_tokens.weight":
            embed_ref_bf16 = val
            if embed_mode == "q8":
                wq, sq, bq = mx.quantize(val, group_size=64, bits=8, mode="affine")
                mx.eval(wq, sq, bq)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
                raw_tensors[f"{key_prefix}embed_tokens.weight"] = wq
                raw_tensors[f"{key_prefix}embed_tokens.scales"] = sq
                raw_tensors[f"{key_prefix}embed_tokens.biases"] = bq
                q_overrides[f"{key_prefix}embed_tokens"] = {"bits": 8, "group_size": 64, "mode": "affine"}
            else:
                dt = {"bf16": mx.bfloat16, "f16": mx.float16, "f32": mx.float32}[embed_mode]
                raw_tensors[full_k] = val.astype(dt)
            continue
        if rel_k == "lm_head.weight":
            lm_ref_bf16 = val
            if omit_raw_lm_head:
                continue
            if lm_head_mode in ("q8", "q6"):
                bits = 8 if lm_head_mode == "q8" else 6
                wq, sq, bq = mx.quantize(val, group_size=64, bits=bits, mode="affine")
                mx.eval(wq, sq, bq)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
                raw_tensors[f"{key_prefix}lm_head.weight"] = wq
                raw_tensors[f"{key_prefix}lm_head.scales"] = sq
                raw_tensors[f"{key_prefix}lm_head.biases"] = bq
                q_overrides[f"{key_prefix}lm_head"] = {"bits": bits, "group_size": 64, "mode": "affine"}
                if bits == 8:
                    lm_q8_tuple = (wq, sq, bq)
            else:
                dt = {"bf16": mx.bfloat16, "f16": mx.float16, "f32": mx.float32}[lm_head_mode]
                raw_tensors[full_k] = val.astype(dt)
            continue
        if ".mlp.switch_mlp." in rel_k and rel_k.endswith(".weight") and moe_q4:
            stem = full_k[: -len(".weight")]
            wq, sq, bq = mx.quantize(val, group_size=64, bits=4, mode="affine")
            mx.eval(wq, sq, bq)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
            raw_tensors[f"{stem}.weight"] = wq
            raw_tensors[f"{stem}.scales"] = sq
            raw_tensors[f"{stem}.biases"] = bq
            q_overrides[stem] = {"bits": 4, "group_size": 64, "mode": "affine"}
            continue
        if rel_k.endswith(".mlp.gate.weight"):
            if quantize_router_q8:
                stem = full_k[: -len(".weight")]
                wq, sq, bq = mx.quantize(val, group_size=64, bits=8, mode="affine")
                mx.eval(wq, sq, bq)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
                raw_tensors[f"{stem}.weight"] = wq
                raw_tensors[f"{stem}.scales"] = sq
                raw_tensors[f"{stem}.biases"] = bq
                q_overrides[stem] = {"bits": 8, "group_size": 64, "mode": "affine"}
            else:
                raw_tensors[full_k] = val
            continue
        if (
            trunk_q8
            and rel_k.endswith(".weight")
            and val.ndim == 2
            and int(val.shape[1]) % 64 == 0
        ):
            stem_rel = rel_k[: -len(".weight")]
            stem_full = full_k[: -len(".weight")]
            bits = int(unpinned_override_bits.get(stem_rel, 8))
            wq, sq, bq = mx.quantize(val, group_size=64, bits=bits, mode="affine")
            mx.eval(wq, sq, bq)  # fast-ir-guard: ignore[MLX_EVAL_IN_LAYER_LOOP]
            raw_tensors[f"{stem_full}.weight"] = wq
            raw_tensors[f"{stem_full}.scales"] = sq
            raw_tensors[f"{stem_full}.biases"] = bq
            q_overrides[stem_full] = {"bits": bits, "group_size": 64, "mode": "affine"}
            continue
        raw_tensors[full_k] = val

    if add_ple_table and cfg.ple_layer_ids:
        from fast_qwen4.ple import NGramHasher

        hasher = NGramHasher(
            vocab_size=cfg.vocab_size,
            heads_per_ngram=1,
            vocab_size_base=11,
            vocab_divisor=1,
            eos_token_id=0,
        )
        for pid in cfg.ple_layer_ids:
            pk = f"{key_prefix}layers.{pid - 1}.ple.ple_embedding.ngram_embedding.shards.0.weight"
            raw_tensors[pk] = mx.array(
                (rng.standard_normal((hasher.row_count, 64)) * 0.02).astype(np.float32),
                dtype=mx.bfloat16,
            )

    if add_mtp_vision:
        raw_tensors["mtp.layers.0.mlp.gate.weight"] = mx.zeros(
            (cfg.num_experts, cfg.hidden_size), dtype=mx.bfloat16
        )
        raw_tensors["visual.patch_embed.weight"] = mx.ones((4, 4), dtype=mx.bfloat16)

    mx.eval(raw_tensors)
    directory.mkdir(parents=True, exist_ok=True)
    if separate_shards:
        embed_s: dict[str, mx.array] = {}
        head_s: dict[str, mx.array] = {}
        trunk_s: dict[str, mx.array] = {}
        for k, v in raw_tensors.items():
            ck = _canonical(k)
            if ck.startswith("embed_tokens."):
                embed_s[k] = v
            elif ck.startswith("lm_head."):
                head_s[k] = v
            else:
                trunk_s[k] = v
        weight_map: dict[str, str] = {}
        if embed_s:
            mx.save_safetensors(str(directory / "embed.safetensors"), embed_s)
            weight_map.update({k: "embed.safetensors" for k in embed_s})
        if head_s:
            mx.save_safetensors(str(directory / "lm_head.safetensors"), head_s)
            weight_map.update({k: "lm_head.safetensors" for k in head_s})
        mx.save_safetensors(str(directory / "trunk.safetensors"), trunk_s)
        weight_map.update({k: "trunk.safetensors" for k in trunk_s})
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        mx.save_safetensors(str(directory / "model.safetensors"), raw_tensors)
        (directory / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 0},
                    "weight_map": {k: "model.safetensors" for k in raw_tensors},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    hi4_path: Path | None = None
    lo4_path: Path | None = None
    if add_bitwoven:
        assert lm_ref_bf16 is not None or embed_ref_bf16 is not None
        src_lm = lm_ref_bf16 if lm_ref_bf16 is not None else embed_ref_bf16
        assert src_lm is not None
        if lm_q8_tuple is None:
            wq, sq, bq = mx.quantize(src_lm, group_size=64, bits=8, mode="affine")
            mx.eval(wq, sq, bq)
            lm_q8_tuple = (wq, sq, bq)
        packed = pack_q8_g64_to_hi4_lo4(*lm_q8_tuple, group_size=64)
        hi4_path = directory / "lm_head_hi4.safetensors"
        lo4_path = directory / "lm_head_lo4.safetensors"
        save_q8_g64_bitwoven_safetensors(hi4_path, lo4_path, packed)

    cfg_dict = asdict(cfg)
    if q_overrides or moe_q4 or trunk_q8:
        qtbl: dict[str, Any] = {"group_size": 64, "bits": 4 if moe_q4 else 8, "mode": "affine"}
        qtbl.update(q_overrides)
        cfg_dict["quantization"] = qtbl
    if stamp_bitwoven_cfg:
        cfg_dict["bitwoven_lm_head"] = {
            "hi4_file": "lm_head_hi4.safetensors",
            "lo4_file": "lm_head_lo4.safetensors",
            "hi4_resident": bool(bitwoven_hi4_resident),
            "lo4_resident": False,
            "vocab_size": int(cfg.vocab_size),
            "hidden_size": int(cfg.hidden_size),
            "group_size": 64,
            "scale_dtype": "BF16",
            "source": "test",
        }
    if stamp_mmap_cfg:
        cfg_dict["mmap_embeddings"] = True
    if cold_head_resident_cfg is not None:
        cfg_dict["cold_head_resident"] = cold_head_resident_cfg

    if wrap_text_config:
        doc: dict[str, Any] = {"model_type": "qwen4_vl", "text_config": cfg_dict}
        if "quantization" in cfg_dict:
            doc["quantization"] = dict(cfg_dict["quantization"])
        if stamp_bitwoven_cfg:
            doc["bitwoven_lm_head"] = dict(cfg_dict["bitwoven_lm_head"])
        if stamp_mmap_cfg:
            doc["mmap_embeddings"] = True
        if cold_head_resident_cfg is not None:
            doc["cold_head_resident"] = cold_head_resident_cfg
    else:
        doc = cfg_dict
    (directory / "config.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return {
        "ref_model": model,
        "lm_ref_bf16": lm_ref_bf16,
        "lm_q8_tuple": lm_q8_tuple,
        "embed_ref_bf16": embed_ref_bf16,
        "hi4_path": hi4_path,
        "lo4_path": lo4_path,
        "key_prefix": key_prefix,
        "raw_tensors": raw_tensors,
    }


def _write_bf16_shards(
    root: Path, cfg: Qwen4Config, *, seed: int = 999
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    e, h, i = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
    wmap: dict[str, str] = {}
    lmh_f32 = (rng.standard_normal((cfg.vocab_size, h)) * 0.08).astype(np.float32)

    def _to_bf16_wire(arr: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
        rt = array_to_raw_tensor(arr, dtype="BF16")
        return rt.dtype, tuple(rt.shape), rt.to_bytes()

    for li in range(cfg.num_hidden_layers):
        gu = (rng.standard_normal((e, 2 * i, h)) * 0.04).astype(np.float32)
        dn = (rng.standard_normal((e, h, i)) * 0.04).astype(np.float32)
        sname = f"model-{li + 1:05d}-of-00033.safetensors"
        k_gu = f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{li}.mlp.experts.down_proj"
        write_safetensors_raw_atomic(
            root / sname,
            {k_gu: _to_bf16_wire(gu), k_dn: _to_bf16_wire(dn)},
        )
        wmap[k_gu] = sname
        wmap[k_dn] = sname

    lm_shard = "model-00032-of-00033.safetensors"
    k_lm = "lm_head.weight"
    write_safetensors_raw_atomic(root / lm_shard, {k_lm: _to_bf16_wire(lmh_f32)})
    wmap[k_lm] = lm_shard
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"lm_head_f32": lmh_f32, "lm_shard": lm_shard}


class _CountingFileServer:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.counts: dict[str, int] = {}
        parent = self

        class _Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, directory=str(parent.root), **kwargs)

            def do_GET(self) -> None:  # noqa: N802
                name = self.path.lstrip("/").split("?", 1)[0]
                parent.counts[name] = parent.counts.get(name, 0) + 1
                super().do_GET()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self._srv = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
        self.port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def url_map(self) -> dict[str, str]:
        return {
            p.name: f"http://127.0.0.1:{self.port}/{p.name}"
            for p in sorted(self.root.iterdir())
            if p.is_file()
        }

    def __enter__(self) -> "_CountingFileServer":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=5.0)


def _spy_mx_load(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[str]]:
    loaded_files: list[str] = []
    accessed_keys: list[str] = []
    orig_load = mx.load

    class _TrackDict(dict):
        def __getitem__(self, key: str) -> Any:
            accessed_keys.append(key)
            return super().__getitem__(key)

    def _wrapped(path: Any, *args: Any, **kwargs: Any) -> Any:
        loaded_files.append(str(path))
        res = orig_load(path, *args, **kwargs)
        return _TrackDict(res) if isinstance(res, dict) else res

    monkeypatch.setattr(mx, "load", _wrapped)
    return loaded_files, accessed_keys


# ---------------------------------------------------------------------------
# 1. Zero-mx.load & wired_bytes matrix + validation guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("embed_mode", ["bf16", "q8"])
@pytest.mark.parametrize("head_mode", ["bitwoven_hybrid", "bitwoven_ssd", "cold_bf16", "cold_q8"])
def test_zero_mx_load_mmap_embed_and_cold_lm_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    embed_mode: str,
    head_mode: str,
) -> None:
    cfg = _mini_cfg(num_layers=2)
    is_bw = head_mode.startswith("bitwoven_")
    hi4_res = head_mode == "bitwoven_hybrid"
    lm_mode = "q8" if head_mode == "cold_q8" else "bf16"
    ckpt = tmp_path / f"ckpt_{embed_mode}_{head_mode}"
    info = _write_sharded_checkpoint(
        ckpt,
        cfg,
        embed_mode=embed_mode,
        lm_head_mode=lm_mode,
        add_bitwoven=is_bw,
        bitwoven_hi4_resident=hi4_res,
        stamp_bitwoven_cfg=is_bw,
        omit_raw_lm_head=is_bw,
        stamp_mmap_cfg=True,
        cold_head_resident_cfg=(None if is_bw else False),
        separate_shards=True,
    )
    loaded_files, accessed_keys = _spy_mx_load(monkeypatch)
    model = load_qwen4_model(ckpt, fp32_router=True)
    try:
        assert isinstance(model.embed_tokens, MMapEmbeddingTable)
        assert model.embed_tokens.wired_bytes == 0
        assert isinstance(model.lm_head, ColdLMHeadWrapper)
        assert type(model.lm_head) is not HeadRows
        assert isinstance(model.lm_head, nn.Module)
        assert model.lm_head.parameters() == {}
        assert model.lm_head.cold_head is model._cold_lm_head
        assert model._activation_dtype() == mx.bfloat16

        # Neither embed.safetensors nor lm_head.safetensors was ever passed to mx.load.
        assert all(not p.endswith("embed.safetensors") for p in loaded_files)
        assert all(not p.endswith("lm_head.safetensors") for p in loaded_files)
        assert all("embed_tokens" not in k and "lm_head" not in k for k in accessed_keys)

        if is_bw:
            assert isinstance(model._cold_lm_head, BitWovenQ8ColdLMHead)
            if hi4_res:
                assert model.lm_head.wired_bytes > 2 * cfg.vocab_size
                full_q8_bytes = cfg.vocab_size * (cfg.hidden_size + 2 * (cfg.hidden_size // 64) * 2)
                assert model.lm_head.wired_bytes < full_q8_bytes
            else:
                # Pure-SSD keeps only +2 B/row `r_norm_ceil_f16` (zero weight/scale/bias tensors wired).
                assert model.lm_head.wired_bytes == 2 * cfg.vocab_size
        else:
            assert isinstance(model._cold_lm_head, ColdLMHead)
            assert model.lm_head.wired_bytes == 0

        # Embedding parity against dense BF16 / Q8_g64 reference.
        tok_ids = mx.array([[0, 5, 63, 5, 17]], dtype=mx.int32)
        got_emb = model.embed_tokens(tok_ids)
        assert got_emb.shape == (1, 5, cfg.hidden_size)
        assert got_emb.dtype == mx.bfloat16
        if embed_mode == "bf16":
            exp_emb = info["embed_ref_bf16"][tok_ids]
            np.testing.assert_allclose(
                np.asarray(got_emb.astype(mx.float32)),  # guard: allow-fp32
                np.asarray(exp_emb.astype(mx.float32)),  # guard: allow-fp32
                atol=0.0,
            )
    finally:
        model.close()
        assert model._cold_lm_head is None
        # Idempotent second close.
        model.close()


def test_shared_shard_zero_key_access_and_w3_s1_default_zero_disk_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _mini_cfg(num_layers=1)
    ckpt = tmp_path / "shared"
    info = _write_sharded_checkpoint(ckpt, cfg, separate_shards=False)

    # W3-S1: default load keeps wired HeadRows and performs zero disk reads.
    reads: list[tuple[int, int]] = []
    orig_read = SafeTensorMMap.read
    orig_read_into = SafeTensorMMap.read_into

    def _spy_read(self: SafeTensorMMap, offset: int, size: int) -> bytes:
        reads.append((offset, size))
        return orig_read(self, offset, size)

    def _spy_read_into(self: SafeTensorMMap, offset: int, size: int, dst: memoryview) -> None:
        reads.append((offset, size))
        orig_read_into(self, offset, size, dst)

    default_m = load_qwen4_model(ckpt)
    try:
        assert isinstance(default_m.lm_head, HeadRows)
        monkeypatch.setattr(SafeTensorMMap, "read", _spy_read)
        monkeypatch.setattr(SafeTensorMMap, "read_into", _spy_read_into)
        x = mx.ones((cfg.hidden_size,), dtype=mx.bfloat16)
        _ = default_m.compute_full_logits_1d(x)
        _ = default_m.lm_head_slice(x, [10, 2, 10])
        mx.eval(_)
        assert not reads
    finally:
        default_m.close()

    # Opt-in shared-shard load never indexes embed_tokens or lm_head from mx.load dict.
    monkeypatch.setattr(SafeTensorMMap, "read", orig_read)
    monkeypatch.setattr(SafeTensorMMap, "read_into", orig_read_into)
    _, accessed = _spy_mx_load(monkeypatch)
    cold_m = load_qwen4_model(ckpt, resident_lm_head=False, mmap_embeddings=True)
    try:
        assert all("embed_tokens" not in k and "lm_head" not in k for k in accessed)
        assert isinstance(cold_m.lm_head, ColdLMHeadWrapper)
        assert isinstance(cold_m.embed_tokens, MMapEmbeddingTable)
    finally:
        cold_m.close()

    # Untied + mmap_embeddings=False + resident_lm_head=False must NOT overwrite lm_head with embed_tokens!
    untied_m = load_qwen4_model(ckpt, resident_lm_head=False, mmap_embeddings=False)
    try:
        assert isinstance(untied_m.lm_head, ColdLMHeadWrapper)
        assert not isinstance(untied_m.embed_tokens, MMapEmbeddingTable)
        x = mx.ones((cfg.hidden_size,), dtype=mx.bfloat16)
        np.testing.assert_allclose(
            np.asarray(untied_m.lm_head(x).astype(mx.float32)),  # guard: allow-fp32
            np.asarray((x @ info["lm_ref_bf16"].T).astype(mx.float32)),  # guard: allow-fp32
            atol=1e-2,
        )
    finally:
        untied_m.close()


def test_checkpoint_validation_w3_s7_and_tied_embeddings(tmp_path: Path) -> None:
    cfg = _mini_cfg(num_layers=1)
    ckpt = tmp_path / "ckpt"
    info = _write_sharded_checkpoint(
        ckpt, cfg, add_bitwoven=True, stamp_bitwoven_cfg=False
    )

    with pytest.raises(ValueError, match="resident_lm_head=False requires cold_head=True"):
        load_qwen4_model(ckpt, resident_lm_head=False, cold_head=False)

    # W3-S7: resident_lm_head=True + cold_head_hi4_path + sample_indices=None warns & leaves _cold_lm_head=None.
    with pytest.warns(UserWarning, match="Ignoring cold_head_hi4_path"):
        m_warn = load_qwen4_model(
            ckpt,
            cold_head_hi4_path=info["hi4_path"],
            cold_head_lo4_path=info["lo4_path"],
        )
    try:
        assert isinstance(m_warn.lm_head, HeadRows)
        assert m_warn._cold_lm_head is None
    finally:
        m_warn.close()

    # W3-S7: resident_lm_head=True + sample_indices keeps BitWovenQ8ColdLMHead.
    m_sub = load_qwen4_model(
        ckpt,
        sample_indices=[3, 7, 11],
        cold_head_hi4_path=info["hi4_path"],
        cold_head_lo4_path=info["lo4_path"],
    )
    try:
        assert isinstance(m_sub._cold_lm_head, BitWovenQ8ColdLMHead)
    finally:
        m_sub.close()

    # W3-S7: resident_lm_head=False + sample_indices=None keeps BitWovenQ8ColdLMHead active!
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m_cold = load_qwen4_model(
            ckpt,
            resident_lm_head=False,
            cold_head_hi4_path=info["hi4_path"],
            cold_head_lo4_path=info["lo4_path"],
            fp32_router=True,
        )
    try:
        assert isinstance(m_cold._cold_lm_head, BitWovenQ8ColdLMHead)
        assert isinstance(m_cold.lm_head, ColdLMHeadWrapper)
        assert not [w for w in rec if "Ignoring cold_head_hi4_path" in str(w.message)]
    finally:
        m_cold.close()

    # config.cold_head_resident=False opts into ColdLMHeadWrapper(ColdLMHead).
    cfg_raw = json.loads((ckpt / "config.json").read_text())
    cfg_raw["cold_head_resident"] = False
    cfg_raw["text_config"]["cold_head_resident"] = False
    (ckpt / "config.json").write_text(json.dumps(cfg_raw))
    m_cfg = load_qwen4_model(ckpt, fp32_router=True)
    try:
        assert isinstance(m_cfg.lm_head, ColdLMHeadWrapper)
        assert isinstance(m_cfg._cold_lm_head, ColdLMHead)
    finally:
        m_cfg.close()

    # Path traversal guards on config.bitwoven_lm_head.
    for bad in ("../escape.safetensors", "/tmp/abs.safetensors", "a\\b.safetensors", "a\x00.safetensors", "bad.bin"):
        cfg_bad = json.loads((ckpt / "config.json").read_text())
        cfg_bad["bitwoven_lm_head"] = {"hi4_file": bad, "lo4_file": "lm_head_lo4.safetensors"}
        cfg_bad["text_config"]["bitwoven_lm_head"] = dict(cfg_bad["bitwoven_lm_head"])
        (ckpt / "config.json").write_text(json.dumps(cfg_bad))
        with pytest.raises(ValueError):
            load_qwen4_model(ckpt)

    # Missing bitwoven file.
    cfg_miss = json.loads((ckpt / "config.json").read_text())
    cfg_miss["bitwoven_lm_head"] = {"hi4_file": "missing_hi4.safetensors", "lo4_file": "lm_head_lo4.safetensors"}
    cfg_miss["text_config"]["bitwoven_lm_head"] = dict(cfg_miss["bitwoven_lm_head"])
    (ckpt / "config.json").write_text(json.dumps(cfg_miss))
    with pytest.raises(FileNotFoundError):
        load_qwen4_model(ckpt)

    # Vocab mismatch in bitwoven file (both smaller-than-active and larger-than-expected).
    bad_bw = tmp_path / "bad_bw"
    bad_bw.mkdir()
    for bad_v, pat in ((32, "active_vocab_size"), (96, "full_vocab_size")):
        wrong_w = mx.ones((bad_v, cfg.hidden_size), dtype=mx.bfloat16)
        wq, sq, bq = mx.quantize(wrong_w, group_size=64, bits=8, mode="affine")
        mx.eval(wq, sq, bq)
        save_q8_g64_bitwoven_safetensors(
            bad_bw / f"hi4_{bad_v}.safetensors",
            bad_bw / f"lo4_{bad_v}.safetensors",
            pack_q8_g64_to_hi4_lo4(wq, sq, bq, group_size=64),
        )
        cfg_clean = json.loads((ckpt / "config.json").read_text())
        cfg_clean.pop("bitwoven_lm_head", None)
        cfg_clean["text_config"].pop("bitwoven_lm_head", None)
        (ckpt / "config.json").write_text(json.dumps(cfg_clean))
        with pytest.raises(ValueError, match=pat):
            load_qwen4_model(
                ckpt,
                resident_lm_head=False,
                cold_head_hi4_path=bad_bw / f"hi4_{bad_v}.safetensors",
                cold_head_lo4_path=bad_bw / f"lo4_{bad_v}.safetensors",
            )

    # fp32_router=False warning on bitwoven 16 GB residency pack, silent with fp32_router=True.
    bw_dir = tmp_path / "bw_warn"
    _write_sharded_checkpoint(
        bw_dir, cfg, add_bitwoven=True, stamp_bitwoven_cfg=True, omit_raw_lm_head=True
    )
    with pytest.warns(UserWarning, match="fp32_router=False"):
        m_w = load_qwen4_model(bw_dir)
    m_w.close()
    # Deferred cold_head_hi4_resident=False override works with auto-discovered config.bitwoven_lm_head!
    m_ov = load_qwen4_model(bw_dir, cold_head_hi4_resident=False, fp32_router=True)
    try:
        assert m_ov.lm_head.wired_bytes == 2 * cfg.vocab_size
    finally:
        m_ov.close()

    # Tied embeddings with mmap_embeddings=True.
    t_cfg = _mini_cfg(num_layers=1, tie_word_embeddings=True)
    t_dir = tmp_path / "tied"
    _write_sharded_checkpoint(t_dir, t_cfg, add_bitwoven=False)
    m_tc = load_qwen4_model(t_dir, mmap_embeddings=True, resident_lm_head=False)
    try:
        assert isinstance(m_tc.embed_tokens, MMapEmbeddingTable)
        assert isinstance(m_tc.lm_head, ColdLMHeadWrapper)
    finally:
        m_tc.close()
    m_tr = load_qwen4_model(t_dir, mmap_embeddings=True, resident_lm_head=True)
    try:
        assert isinstance(m_tr.embed_tokens, MMapEmbeddingTable)
        assert isinstance(m_tr.lm_head, HeadRows)
    finally:
        m_tr.close()


# ---------------------------------------------------------------------------
# 2. ColdLMHeadWrapper caller parity & exact 1-pass B=4 tile streaming
# ---------------------------------------------------------------------------


def test_cold_lm_head_wrapper_parity_and_single_pass_b4(tmp_path: Path) -> None:
    rng = np.random.default_rng(314)
    v_size, h_dim = 64, 128
    w_bf = mx.array((rng.standard_normal((v_size, h_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    wq, sq, bq = mx.quantize(w_bf, group_size=64, bits=8, mode="affine")
    mx.eval(w_bf, wq, sq, bq)

    # Dense BF16 ColdLMHead (cold.spec is None -> wrapper.spec must still be non-None dict!)
    dense_p = tmp_path / "dense.safetensors"
    mx.save_safetensors(str(dense_p), {"lm_head.weight": w_bf})
    cold_dense = ColdLMHead({"weight": (dense_p, "lm_head.weight")}, v_size, spec=None)
    assert cold_dense.spec is None
    wrap_dense = ColdLMHeadWrapper(cold_dense, tile_rows=16)
    try:
        assert wrap_dense.spec == {"mode": "cold_disk"}
        assert wrap_dense.weight is None and wrap_dense.scales is None
        assert wrap_dense.biases is None and wrap_dense.bias is None
        assert wrap_dense.pad_for_qmv() is wrap_dense
        assert UmaCandidateHeadView(wrap_dense).supported is False
        assert wrap_dense.dtype == mx.bfloat16

        # Instance monkey-patching works (no __slots__, rolling test convention).
        orig_call = wrap_dense.__call__
        wrap_dense.__call__ = orig_call  # type: ignore[method-assign]

        ref_dense = HeadRows(w_bf)
        x1 = mx.array((rng.standard_normal((h_dim,)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        x4 = mx.array((rng.standard_normal((4, h_dim)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
        x22 = x4.reshape(2, 2, h_dim)
        x0 = mx.zeros((0, h_dim), dtype=mx.bfloat16)

        # Spy cold.rows on B=4: MUST read each of the 4 tiles exactly ONCE (4 calls, not 16!).
        row_calls: list[Any] = []
        orig_rows = cold_dense.rows

        def _spy_rows(indices: Any) -> Any:
            row_calls.append(indices)
            return orig_rows(indices)

        cold_dense.rows = _spy_rows  # type: ignore[method-assign]
        y4 = wrap_dense(x4)
        mx.eval(y4)
        assert row_calls == [slice(0, 16), slice(16, 32), slice(32, 48), slice(48, 64)]
        np.testing.assert_allclose(
            np.asarray(y4.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(ref_dense(x4).astype(mx.float32)),  # guard: allow-fp32
            atol=1e-2,
        )

        # 3D and empty batch and 1D.
        assert wrap_dense(x0).shape == (0, v_size)
        assert wrap_dense(x22).shape == (2, 2, v_size)
        np.testing.assert_allclose(
            np.asarray(wrap_dense(x1).astype(mx.float32)),  # guard: allow-fp32
            np.asarray(ref_dense(x1).astype(mx.float32)),  # guard: allow-fp32
            atol=1e-2,
        )

        # _argmax_bf16_single_pass telemetry + valid_mask, lm_head_argmax_rows, lm_head_topk_row.
        mask = mx.array([i % 2 == 0 for i in range(v_size)], dtype=mx.bool_)
        w_id, w_st = _argmax_bf16_single_pass(x1, wrap_dense, telemetry=True, valid_mask=mask)
        r_id, r_st = _argmax_bf16_single_pass(x1, ref_dense, telemetry=True, valid_mask=mask)
        assert int(w_id.item()) == int(r_id.item())
        np.testing.assert_allclose(np.asarray(w_st), np.asarray(r_st), atol=1e-2)
        assert np.array_equal(
            np.asarray(lm_head_argmax_rows(x22, wrap_dense)),
            np.asarray(lm_head_argmax_rows(x22, ref_dense)),
        )
        assert np.array_equal(
            np.asarray(lm_head_topk_row(x1, wrap_dense, k=5)),
            np.asarray(lm_head_topk_row(x1, ref_dense, k=5)),
        )
        with pytest.raises(ValueError, match="argmax_rows"):
            wrap_dense.argmax_rows(x4)

        # NaN -> -1 on ColdLMHead tiled argmax.
        x_nan = mx.concatenate([x4[:1].astype(mx.float32), mx.full((1, h_dim), mx.nan, dtype=mx.float32), x4[2:3].astype(mx.float32)], axis=0)  # guard: allow-fp32
        am_nan = wrap_dense.argmax_batch(x_nan)
        assert int(am_nan[1].item()) == -1
        assert int(am_nan[0].item()) >= 0 and int(am_nan[2].item()) >= 0

        # Lowest-index tie-breaking across tiles (all-zero hidden vector).
        assert int(wrap_dense.argmax_batch(mx.zeros((1, h_dim), dtype=mx.bfloat16))[0].item()) == 0

        # sample_indices remapping + bounds/uniqueness.
        sub_ids = np.array([20, 5, 41, 2], dtype=np.int32)
        wrap_sub = ColdLMHeadWrapper(cold_dense, sample_indices=sub_ids, tile_rows=2)
        assert wrap_sub.size == 4
        np.testing.assert_allclose(
            np.asarray(wrap_sub(x1).astype(mx.float32)),  # guard: allow-fp32
            np.asarray(ref_dense(x1)[mx.array(sub_ids)].astype(mx.float32)),  # guard: allow-fp32
            atol=1e-2,
        )
        np.testing.assert_allclose(
            np.asarray(wrap_sub.select([2, 0])(x1).astype(mx.float32)),  # guard: allow-fp32
            np.asarray(ref_dense.select([41, 20])(x1).astype(mx.float32)),  # guard: allow-fp32
            atol=1e-2,
        )
        np.testing.assert_allclose(
            np.asarray(wrap_sub.select(slice(1, 3))(x1).astype(mx.float32)),  # guard: allow-fp32
            np.asarray(ref_dense.select([5, 41])(x1).astype(mx.float32)),  # guard: allow-fp32
            atol=1e-2,
        )
        assert int(wrap_sub.argmax_batch(x1).item()) == int(np.argmax(np.asarray(wrap_sub(x1).astype(mx.float32))))  # guard: allow-fp32
        with pytest.raises(IndexError):
            wrap_sub.select([4])
        with pytest.raises(ValueError):
            ColdLMHeadWrapper(cold_dense, sample_indices=[1, 1])
        with pytest.raises(ValueError):
            ColdLMHeadWrapper(cold_dense, sample_indices=[64])
    finally:
        wrap_dense.close()

    # BitWovenQ8ColdLMHead: verify topk_exact fast path + NaN -> -1 + 1-pass B=4.
    hi4_p = tmp_path / "hi4.safetensors"
    lo4_p = tmp_path / "lo4.safetensors"
    save_q8_g64_bitwoven_safetensors(hi4_p, lo4_p, pack_q8_g64_to_hi4_lo4(wq, sq, bq, group_size=64))
    bw = BitWovenQ8ColdLMHead(hi4_p, lo4_p, v_size, hi4_resident=True)
    wrap_bw = ColdLMHeadWrapper(bw, tile_rows=16)
    try:
        ref_q8 = HeadRows(wq, sq, bq, spec={"group_size": 64, "bits": 8, "mode": "affine"})
        topk_calls = 0
        orig_topk = bw.topk_exact

        def _spy_topk(hidden: mx.array, **kw: Any) -> Any:
            nonlocal topk_calls
            topk_calls += 1
            return orig_topk(hidden, **kw)

        bw.topk_exact = _spy_topk  # type: ignore[method-assign]
        xf = mx.array((rng.standard_normal((4, h_dim)) * 0.5).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        got_am = wrap_bw.argmax_batch(xf)
        assert topk_calls == 1
        ref_logits = mx.quantized_matmul(
            xf, wq, sq.astype(mx.float32), bq.astype(mx.float32), transpose=True, group_size=64, bits=8, mode="affine"  # guard: allow-fp32
        )
        assert np.array_equal(np.asarray(got_am), np.asarray(mx.argmax(ref_logits, axis=-1).astype(mx.int32)))

        # All-NaN short-circuit returns -1 without calling topk_exact.
        all_nan = mx.full((2, h_dim), mx.nan, dtype=mx.float32)  # guard: allow-fp32
        assert np.array_equal(np.asarray(wrap_bw.argmax_batch(all_nan)), np.array([-1, -1], dtype=np.int32))
        assert topk_calls == 1

        # Mixed NaN + valid row returns -1 for NaN row and exact argmax for valid rows.
        mixed = mx.concatenate([xf[:1], mx.full((1, h_dim), mx.nan, dtype=mx.float32), xf[2:3]], axis=0)  # guard: allow-fp32
        mix_am = wrap_bw.argmax_batch(mixed)
        assert int(mix_am[0].item()) == int(got_am[0].item())
        assert int(mix_am[1].item()) == -1
        assert int(mix_am[2].item()) == int(got_am[2].item())

        # Model.lm_head_argmax routes directly to topk_exact when not telemetry and valid_mask is None.
        cfg_m = _mini_cfg(num_layers=1, vocab_size=v_size, hidden_size=h_dim)
        m = Qwen4LanguageModel(cfg_m)
        m.lm_head = wrap_bw
        m._cold_lm_head = bw
        before = topk_calls
        _, idx_1 = m.lm_head_argmax(xf[0])
        assert topk_calls == before + 1
        assert int(idx_1.item()) == int(got_am[0].item())
        assert wrap_bw(xf).shape == (4, v_size)
        np.testing.assert_allclose(
            np.asarray(wrap_bw(x1).astype(mx.float32)),  # guard: allow-fp32
            np.asarray(ref_q8(x1).astype(mx.float32)),  # guard: allow-fp32
            atol=1e-2,
        )
    finally:
        wrap_bw.close()


def test_engine_and_rolling_engine_b1_b4_cold_head(tmp_path: Path, toy_dir: Path) -> None:  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    cfg = _mini_cfg(
        num_layers=2,
        vocab_size=int(tok.mapped_vocab_size),
        hidden_size=128,
        layer_types=["linear_attention", "full_attention"],
        eos_id=int(tok.eos_token_id),
    )
    ckpt = tmp_path / "e2e"
    _write_sharded_checkpoint(
        ckpt,
        cfg,
        embed_mode="q8",
        add_bitwoven=True,
        bitwoven_hi4_resident=True,
        stamp_bitwoven_cfg=True,
        omit_raw_lm_head=True,
        stamp_mmap_cfg=True,
    )
    model = load_qwen4_model(ckpt, fp32_router=True)
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string", "enum": ["a", "b"]}},
        "required": ["a"],
        "additionalProperties": False,
    }
    try:
        with FastQwen4Engine(model=model, tokenizer=tok) as engine:
            # B=1 greedy via engine
            b1_res = engine.generate("p0", max_tokens=4, temperature=0.0, loop_abort=False)
            assert b1_res.finish_reason in ("stop", "length")

            # B=1 sampled (temperature > 0)
            b1_samp = engine.generate("p0", max_tokens=4, temperature=0.8, top_p=0.95, loop_abort=False)
            assert b1_samp.finish_reason in ("stop", "length")

            # B=4 rolling (mixed greedy + grammar) with zero rolling.py edits
            rolling = FastQwen4RollingEngine(
                engine, b_slots=4, prefix_budget_bytes=0, ple_cache_bytes=0
            )
            batch_greedy = rolling.generate_batch(
                ["p0", "p1", "p2", "p3"],
                json_schemas=[None, schema, None, schema],
                max_tokens=16,
                temperature=0.0,
                loop_abort=False,
            )
            assert len(batch_greedy.items) == 4
            for slot in (1, 3):
                assert batch_greedy.items[slot].text.startswith("{")

            batch_samp = rolling.generate_batch(
                ["p0", "p1", "p2", "p3"],
                max_tokens=4,
                temperature=0.7,
                top_p=0.95,
                loop_abort=False,
            )
            assert len(batch_samp.items) == 4
    finally:
        model.close()


# ---------------------------------------------------------------------------
# 3. pack_omx_xort_checkpoint: bitwoven + protected Rushton trunk + resume
# ---------------------------------------------------------------------------


def test_pack_omx_16gb_bitwoven_rushton_trunk_atomic_and_hf_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hf_home = tmp_path / "hf_home"
    hf_home.mkdir()
    monkeypatch.setenv("HF_HOME", str(hf_home))

    cfg = _mini_cfg(
        num_layers=3,
        num_experts=4,
        hidden_size=128,
        vocab_size=64,
        ple_layer_ids=[2],
        layer_types=["linear_attention", "full_attention", "linear_attention"],
    )
    base = tmp_path / "base_oq4e"
    _write_sharded_checkpoint(
        base,
        cfg,
        embed_mode="q8",
        lm_head_mode="q6",
        trunk_q8=True,
        moe_q4=True,
        add_ple_table=True,
        add_mtp_vision=True,
        seed=4242,
    )
    bf16_root = tmp_path / "bf16_remote"
    bf16_info = _write_bf16_shards(bf16_root, cfg, seed=5353)
    out_dir = tmp_path / "packed_16gb"

    # Track os.replace calls to verify atomic .partial/*.tmp staging for bit-woven lm_head!
    replaces: list[tuple[str, str]] = []
    orig_replace = os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replaces.append((str(src), str(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr(q4_pkg.os, "replace", _spy_replace)

    with _CountingFileServer(bf16_root) as srv:
        rep = pack_omx_xort_checkpoint(
            base,
            out_dir,
            hot_format="xort3_g128",
            n_hot=2,
            bf16_expert_source=None,
            stream_hf_shards=True,
            bf16_url_map=srv.url_map(),
            stream_bf16_lm_head=True,
            bitwoven_lm_head=True,
            bitwoven_hi4_resident=True,
            bitwoven_chunk_rows=16,
            mmap_embeddings_default=True,
            use_rushton_trunk=True,
            trunk_target_bpw=4.5,
            strip_ple=True,
            strip_mtp=True,
            strip_vision=True,
            n_alpha=1,
            device="cpu",
        )

    assert isinstance(rep, PackOmxReport)
    assert rep.bitwoven_lm_head is True
    assert rep.mmap_embeddings_default is True
    assert rep.trunk_requantized_stems > 0
    assert rep.trunk_pinned_stems > 0
    assert rep.trunk_bytes is not None and rep.trunk_bytes > 0
    assert rep.to_dict()["bitwoven_lm_head"] is True
    assert rep.cascaded_repack["lossy_transitions"] == []
    assert rep.cascaded_repack["trunk_source"] == "base_q8_requant"
    assert rep.cascaded_repack["fp32_router_required"] is True
    assert "trunk_q8_to_q4_note" in rep.cascaded_repack
    assert list(hf_home.rglob("*")) == []
    assert not (out_dir / ".partial").exists()

    # Verify atomic .partial/*.tmp -> lm_head_{hi4,lo4}.safetensors rename.
    bw_replaces = [(s, d) for s, d in replaces if d.endswith(("lm_head_hi4.safetensors", "lm_head_lo4.safetensors"))]
    assert len(bw_replaces) == 2
    for s, d in bw_replaces:
        assert ".partial/" in s and s.endswith(".safetensors.tmp")
        assert Path(d).is_file()

    # Verify index omits lm_head entirely.
    idx = json.loads((out_dir / "model.safetensors.index.json").read_text())
    assert not any("lm_head" in k for k in idx["weight_map"])

    # Verify config.json stamps & stale lm_head override removed.
    out_cfg = json.loads((out_dir / "config.json").read_text())
    for root_cfg in (out_cfg, out_cfg["text_config"]):
        assert root_cfg["bitwoven_lm_head"]["hi4_file"] == "lm_head_hi4.safetensors"
        assert root_cfg["bitwoven_lm_head"]["lo4_file"] == "lm_head_lo4.safetensors"
        assert root_cfg["bitwoven_lm_head"]["hi4_resident"] is True
        assert root_cfg["bitwoven_lm_head"]["source"] == "bf16_stream"
        assert root_cfg["cold_head_resident"] is False
        assert root_cfg["mmap_embeddings"] is True
        assert root_cfg["omx_xort"]["recommended_runtime"]["fp32_router"] is True
        assert not any(_canonical(k) in ("lm_head", "lm_head.weight") for k in root_cfg["quantization"])

    # Verify chunked BF16 lm_head -> Q8_g64 -> hi4/lo4 exact Top-1 parity vs direct mx.quantize.
    lm_bf = mx.array(bf16_info["lm_head_f32"], dtype=mx.bfloat16)
    wq_ref, sq_ref, bq_ref = mx.quantize(lm_bf, group_size=64, bits=8, mode="affine")
    mx.eval(wq_ref, sq_ref, bq_ref)
    rng = np.random.default_rng(7)
    xq = mx.array((rng.standard_normal((8, cfg.hidden_size)) * 0.4).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    ref_logits = mx.quantized_matmul(
        xq, wq_ref, sq_ref.astype(mx.float32), bq_ref.astype(mx.float32), transpose=True, group_size=64, bits=8, mode="affine"  # guard: allow-fp32
    )
    with BitWovenQ8ColdLMHead(
        out_dir / "lm_head_hi4.safetensors", out_dir / "lm_head_lo4.safetensors", cfg.vocab_size
    ) as bw:
        got_ids, _ = bw.topk_exact(xq, top_k=1)
        assert np.array_equal(
            np.asarray(got_ids[:, 0]), np.asarray(mx.argmax(ref_logits, axis=-1).astype(mx.int32))
        )

    # Verify protected stems stayed Q8 (or BF16 router) while L2 linear_attn unpinned stems shrunk to Q4_g64!
    qtbl = out_cfg["quantization"]
    pfx = "language_model.model."
    for unpinned in (
        f"{pfx}layers.2.linear_attn.in_proj_qkv",
        f"{pfx}layers.2.linear_attn.in_proj_z",
        f"{pfx}layers.2.linear_attn.out_proj",
    ):
        assert qtbl[unpinned] == {"bits": 4, "group_size": 64, "mode": "affine"}
    for pinned in (
        f"{pfx}layers.0.linear_attn.in_proj_qkv",
        f"{pfx}layers.1.self_attn.q_proj",
        f"{pfx}layers.1.self_attn.k_proj",
        f"{pfx}layers.2.mlp.shared_expert.gate_proj",
        f"{pfx}hyper_connection_mixer.input_mix_weight_down",
        f"{pfx}hyper_connection_mixer.input_mix_weight_up",
    ):
        if pinned in qtbl:
            assert qtbl[pinned]["bits"] == 8

    # End-to-end reload with fp32_router=True succeeds and runs forward pass.
    reloaded = load_qwen4_model(out_dir, fp32_router=True, ple_path=base)
    try:
        assert isinstance(reloaded.embed_tokens, MMapEmbeddingTable)
        assert isinstance(reloaded.lm_head, ColdLMHeadWrapper)
        assert isinstance(reloaded._cold_lm_head, BitWovenQ8ColdLMHead)
        toks = mx.array([[1, 2, 3]], dtype=mx.int32)
        logits = reloaded(toks)
        mx.eval(logits)
        assert logits.shape == (1, 3, cfg.vocab_size)
        assert bool(mx.all(mx.isfinite(logits)).item())
    finally:
        reloaded.close()


def test_pack_omx_guards_local_q8_and_resume_trunk_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _mini_cfg(
        num_layers=3,
        num_experts=4,
        hidden_size=128,
        vocab_size=64,
        ple_layer_ids=[2],
        layer_types=["linear_attention", "full_attention", "linear_attention"],
    )
    base_q6 = tmp_path / "base_q6"
    _write_sharded_checkpoint(
        base_q6, cfg, embed_mode="q8", lm_head_mode="q6", trunk_q8=True, moe_q4=True, add_ple_table=True
    )
    bf16_root = tmp_path / "bf16"
    _write_bf16_shards(bf16_root, cfg, seed=111)

    # Refuse Q6_g64 lm_head without stream_bf16_lm_head=True.
    with pytest.raises(ValueError, match="Q6_g64"):
        pack_omx_xort_checkpoint(
            base_q6,
            tmp_path / "fail_q6",
            hot_format="xort3_g128",
            n_hot=2,
            bf16_expert_source=bf16_root,
            bitwoven_lm_head=True,
            stream_bf16_lm_head=False,
        )

    # Refuse tied_embeddings=True with bitwoven_lm_head=True.
    tied_dir = tmp_path / "tied_base"
    _write_sharded_checkpoint(tied_dir, _mini_cfg(num_layers=2, tie_word_embeddings=True))
    with pytest.raises(ValueError, match="untied"):
        pack_omx_xort_checkpoint(
            tied_dir, tmp_path / "fail_tied", hot_format="affine_q4_g64", n_hot=2, bitwoven_lm_head=True
        )

    # Refuse Wave 0B quantized cold expert repack even with use_rushton_trunk=True.
    with pytest.raises(ValueError, match="Wave 0B"):
        pack_omx_xort_checkpoint(
            base_q6,
            tmp_path / "fail_w0b",
            hot_format="affine_q4_g64",
            n_hot=2,
            use_rushton_trunk=True,
            trunk_target_bpw=4.5,
        )

    # Refuse downgrading every protected trunk category (router, shared_expert, qsa, ple_proj, tiny_n, l0_gdn, hcm).
    locs, _ = scan_checkpoint_tensors(base_q6)
    stems_by_cat: dict[str, str] = {}
    for k in sorted(locs):
        if k.endswith(".weight"):
            c = _canonical(k[: -len(".weight")])
            cat = classify_protected_trunk_tensor(c, shape=locs[k].shape)
            if cat and cat not in stems_by_cat:
                stems_by_cat[cat] = c
    protected_targets = list(stems_by_cat.values()) + ["hyper_connection_mixer.input_mix_weight_down"]
    assert {"router", "shared_expert", "qsa", "ple_proj", "tiny_n", "l0_gdn"} <= set(stems_by_cat)
    for stem in protected_targets:
        with pytest.raises(ValueError, match="protected trunk"):
            pack_omx_xort_checkpoint(
                base_q6,
                tmp_path / "fail_prot",
                hot_format="xort3_g128",
                n_hot=2,
                bf16_expert_source=bf16_root,
                trunk_quant_plan={stem: {"bits": 4, "group_size": 64}},
            )

    # Refuse bits < 8 unpinned trunk stem without allow_lossy_trunk_repack=True.
    base_low = tmp_path / "base_low"
    _write_sharded_checkpoint(
        base_low,
        cfg,
        trunk_q8=True,
        moe_q4=False,
        unpinned_override_bits={"layers.2.linear_attn.in_proj_qkv": 6},
    )
    with pytest.raises(ValueError, match="lossy trunk repack"):
        pack_omx_xort_checkpoint(
            base_low,
            tmp_path / "fail_low",
            hot_format="affine_q4_g64",
            n_hot=2,
            trunk_target_bpw=4.5,
        )

    # Allow with allow_lossy_trunk_repack=True.
    rep_low_ok = pack_omx_xort_checkpoint(
        base_low,
        tmp_path / "ok_low",
        hot_format="affine_q4_g64",
        n_hot=4,
        trunk_target_bpw=4.5,
        allow_lossy_trunk_repack=True,
    )
    assert rep_low_ok.trunk_requantized_stems > 0

    # Warn when allow_quantized_router=True on a 16 GB residency pack, and accept local Q8_g64 lm_head.
    base_q8_local = tmp_path / "base_q8_local"
    _write_sharded_checkpoint(
        base_q8_local, cfg, embed_mode="q8", lm_head_mode="q8", trunk_q8=True, moe_q4=False
    )
    with pytest.warns(UserWarning, match="fp32_router=True"):
        rep_loc = pack_omx_xort_checkpoint(
            base_q8_local,
            tmp_path / "out_local_q8",
            hot_format="affine_q4_g64",
            n_hot=4,
            bitwoven_lm_head=True,
            bitwoven_hi4_resident=False,
            allow_quantized_router=True,
            trunk_target_bpw=4.5,
        )
    assert rep_loc.bitwoven_lm_head is True
    assert rep_loc.trunk_requantized_stems > 0

    # Atomic failure between save_q8_g64_bitwoven_safetensors and os.replace cleans up .tmp.
    out_fail_atom = tmp_path / "fail_atom"
    orig_rep = q4_pkg.os.replace

    def _boom_replace(src: Any, dst: Any) -> None:
        if str(dst).endswith("lm_head_hi4.safetensors"):
            raise OSError("simulated power loss")
        orig_rep(src, dst)

    monkeypatch.setattr(q4_pkg.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated power loss"):
        pack_omx_xort_checkpoint(
            base_q8_local,
            out_fail_atom,
            hot_format="affine_q4_g64",
            n_hot=4,
            bitwoven_lm_head=True,
        )
    monkeypatch.setattr(q4_pkg.os, "replace", orig_rep)
    assert not (out_fail_atom / "lm_head_hi4.safetensors").exists()
    assert not list((out_fail_atom / ".partial").glob("*.tmp"))

    # Intermediate Rushton trunk_budget_bytes allocates mixed bits within budget.
    base_rushton = tmp_path / "base_rush"
    _write_sharded_checkpoint(base_rushton, cfg, trunk_q8=True, moe_q4=False)
    rep_dense_lm = pack_omx_xort_checkpoint(
        base_rushton, tmp_path / "out_local_bf16_lm", hot_format="affine_q4_g64", n_hot=4, bitwoven_lm_head=True
    )
    assert rep_dense_lm.bitwoven_lm_head is True
    assert json.loads((tmp_path / "out_local_bf16_lm" / "config.json").read_text())["bitwoven_lm_head"]["source"] == "local_base"
    out_r45 = tmp_path / "out_r45"
    out_r85 = tmp_path / "out_r85"
    r45 = pack_omx_xort_checkpoint(
        base_rushton, out_r45, hot_format="affine_q4_g64", n_hot=4, use_rushton_trunk=True, trunk_target_bpw=4.5
    )
    r85 = pack_omx_xort_checkpoint(
        base_rushton, out_r85, hot_format="affine_q4_g64", n_hot=4, use_rushton_trunk=True, trunk_target_bpw=8.5
    )
    assert r45.trunk_bytes is not None and r85.trunk_bytes is not None
    assert r45.trunk_bytes < r85.trunk_bytes
    assert r85.trunk_requantized_stems == 0

    # Resume test: fail after layer 2 + lm_head are saved (reorder via save_pack_manifest_atomic hook),
    # then resume without re-fetching model-00032 and preserve L2 trunk_requant_overrides!
    out_res = tmp_path / "out_resume"
    orig_save = q4_pkg.save_pack_manifest_atomic
    fired = False

    def _fail_after_lm_head(od: Path, man: Any) -> Any:
        nonlocal fired
        res = orig_save(od, man)
        if not fired and "aux_lm_head_hi4" in man.completed_aux and 2 in man.completed_layers:
            fired = True
            raise RuntimeError("simulated interrupt after lm_head + layer 2")
        return res

    with _CountingFileServer(bf16_root) as srv:
        monkeypatch.setattr(q4_pkg, "save_pack_manifest_atomic", _fail_after_lm_head)
        with pytest.raises(RuntimeError, match="simulated interrupt"):
            pack_omx_xort_checkpoint(
                base_q6,
                out_res,
                hot_format="xort3_g128",
                n_hot=2,
                bf16_expert_source=None,
                stream_hf_shards=True,
                bf16_url_map=srv.url_map(),
                stream_bf16_lm_head=True,
                bitwoven_lm_head=True,
                trunk_target_bpw=4.5,
                strip_ple=True,
                n_alpha=1,
            )
        monkeypatch.setattr(q4_pkg, "save_pack_manifest_atomic", orig_save)
        assert srv.counts["model-00032-of-00033.safetensors"] == 1

        # Changing pack options on resume fails closed.
        with pytest.raises(PackResumeMismatchError):
            pack_omx_xort_checkpoint(
                base_q6,
                out_res,
                hot_format="xort3_g128",
                n_hot=2,
                bf16_expert_source=None,
                stream_hf_shards=True,
                bf16_url_map=srv.url_map(),
                stream_bf16_lm_head=True,
                bitwoven_lm_head=True,
                trunk_target_bpw=6.5,
                strip_ple=True,
                resume=True,
                n_alpha=1,
            )

        # Resume completes without re-fetching model-00032 (count stays 1) and retains overrides.
        rep_res = pack_omx_xort_checkpoint(
            base_q6,
            out_res,
            hot_format="xort3_g128",
            n_hot=2,
            bf16_expert_source=None,
            stream_hf_shards=True,
            bf16_url_map=srv.url_map(),
            stream_bf16_lm_head=True,
            bitwoven_lm_head=True,
            trunk_target_bpw=4.5,
            strip_ple=True,
            resume=True,
            n_alpha=1,
        )
        assert srv.counts["model-00032-of-00033.safetensors"] == 1
        assert rep_res.layers_resumed == [0, 1, 2]
        assert rep_res.trunk_requantized_stems > 0
        res_cfg = json.loads((out_res / "config.json").read_text())
        assert res_cfg["quantization"]["language_model.model.layers.2.linear_attn.in_proj_qkv"]["bits"] == 4
        m_ok = load_qwen4_model(out_res, fp32_router=True, ple_path=base_q6)
        m_ok.close()


# ---------------------------------------------------------------------------
# 4. Exact integer-byte decimal GB vs GiB 16 GB budget assertions
# ---------------------------------------------------------------------------


def test_decimal_gb_vs_gib_16gb_budget_accounting() -> None:
    cap_78_gb = (16 * 1_000_000_000 * 78) // 100
    cap_80_gb = (16 * 1_000_000_000 * 80) // 100
    cap_78_gib = (16 * (1024**3) * 78) // 100
    assert cap_78_gb == 12_480_000_000
    assert cap_80_gb == 12_800_000_000
    assert cap_78_gb < cap_78_gib

    # Header-verified Qwen4-35B-A3B interactive 16 GB residency budget (32h xort3 + 224c xort2).
    wired_moe = 9_563_000_000
    wired_trunk = 1_284_000_000
    wired_embed = 0
    wired_hi4_head = 286_280_858
    wired_total = wired_moe + wired_trunk + wired_embed + wired_hi4_head
    assert wired_total == 11_133_280_858
    assert wired_total + 900_000_000 <= cap_78_gb  # 4K B=1
    assert wired_total + 1_200_000_000 <= cap_78_gb  # 4K B=4


# ---------------------------------------------------------------------------
# 5. Blind-review regression tests (P1-1..P1-3, P2-1..P2-4, P2-6)
# ---------------------------------------------------------------------------


def test_p2_6_oq4e_shaped_config_no_text_config_quantization_shadow(tmp_path: Path) -> None:
    cfg = _mini_cfg(
        num_layers=3,
        num_experts=4,
        hidden_size=128,
        vocab_size=64,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
    )
    base = tmp_path / "base_oq4e_shape"
    _write_sharded_checkpoint(
        base,
        cfg,
        embed_mode="q8",
        lm_head_mode="q8",
        trunk_q8=True,
        moe_q4=False,
        wrap_text_config=True,
        seed=6161,
    )
    # Match real Qwen4-35B-A3B-oQ4e-mtp: `quantization` only at top level, global-only
    # `quantization_config` at top level, and neither key inside `text_config`.
    cfg_doc = json.loads((base / "config.json").read_text())
    cfg_doc["text_config"].pop("quantization", None)
    cfg_doc["text_config"].pop("quantization_config", None)
    cfg_doc["quantization_config"] = {"bits": 4, "group_size": 64, "mode": "affine"}
    cfg_doc["quantization"]["bits"] = 4
    (base / "config.json").write_text(json.dumps(cfg_doc, indent=2) + "\n")

    out = tmp_path / "out_oq4e_shape"
    rep = pack_omx_xort_checkpoint(
        base,
        out,
        hot_format="affine_q4_g64",
        n_hot=4,
        bitwoven_lm_head=True,
        use_rushton_trunk=True,
        trunk_target_bpw=4.5,
    )
    assert rep.trunk_requantized_stems > 0
    out_cfg = json.loads((out / "config.json").read_text())
    assert "quantization" not in out_cfg["text_config"]
    assert "quantization_config" not in out_cfg["text_config"]
    pfx = "language_model.model."
    # Preserved non-trunk & protected Q8 overrides must NOT be shadowed.
    assert out_cfg["quantization"][f"{pfx}embed_tokens"]["bits"] == 8
    assert out_cfg["quantization"][f"{pfx}layers.0.linear_attn.in_proj_qkv"]["bits"] == 8
    assert out_cfg["quantization"][f"{pfx}layers.1.self_attn.q_proj"]["bits"] == 8
    assert out_cfg["quantization"][f"{pfx}layers.2.linear_attn.in_proj_qkv"]["bits"] == 4
    # Reload with resident embed_tokens so `_quant_spec` validates every preserved Q8 override.
    m = load_qwen4_model(out, mmap_embeddings=False, fp32_router=True)
    m.close()

    # Dense-BF16 source (neither root nor text_config has `quantization`): create top-level only.
    base_dense = tmp_path / "base_dense"
    _write_sharded_checkpoint(
        base_dense, cfg, embed_mode="bf16", lm_head_mode="bf16", trunk_q8=False, moe_q4=False, wrap_text_config=True
    )
    d_doc = json.loads((base_dense / "config.json").read_text())
    d_doc.pop("quantization", None)
    d_doc.pop("quantization_config", None)
    d_doc["text_config"].pop("quantization", None)
    d_doc["text_config"].pop("quantization_config", None)
    (base_dense / "config.json").write_text(json.dumps(d_doc, indent=2) + "\n")
    out_dense = tmp_path / "out_dense"
    pack_omx_xort_checkpoint(
        base_dense, out_dense, hot_format="affine_q4_g64", n_hot=4, trunk_target_bpw=4.5
    )
    dense_cfg = json.loads((out_dense / "config.json").read_text())
    assert isinstance(dense_cfg.get("quantization"), dict) and dense_cfg["quantization"]
    assert "quantization" not in dense_cfg["text_config"]
    md = load_qwen4_model(out_dense, fp32_router=True)
    md.close()


def test_p2_6_trunk_budget_bytes_tight_intermediate_infeasible(tmp_path: Path) -> None:
    cfg = _mini_cfg(
        num_layers=4,
        num_experts=4,
        hidden_size=128,
        vocab_size=64,
        layer_types=["linear_attention"] * 4,
    )
    base = tmp_path / "base_budget"
    _write_sharded_checkpoint(base, cfg, trunk_q8=True, moe_q4=False, seed=7171)

    r45 = pack_omx_xort_checkpoint(
        base, tmp_path / "r45", hot_format="affine_q4_g64", n_hot=4, use_rushton_trunk=True, trunk_target_bpw=4.5
    )
    r85 = pack_omx_xort_checkpoint(
        base, tmp_path / "r85", hot_format="affine_q4_g64", n_hot=4, use_rushton_trunk=True, trunk_target_bpw=8.5
    )
    assert r45.trunk_bytes is not None and r85.trunk_bytes is not None
    assert r45.trunk_bytes < r85.trunk_bytes

    # Tight budget at exact `r45.trunk_bytes` must NOT overshoot (non2d_trunk_bytes accounted!).
    r_tight = pack_omx_xort_checkpoint(
        base,
        tmp_path / "r_tight",
        hot_format="affine_q4_g64",
        n_hot=4,
        use_rushton_trunk=True,
        trunk_budget_bytes=r45.trunk_bytes,
    )
    assert r_tight.trunk_bytes is not None and r_tight.trunk_bytes <= r45.trunk_bytes
    assert r_tight.trunk_bytes == r45.trunk_bytes

    # Intermediate budget fits strictly and produces mixed bits.
    mid_b = (r45.trunk_bytes + r85.trunk_bytes) // 2
    r_mid = pack_omx_xort_checkpoint(
        base,
        tmp_path / "r_mid",
        hot_format="affine_q4_g64",
        n_hot=4,
        use_rushton_trunk=True,
        trunk_budget_bytes=mid_b,
    )
    assert r_mid.trunk_bytes is not None
    assert r45.trunk_bytes < r_mid.trunk_bytes <= mid_b < r85.trunk_bytes
    mid_cfg = json.loads((tmp_path / "r_mid" / "config.json").read_text())
    unpin_bits = {
        mid_cfg["quantization"][f"language_model.model.layers.{li}.linear_attn.{p}"]["bits"]
        for li in (1, 2, 3)
        for p in ("in_proj_qkv", "in_proj_z", "out_proj")
    }
    assert len(unpin_bits) >= 2

    # Infeasible: 1 byte below floor (below pinned + min unpinned 2D + non-2D).
    with pytest.raises(ValueError, match="Infeasible trunk_budget_bytes"):
        pack_omx_xort_checkpoint(
            base,
            tmp_path / "r_fail_floor",
            hot_format="affine_q4_g64",
            n_hot=4,
            use_rushton_trunk=True,
            trunk_budget_bytes=r45.trunk_bytes - 1,
        )

    # Infeasible: below fixed non-2D trunk floor.
    with pytest.raises(ValueError, match="non-2D trunk floor"):
        pack_omx_xort_checkpoint(
            base,
            tmp_path / "r_fail_non2d",
            hot_format="affine_q4_g64",
            n_hot=4,
            use_rushton_trunk=True,
            trunk_budget_bytes=1,
        )


def test_p2_6_mid_layer_resume_rushton_kl_frozen_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _mini_cfg(
        num_layers=4,
        num_experts=4,
        hidden_size=128,
        vocab_size=64,
        layer_types=["linear_attention"] * 4,
    )
    base = tmp_path / "base_res_kl"
    _write_sharded_checkpoint(base, cfg, trunk_q8=True, moe_q4=False, seed=8181)

    r45 = pack_omx_xort_checkpoint(
        base, tmp_path / "ref45", hot_format="affine_q4_g64", n_hot=4, use_rushton_trunk=True, trunk_target_bpw=4.5
    )
    r85 = pack_omx_xort_checkpoint(
        base, tmp_path / "ref85", hot_format="affine_q4_g64", n_hot=4, use_rushton_trunk=True, trunk_target_bpw=8.5
    )
    assert r45.trunk_bytes is not None and r85.trunk_bytes is not None
    # One-third headroom puts L1/L2/L3 in active competition so coupling strictly changes the plan.
    mid_b = r45.trunk_bytes + (r85.trunk_bytes - r45.trunk_bytes) // 3

    # Identical traffic/distortion -> identical permutations, yet vastly different kl_frozen_layer.
    traffic = np.tile(np.array([100.0, 50.0, 10.0, 1.0]), (4, 1))
    dist = np.ones((4, 4), dtype=np.float64)
    # cal_a puts 1e6 coupling at L2 -> huge pullback on L1 only (L1->8.5, L2->4.5 at 50% budget);
    # cal_b puts 1e6 coupling at L3 -> equal pullback on L1 & L2 (L1->6.5, L2->6.5 at 50% budget);
    # uniform coupling (no calibration) also keeps L1 & L2 balanced -> different from cal_a!
    cal_a = MixedBitCalibration(
        traffic_counts=traffic,
        expert_distortion=dist,
        kl_frozen_layer=np.array([1.0, 1.0, 1e6, 1.0], dtype=np.float64),
    )
    cal_b = MixedBitCalibration(
        traffic_counts=traffic,
        expert_distortion=dist,
        kl_frozen_layer=np.array([1.0, 1.0, 1.0, 1e6], dtype=np.float64),
    )
    ref_a_dir = tmp_path / "ref_a"
    ref_b_dir = tmp_path / "ref_b"
    ref_u_dir = tmp_path / "ref_u"
    rep_a = pack_omx_xort_checkpoint(
        base, ref_a_dir, hot_format="affine_q4_g64", n_hot=4, calibration=cal_a,
        use_rushton_trunk=True, trunk_budget_bytes=mid_b,
    )
    pack_omx_xort_checkpoint(
        base, ref_b_dir, hot_format="affine_q4_g64", n_hot=4, calibration=cal_b,
        use_rushton_trunk=True, trunk_budget_bytes=mid_b,
    )
    pack_omx_xort_checkpoint(
        base, ref_u_dir, hot_format="affine_q4_g64", n_hot=4,
        use_rushton_trunk=True, trunk_budget_bytes=mid_b,
    )
    man_a = json.loads((ref_a_dir / "pack_manifest.json").read_text())
    man_b = json.loads((ref_b_dir / "pack_manifest.json").read_text())
    man_u = json.loads((ref_u_dir / "pack_manifest.json").read_text())
    assert man_a["pack_options"]["perm_sha256"] == man_b["pack_options"]["perm_sha256"]
    assert man_a["extra"]["trunk_plan_sha256"] != man_b["extra"]["trunk_plan_sha256"]
    assert man_a["extra"]["trunk_plan_sha256"] != man_u["extra"]["trunk_plan_sha256"]

    # Interrupt right after layer 0 (layers 1, 2, 3 still pending!).
    out_res = tmp_path / "res_mid"
    orig_save = q4_pkg.save_pack_manifest_atomic
    fired = False

    def _fail_after_l0(od: Path, man: Any) -> Any:
        nonlocal fired
        res = orig_save(od, man)
        if not fired and 0 in man.completed_layers and 1 not in man.completed_layers:
            fired = True
            raise RuntimeError("stop after layer 0")
        return res

    monkeypatch.setattr(q4_pkg, "save_pack_manifest_atomic", _fail_after_l0)
    with pytest.raises(RuntimeError, match="stop after layer 0"):
        pack_omx_xort_checkpoint(
            base, out_res, hot_format="affine_q4_g64", n_hot=4, calibration=cal_a,
            use_rushton_trunk=True, trunk_budget_bytes=mid_b,
        )
    monkeypatch.setattr(q4_pkg, "save_pack_manifest_atomic", orig_save)

    # Resuming with modified kl_frozen_layer (same perm_sha256!) raises PackResumeMismatchError.
    with pytest.raises(PackResumeMismatchError, match="trunk plan mismatch"):
        pack_omx_xort_checkpoint(
            base, out_res, hot_format="affine_q4_g64", n_hot=4, calibration=cal_b,
            use_rushton_trunk=True, trunk_budget_bytes=mid_b, resume=True,
        )

    # Corrupting trunk_plan_sha256 fails closed with PackResumeIntegrityError.
    mp = out_res / "pack_manifest.json"
    orig_mp_text = mp.read_text()
    tampered = json.loads(orig_mp_text)
    tampered["extra"]["trunk_plan_sha256"] = "0" * 64
    mp.write_text(json.dumps(tampered))
    with pytest.raises(PackResumeIntegrityError, match="trunk_plan_targets SHA-256 mismatch"):
        pack_omx_xort_checkpoint(
            base, out_res, hot_format="affine_q4_g64", n_hot=4,
            use_rushton_trunk=True, trunk_budget_bytes=mid_b, resume=True,
        )
    mp.write_text(orig_mp_text)

    # Resuming WITHOUT calibration restores run-1's exact trunk plan & trunk_bytes!
    rep_res = pack_omx_xort_checkpoint(
        base, out_res, hot_format="affine_q4_g64", n_hot=4,
        use_rushton_trunk=True, trunk_budget_bytes=mid_b, resume=True,
    )
    assert rep_res.layers_resumed == [0]
    assert rep_res.layers_packed_this_run == [1, 2, 3]
    assert rep_res.trunk_bytes == rep_a.trunk_bytes
    assert (
        json.loads((out_res / "config.json").read_text())["quantization"]
        == json.loads((ref_a_dir / "config.json").read_text())["quantization"]
    )


def test_p2_6_symlink_escape_hidden_mismatch_orphan_cleanup_and_non_mult_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _mini_cfg(num_layers=1, hidden_size=128, vocab_size=70)
    ckpt = tmp_path / "ckpt_nm"
    _write_sharded_checkpoint(ckpt, cfg, lm_head_mode="bf16", seed=9191)

    # (d) Symlink escape in config.bitwoven_lm_head.
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"not-a-valid-st")
    sym = ckpt / "link_hi4.safetensors"
    sym.symlink_to(outside)
    cfg_raw = json.loads((ckpt / "config.json").read_text())
    cfg_raw["bitwoven_lm_head"] = {"hi4_file": "link_hi4.safetensors", "lo4_file": "link_hi4.safetensors"}
    cfg_raw["text_config"]["bitwoven_lm_head"] = dict(cfg_raw["bitwoven_lm_head"])
    (ckpt / "config.json").write_text(json.dumps(cfg_raw))
    with pytest.raises(ValueError, match="escapes checkpoint directory"):
        load_qwen4_model(ckpt)
    sym.unlink()
    cfg_raw.pop("bitwoven_lm_head")
    cfg_raw["text_config"].pop("bitwoven_lm_head")
    (ckpt / "config.json").write_text(json.dumps(cfg_raw))

    # (e) hidden_size mismatch closes BitWovenQ8ColdLMHead cleanly.
    bad_h = tmp_path / "bad_h"
    bad_h.mkdir()
    wh = mx.ones((70, 192), dtype=mx.bfloat16)
    wq, sq, bq = mx.quantize(wh, group_size=64, bits=8, mode="affine")
    mx.eval(wq, sq, bq)
    save_q8_g64_bitwoven_safetensors(
        bad_h / "hi4.safetensors", bad_h / "lo4.safetensors", pack_q8_g64_to_hi4_lo4(wq, sq, bq, group_size=64)
    )
    closed_count = 0
    orig_close = BitWovenQ8ColdLMHead.close

    def _spy_close(self: BitWovenQ8ColdLMHead) -> None:
        nonlocal closed_count
        closed_count += 1
        orig_close(self)

    monkeypatch.setattr(BitWovenQ8ColdLMHead, "close", _spy_close)
    with pytest.raises(ValueError, match="hidden_size"):
        load_qwen4_model(
            ckpt,
            resident_lm_head=False,
            cold_head_hi4_path=bad_h / "hi4.safetensors",
            cold_head_lo4_path=bad_h / "lo4.safetensors",
        )
    assert closed_count >= 1
    monkeypatch.setattr(BitWovenQ8ColdLMHead, "close", orig_close)

    # P2-4: non-2D lm_head.weight raises ValueError instead of IndexError.
    bad_lm = tmp_path / "bad_lm_1d"
    _write_sharded_checkpoint(bad_lm, cfg, add_bitwoven=True, stamp_bitwoven_cfg=False)
    mx.save_safetensors(str(bad_lm / "lm_head.safetensors"), {"language_model.model.lm_head.weight": mx.zeros((70,), dtype=mx.bfloat16)})
    with pytest.raises(ValueError, match="must be 2D"):
        load_qwen4_model(
            bad_lm,
            resident_lm_head=False,
            cold_head_hi4_path=bad_lm / "lm_head_hi4.safetensors",
            cold_head_lo4_path=bad_lm / "lm_head_lo4.safetensors",
        )

    # P2-3: failing os.replace(lo_tmp, lo_dst) removes orphan lm_head_hi4.safetensors.
    out_orphan = tmp_path / "out_orphan"
    orig_rep = q4_pkg.os.replace

    def _boom_lo(src: Any, dst: Any) -> None:
        if str(dst).endswith("lm_head_lo4.safetensors"):
            raise OSError("lo4 replace failed")
        orig_rep(src, dst)

    monkeypatch.setattr(q4_pkg.os, "replace", _boom_lo)
    with pytest.raises(OSError, match="lo4 replace failed"):
        pack_omx_xort_checkpoint(ckpt, out_orphan, hot_format="affine_q4_g64", n_hot=4, bitwoven_lm_head=True)
    monkeypatch.setattr(q4_pkg.os, "replace", orig_rep)
    assert not (out_orphan / "lm_head_hi4.safetensors").exists()
    assert not (out_orphan / "lm_head_lo4.safetensors").exists()
    assert not list((out_orphan / ".partial").glob("*.tmp"))

    # (f) Non-multiple vocab_size=70 % bitwoven_chunk_rows=16 != 0 + active_vocab_size=50 < 70 + remapping.
    out_nm = tmp_path / "out_nm"
    pack_omx_xort_checkpoint(
        ckpt, out_nm, hot_format="affine_q4_g64", n_hot=4, bitwoven_lm_head=True, bitwoven_chunk_rows=16
    )
    m_sub = load_qwen4_model(out_nm, active_vocab_size=50, sample_indices=[49, 10, 0, 25], fp32_router=True)
    try:
        assert m_sub.lm_head.size == 4
        with BitWovenQ8ColdLMHead(out_nm / "lm_head_hi4.safetensors", out_nm / "lm_head_lo4.safetensors", 70) as bw_full:
            assert bw_full.full_vocab_size == 70
            x = mx.array(np.random.default_rng(5).standard_normal((128,)).astype(np.float32), dtype=mx.bfloat16)
            got = m_sub.lm_head(x)
            ref = bw_full.compute_full_logits_1d(x)[mx.array([49, 10, 0, 25])]
            np.testing.assert_allclose(
                np.asarray(got.astype(mx.float32)),  # guard: allow-fp32
                np.asarray(ref.astype(mx.float32)),  # guard: allow-fp32
                atol=1e-2,
            )
    finally:
        m_sub.close()


def test_p2_1_p2_2_wrapper_empty_vocab_all_nan_zero_scans_and_inf_rows(tmp_path: Path) -> None:
    # v_size == 0 must return empty arrays with 0 calls to rows / compute_full_logits_1d.
    class _EmptyCold:
        size = 0
        spec = None
        calls = 0

        def rows(self, _idx: Any) -> Any:
            self.calls += 1
            raise AssertionError("rows must not be called for v_size == 0")

        def compute_full_logits_1d(self, _x: Any) -> Any:
            self.calls += 1
            raise AssertionError("compute_full_logits_1d must not be called for v_size == 0")

    ec = _EmptyCold()
    ew = ColdLMHeadWrapper(ec, tile_rows=16)
    assert ew(mx.zeros((16,), dtype=mx.bfloat16)).shape == (0,)
    assert ew(mx.zeros((4, 16), dtype=mx.bfloat16)).shape == (4, 0)
    assert ew.exact_row(mx.zeros((16,), dtype=mx.bfloat16)).shape == (0,)
    assert ec.calls == 0

    # All-NaN fallback on ColdLMHead (tiled path) must scan 0 SSD tiles!
    w = mx.array(np.random.default_rng(13).standard_normal((64, 128)).astype(np.float32), dtype=mx.bfloat16)
    dp = tmp_path / "d.safetensors"
    mx.save_safetensors(str(dp), {"w": w})
    cold = ColdLMHead({"weight": (dp, "w")}, 64, spec=None)
    wrap = ColdLMHeadWrapper(cold, tile_rows=16)
    scan_calls = 0
    orig_rows = cold.rows

    def _spy(idx: Any) -> Any:
        nonlocal scan_calls
        scan_calls += 1
        return orig_rows(idx)

    cold.rows = _spy  # type: ignore[method-assign]
    try:
        out = wrap.argmax_batch(mx.full((3, 128), mx.nan, dtype=mx.float32))  # guard: allow-fp32
        assert np.array_equal(np.asarray(out), np.array([-1, -1, -1], dtype=np.int32))
        assert scan_calls == 0
    finally:
        wrap.close()

    # Mixed [finite, +inf, NaN] rows on BitWovenQ8ColdLMHead route inf via tiled fallback cleanly.
    wq, sq, bq = mx.quantize(w, group_size=64, bits=8, mode="affine")
    mx.eval(wq, sq, bq)
    hi_p, lo_p = tmp_path / "hi.safetensors", tmp_path / "lo.safetensors"
    save_q8_g64_bitwoven_safetensors(hi_p, lo_p, pack_q8_g64_to_hi4_lo4(wq, sq, bq, group_size=64))
    with BitWovenQ8ColdLMHead(hi_p, lo_p, 64, hi4_resident=True) as bw:
        wbw = ColdLMHeadWrapper(bw, tile_rows=16)
        xf = mx.array(np.random.default_rng(19).standard_normal((1, 128)).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        exp_fin = int(wbw.argmax_batch(xf)[0].item())
        mixed = mx.concatenate(
            [xf, mx.full((1, 128), mx.inf, dtype=mx.float32), mx.full((1, 128), mx.nan, dtype=mx.float32)],  # guard: allow-fp32
            axis=0,
        )
        got = wbw.argmax_batch(mixed)
        assert int(got[0].item()) == exp_fin
        assert int(got[2].item()) == -1

