"""Pure-CPU tests for single-tenant `(schema_hash, mode)` `SessionSuffixTree` reuse (`fs-0a77`).

Verifies:
  1. Zero eager `mlx` / VLM loading on `structured_suffix_cache_key`,
     `order_batch_by_structured_suffix_key`, and `FastOCR.structured_batch_suffix_scope`.
  2. Canonical key determinism (dict key-order invariance, JSON string / Mapping / Pydantic
     equivalence) and fail-closed validation on invalid `tenant_id`, uncanonicalizable schemas,
     invalid pool limits, and nested mismatched `tenant_id`.
  3. Real multi-document structured JSON (`cord_v2`-style with zero-clone GaaD) and HTML table
     (`fintabnet`-style) replay through `_DocumentSessionPLDDrafter` + `SessionSuffixTree`:
     100% bit-exact greedy token parity AND measurable cross-document draft acceptance lift
     (`> +30%` on structured JSON receipts) with strictly fewer LM forward steps.
  4. Strict isolation & safety invariants:
     - Zero cross-tenant bleed (tenant exit -> 0 residual trees; next tenant starts cold).
     - Zero cross-schema / cross-mode bleed (both `B=1` and `B >= 2` mixed-schema waves).
     - Default outside-scope ReCue parity (`ocr_pdf` / `ocr_images(same_document=False)`).
     - `temperature > 0.0` fail-closed disable (zero drafting, zero ingestion, zero pool mutation).
     - Hard bounded memory (`<= 4 MiB` per tree, `<= max_slots * 4 MiB <= 16 MiB` total) and
       explicit LRU eviction with `reset_session()`.
     - Deterministic cleanup on `_on_memory_shed()`, `close()`, and exception exit.
  5. `FastOCR.structured_batch_suffix_scope` lazy attachment + multi-PDF preservation,
     `cli._run_inputs` / `--reuse-batch-suffix` end-to-end mixed image+PDF order & cleanup,
     and `order_batch_by_structured_suffix_key` stability + exact inverse-permutation round-trip.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType, SimpleNamespace
from typing import Any, Iterator, Sequence
import weakref

import llguidance
import mlx.core as mx
import numpy as np
from PIL import Image
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

import fast_ocr.cli as cli_mod
from fast_ocr.ovis_engine import (
    _DEFAULT_PDF_SUFFIX_MAX_BYTES,
    _DocumentSessionPLDDrafter,
    FastOvisOCREngine,
)
import fast_ocr.pipeline as pipe_mod
from fast_ocr.pipeline import (
    _DEFAULT_BATCH_SUFFIX_MAX_BYTES_TOTAL,
    AutoOCRPipeline,
    FastOCR,
    order_batch_by_structured_suffix_key,
    structured_suffix_cache_key,
)
from fast_ocr.pld_drafter import OCRPLDDrafter
from fast_ocr.preprocess import QwenVisionInputs, RenderedPDFPage
from fast_ocr.types import OCRBox, OCRLine, OCRResult
from fast_qwen3.model import GrowingKVCache
from fast_shared.grammar import validate_json_against_schema
from fast_shared.suffix_drafter import SessionSuffixTree


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Iterator[None]:
    """Keep every MLX op strictly on CPU (zero Metal/GPU execution)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class _SimpleOCRTokenizer:
    """Self-contained byte-level BPE tokenizer with real `llguidance` support."""

    def __init__(self) -> None:
        base_pieces = ["<pad>", "<eos>", "<bos>", "<vis_start>", "<vis_end>", "<img_tok>", "<vid_tok>"] + sorted(
            pre_tokenizers.ByteLevel.alphabet()
        )
        vocab: dict[str, int] = {piece: idx for idx, piece in enumerate(base_pieces)}
        merges: list[tuple[str, str]] = [
            ("{", '"'),
            ('"', ":"),
            ('":', '"'),
            ('"', ","),
            ('",', '"'),
            ('"', "}"),
            ("<", "t"),
            ("<t", "r"),
            ("<tr", ">"),
            ("<t", "d"),
            ("<td", ">"),
            ("<", "/"),
            ("</", "t"),
            ("</t", "d"),
            ("</td", ">"),
            ("</t", "r"),
            ("</tr", ">"),
        ]
        for a, b in merges:
            merged = a + b
            if merged not in vocab:
                vocab[merged] = len(vocab)

        tok = Tokenizer(BPE(vocab=vocab, merges=merges))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens(
            [
                AddedToken("<pad>", special=True),
                AddedToken("<eos>", special=True),
                AddedToken("<bos>", special=True),
                AddedToken("<vis_start>", special=True),
                AddedToken("<vis_end>", special=True),
                AddedToken("<img_tok>", special=True),
                AddedToken("<vid_tok>", special=True),
            ]
        )
        self._tok = tok
        self._llg_tok: Any | None = None
        self.vocab_size = int(tok.get_vocab_size())
        self.eos_token_id = int(tok.token_to_id("<eos>"))
        self.stop_token_ids = frozenset({self.eos_token_id})

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [int(t) for t in self._tok.encode(text, add_special_tokens=add_special_tokens).ids]

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        ids = [int(t) for t in token_ids if (not skip_special_tokens or int(t) not in self.stop_token_ids)]
        return str(self._tok.decode(ids, skip_special_tokens=skip_special_tokens))

    def llguidance_tokenizer(self) -> Any:
        if self._llg_tok is None:
            self._llg_tok = llguidance.LLTokenizer(self._tok.to_str())
        return self._llg_tok


class _ScriptedCache(GrowingKVCache):
    """Lightweight `GrowingKVCache` tracking exact offset and rewinds on CPU."""

    def __init__(self) -> None:
        super().__init__(step=64)
        self.rewind_calls = 0

    def rewind_to(self, new_offset: int) -> None:
        self.rewind_calls += 1
        self.offset = int(new_offset)


class _ScriptedTargetLM:
    """Deterministic scripted LM predicting a target token stream regardless of verify chunking."""

    def __init__(self, target_ids: Sequence[int], vocab_size: int, eos_id: int) -> None:
        self._target = [int(t) for t in target_ids]
        self._eos_id = int(eos_id)
        self.vocab_size = int(vocab_size)
        self.vocab_n = int(vocab_size)
        self.has_full_vocab_fallback = False
        self.hidden_size = 8
        self.forward_calls = 0
        self.decode_forward_calls = 0
        self._prompt_len = 0

        self.cfg = type(
            "_Cfg",
            (),
            {
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "linear_conv_kernel_dim": 4,
                "head_dim": 8,
                "rot_dims": 8,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
            },
        )()

    def make_cache(self, **_kwargs: Any) -> list[_ScriptedCache]:
        return [_ScriptedCache()]

    def embed_tokens(self, tok_mx: mx.array) -> mx.array:
        b, s = int(tok_mx.shape[0]), int(tok_mx.shape[1])
        return mx.zeros((b, s, self.hidden_size), dtype=mx.float32)  # guard: allow-fp32

    def forward_hidden(
        self,
        tokens: mx.array | None = None,
        cache: Sequence[_ScriptedCache] | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        rope_offset_delta: int = 0,
        rope_trig: Any = None,
        exact_order: bool | None = None,
    ) -> mx.array:
        del rope_offset_delta, rope_trig, exact_order
        assert cache is not None and len(cache) >= 1
        self.forward_calls += 1
        c = cache[0]
        seq_len = int(inputs_embeds.shape[1]) if inputs_embeds is not None else int(tokens.shape[1])  # type: ignore[union-attr]
        start_off = int(c.offset)
        if inputs_embeds is not None and start_off == 0:
            self._prompt_len = seq_len
        elif inputs_embeds is None:
            self.decode_forward_calls += 1
        c.offset = start_off + seq_len
        arr = np.zeros((1, seq_len, self.hidden_size), dtype=np.float32)
        for j in range(seq_len):
            next_gen_pos = (start_off + j + 1) - self._prompt_len
            arr[0, j, 0] = float(next_gen_pos)
        return mx.array(arr, dtype=mx.float32)  # guard: allow-fp32

    def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
        del full_vocab
        h_np = np.asarray(h.astype(mx.float32))
        b, s, _ = h_np.shape
        out = np.full((b, s, self.vocab_n), -8.0, dtype=np.float32)
        for bi in range(b):
            for si in range(s):
                gen_pos = int(round(float(h_np[bi, si, 0])))
                tok = self._target[gen_pos] if 0 <= gen_pos < len(self._target) else self._eos_id
                out[bi, si, tok] = 12.0
        return mx.array(out, dtype=mx.float32)  # guard: allow-fp32


class _StubVisionModel:
    spatial_merge_size = 2

    def __init__(self, hidden_size: int = 8) -> None:
        self._h = hidden_size

        class _Cfg:
            patch_size = 16
            temporal_patch_size = 2
            spatial_merge_size = 2

        self.cfg = _Cfg()

    def __call__(self, _px: mx.array, _grid: list[tuple[int, int, int]]) -> mx.array:
        return mx.zeros((4, self._h), dtype=mx.float32)  # guard: allow-fp32


def _build_stub_engine(
    tok: _SimpleOCRTokenizer,
    *,
    cross_page_suffix: bool = True,
    draft_k: int = 4,
    session_suffix_max_bytes: int = _DEFAULT_PDF_SUFFIX_MAX_BYTES,
) -> FastOvisOCREngine:
    eng = object.__new__(FastOvisOCREngine)
    eng.model_dir = Path("stub-ovisocr3")
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [2, 1, 1]}}}
    eng.output_format = "markdown"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.deskew = "off"
    eng.speculative = "auto"
    eng.draft_k = int(draft_k)
    eng.cross_page_suffix = bool(cross_page_suffix)
    eng.session_suffix_max_bytes = min(_DEFAULT_PDF_SUFFIX_MAX_BYTES, max(65_536, int(session_suffix_max_bytes)))
    eng._doc_suffix_tree = None
    eng._doc_suffix_active = False
    eng._batch_suffix_tenant_id = None
    eng._batch_suffix_depth = 0
    eng._batch_suffix_max_slots = 4
    eng._batch_suffix_max_bytes_per_tree = eng.session_suffix_max_bytes
    eng._batch_suffix_pool = OrderedDict()
    eng.vit_quant_bits = None
    eng.prefill_chunk_size = 0
    eng.max_tokens = 512
    eng.loop_breaker = False
    eng.auto_loop_recover = False
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.kv_i8 = False
    eng.gdn_state_mode = "fp32"
    eng.prompt_first = False
    eng.drop_white_patches = False
    eng.latin_only = False
    eng.script_head_routing = False
    eng.low_confidence_escape = False
    eng.languages = None
    eng.collect_logprob_confidence = "off"
    eng._confidence_worker = None
    eng._prev_mlx_memory_limit = None
    eng._prev_mlx_cache_limit = None
    eng._prev_mlx_wired_limit = None
    eng._memory_lifecycle = None
    eng._memory_governor = None
    eng._wave_reclaimer = None
    eng.image_token_id = int(tok._tok.token_to_id("<img_tok>"))
    eng.vision_start_token_id = int(tok._tok.token_to_id("<vis_start>"))
    eng.vision_end_token_id = int(tok._tok.token_to_id("<vis_end>"))
    eng.video_token_id = int(tok._tok.token_to_id("<vid_tok>"))
    eng.tokenizer = tok
    eng.vocab_remap = None
    eng._new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng.vision_model = _StubVisionModel(hidden_size=8)
    eng.lm = _ScriptedTargetLM([], tok.vocab_size, tok.eos_token_id)
    eng._vision_prepass = None
    eng._grammar_cache = {}
    eng._script_head_k = None
    eng._byte_fallback_ids = frozenset()
    return eng


def _patch_preprocess_for_cpu_stub(monkeypatch: pytest.MonkeyPatch, eng: FastOvisOCREngine) -> None:
    def _fake_prep(*args: Any, **kwargs: Any) -> QwenVisionInputs:
        del args, kwargs
        return QwenVisionInputs(
            pixel_values=np.zeros((1, 4, 4, 3), dtype=np.float32),
            grid_thw=(1, 4, 4),
            num_visual_tokens=4,
            resized_width=56,
            resized_height=56,
        )

    def _fake_prompt(n_vis: int, _prompt_text: str) -> list[int]:
        return [2, eng.vision_start_token_id] + [eng.image_token_id] * int(n_vis) + [eng.vision_end_token_id, 7]

    monkeypatch.setattr("fast_ocr.ovis_engine.build_qwen_vision_inputs", _fake_prep)
    monkeypatch.setattr(eng, "_build_prompt_ids", _fake_prompt)


def _set_page_target(eng: FastOvisOCREngine, target_text: str) -> list[int]:
    tok = eng.tokenizer
    tids = tok.encode(target_text, add_special_tokens=False)
    eng.lm = _ScriptedTargetLM(tids, tok.vocab_size, tok.eos_token_id)
    return tids


# ---------------------------------------------------------------------------
# 1. Zero eager MLX import & canonical key determinism / fail-closed guards
# ---------------------------------------------------------------------------


def test_zero_eager_mlx_on_key_helper_and_fastocr_batch_scope_cpu() -> None:
    """Importing key/order helpers & entering `FastOCR.structured_batch_suffix_scope` never imports MLX."""
    pkg_ocr_src = Path(__file__).resolve().parents[1] / "src"
    pkg_shared_src = Path(__file__).resolve().parents[2] / "fast-shared" / "src"
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{pkg_ocr_src}{os.pathsep}{pkg_shared_src}"
    code = (
        "import sys\n"
        "from fast_ocr.pipeline import FastOCR, structured_suffix_cache_key, order_batch_by_structured_suffix_key\n"
        "import fast_ocr.cli as cli\n"
        "k = structured_suffix_cache_key(tenant_id='t-zero', schema={'b': 2, 'a': 1}, "
        "output_format='raw', table_mode='hybrid', strict_markdown_grammar=False)\n"
        "o, inv = order_batch_by_structured_suffix_key(tenant_id='t-zero', schemas=[{'b': 2, 'a': 1}, None, {'a': 1, 'b': 2}])\n"
        "assert o == [0, 2, 1] and inv == [0, 2, 1]\n"
        "ocr = FastOCR(backend='auto', cross_page_suffix=True)\n"
        "with ocr.structured_batch_suffix_scope(tenant_id='t-zero', max_slots=4):\n"
        "    assert ocr._ovis is None\n"
        "assert 'mlx' not in sys.modules\n"
        "assert 'mlx.core' not in sys.modules\n"
        "assert 'fast_ocr.ovis_engine' not in sys.modules\n"
        "assert cli.build_parser().parse_args(['run', 'a.png']).reuse_batch_suffix is False\n"
        "print('OK', k[0], len(k[1]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "OK t-zero 64" in proc.stdout


def test_canonical_key_determinism_and_fail_closed_validation_cpu() -> None:
    """Canonical key matches across key orders/JSON strings/Pydantic and fails closed on invalid inputs."""
    dict_a = {"a": 1, "b": {"z": True, "y": [1, 2]}}
    dict_b = {"b": {"y": [1, 2], "z": True}, "a": 1}
    json_str = json.dumps(dict_b)
    proxy_a = MappingProxyType({"b": MappingProxyType({"y": [1, 2], "z": True}), "a": 1})

    class _FakePydanticModel:
        @classmethod
        def model_json_schema(cls) -> dict[str, Any]:
            return dict_b

    class _FakePydanticV1Model:
        @classmethod
        def schema(cls) -> dict[str, Any]:
            return dict_b

    k_dict_a = structured_suffix_cache_key(
        tenant_id="acme", schema=dict_a, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
    )
    k_dict_b = structured_suffix_cache_key(
        tenant_id="acme", schema=dict_b, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
    )
    k_str = structured_suffix_cache_key(
        tenant_id="acme", schema=json_str, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
    )
    k_proxy = structured_suffix_cache_key(
        tenant_id="acme", schema=proxy_a, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
    )
    k_pyd_cls = structured_suffix_cache_key(
        tenant_id="acme", schema=_FakePydanticModel, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
    )
    k_pyd_inst = structured_suffix_cache_key(
        tenant_id="acme", schema=_FakePydanticModel(), output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
    )
    k_pydv1_cls = structured_suffix_cache_key(
        tenant_id="acme", schema=_FakePydanticV1Model, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
    )
    k_pydv1_inst = structured_suffix_cache_key(
        tenant_id="acme", schema=_FakePydanticV1Model(), output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
    )

    assert (
        k_dict_a
        == k_dict_b
        == k_str
        == k_proxy
        == k_pyd_cls
        == k_pyd_inst
        == k_pydv1_cls
        == k_pydv1_inst
    )
    assert k_dict_a[0] == "acme"
    assert len(k_dict_a[1]) == 64

    # `schema=None` uses exact `"__none__"` sentinel, disjoint from JSON `"null"` or `{}`.
    k_none = structured_suffix_cache_key(
        tenant_id="acme", schema=None, output_format="markdown", table_mode="html", strict_markdown_grammar=False
    )
    k_json_null = structured_suffix_cache_key(
        tenant_id="acme", schema="null", output_format="markdown", table_mode="html", strict_markdown_grammar=False
    )
    assert k_none == ("acme", "__none__", "markdown", "html", False)
    assert k_none != k_json_null

    # Mode / format / strict_md / tenant dimensions are all strictly separated.
    assert k_none != structured_suffix_cache_key(
        tenant_id="other", schema=None, output_format="markdown", table_mode="html", strict_markdown_grammar=False
    )
    assert k_none != structured_suffix_cache_key(
        tenant_id="acme", schema=None, output_format="raw", table_mode="html", strict_markdown_grammar=False
    )
    assert k_none != structured_suffix_cache_key(
        tenant_id="acme", schema=None, output_format="markdown", table_mode="gfm", strict_markdown_grammar=False
    )
    assert k_none != structured_suffix_cache_key(
        tenant_id="acme", schema=None, output_format="markdown", table_mode="html", strict_markdown_grammar=True
    )

    # Fail-closed tenant_id validation (never allow global/anonymous buckets).
    for bad_tenant in (None, "", "   ", "\t\n", 123, b"acme", ["acme"]):
        with pytest.raises(ValueError, match="tenant_id"):
            structured_suffix_cache_key(
                tenant_id=bad_tenant,  # type: ignore[arg-type]
                schema=None,
                output_format="markdown",
                table_mode="hybrid",
                strict_markdown_grammar=False,
            )

    # Fail-closed strict_markdown_grammar validation (reject non-bool strings/ints/None).
    for bad_strict in ("false", "0", "true", 1, 0, None):
        with pytest.raises(ValueError, match="strict_markdown_grammar"):
            structured_suffix_cache_key(
                tenant_id="acme",
                schema=None,
                output_format="markdown",
                table_mode="hybrid",
                strict_markdown_grammar=bad_strict,  # type: ignore[arg-type]
            )

    # Fail-closed uncanonicalizable schemas.
    for bad_schema in ("", "   ", "{not valid json", {"x": float("nan")}, {"x": float("inf")}):
        with pytest.raises(ValueError):
            structured_suffix_cache_key(
                tenant_id="acme",
                schema=bad_schema,
                output_format="raw",
                table_mode="hybrid",
                strict_markdown_grammar=False,
            )
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ValueError):
        structured_suffix_cache_key(
            tenant_id="acme", schema=cyclic, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
        )

    class _PlainClass:
        pass

    for bad_obj in (object(), {"x": object()}, {1, 2, 3}, _PlainClass):
        with pytest.raises(TypeError):
            structured_suffix_cache_key(
                tenant_id="acme", schema=bad_obj, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False
            )

    # Nested mismatched tenant_id fails closed on both FastOvisOCREngine and FastOCR!
    tok = _SimpleOCRTokenizer()
    eng = _build_stub_engine(tok)
    with eng.structured_batch_suffix_scope(tenant_id="tenant_a", max_slots=4) as pool:
        # Same tenant re-entry works cleanly and preserves the active pool.
        with eng.structured_batch_suffix_scope(tenant_id="tenant_a", max_slots=4) as inner_pool:
            assert inner_pool is pool
        with pytest.raises(ValueError, match="Cannot nest"):
            with eng.structured_batch_suffix_scope(tenant_id="tenant_b"):
                pass
    assert eng._batch_suffix_tenant_id is None
    assert eng._batch_suffix_depth == 0

    for bad_slots in (0, -1, 9, True, "4"):
        with pytest.raises(ValueError, match="max_slots"):
            with eng.structured_batch_suffix_scope(tenant_id="tenant_a", max_slots=bad_slots):  # type: ignore[arg-type]
                pass
    for bad_bytes in (0, -64, True):
        with pytest.raises(ValueError, match="max_bytes_per_tree"):
            with eng.structured_batch_suffix_scope(
                tenant_id="tenant_a", max_bytes_per_tree=bad_bytes  # type: ignore[arg-type]
            ):
                pass


# ---------------------------------------------------------------------------
# 2. Real multi-doc structured JSON (cord_v2) & HTML table (fintabnet) replay
# ---------------------------------------------------------------------------


def test_structured_json_receipt_replay_parity_and_draft_lift_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CORD-v2-style structured JSON receipts achieve 100% greedy parity and >+30% draft acceptance lift."""
    tok = _SimpleOCRTokenizer()
    receipt_schema = {
        "type": "object",
        "properties": {
            "merchant_name": {"type": "string"},
            "store_location": {"type": "string"},
            "line_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item_description": {"type": "string"},
                        "unit_quantity": {"type": "string"},
                        "line_price": {"type": "string"},
                    },
                    "required": ["item_description", "unit_quantity", "line_price"],
                    "additionalProperties": False,
                },
            },
            "subtotal_amount": {"type": "string"},
            "tax_amount": {"type": "string"},
            "total_amount": {"type": "string"},
        },
        "required": [
            "merchant_name",
            "store_location",
            "line_items",
            "subtotal_amount",
            "tax_amount",
            "total_amount",
        ],
        "additionalProperties": False,
    }
    receipts = [
        json.dumps(
            {
                "merchant_name": "BREADTALK BAKERY",
                "store_location": "NORTH PLAZA",
                "line_items": [
                    {"item_description": "CROISSANT BUTTER", "unit_quantity": "2", "line_price": "8.40"},
                    {"item_description": "ICED AMERICANO", "unit_quantity": "1", "line_price": "4.50"},
                ],
                "subtotal_amount": "12.90",
                "tax_amount": "1.29",
                "total_amount": "14.19",
            },
            separators=(",", ":"),
        ),
        json.dumps(
            {
                "merchant_name": "BREADTALK BAKERY",
                "store_location": "NORTH PLAZA",
                "line_items": [
                    {"item_description": "CROISSANT ALMOND", "unit_quantity": "1", "line_price": "4.80"},
                    {"item_description": "ICED AMERICANO", "unit_quantity": "2", "line_price": "9.00"},
                ],
                "subtotal_amount": "13.80",
                "tax_amount": "1.38",
                "total_amount": "15.18",
            },
            separators=(",", ":"),
        ),
        json.dumps(
            {
                "merchant_name": "BREADTALK BAKERY",
                "store_location": "SOUTH PLAZA",
                "line_items": [
                    {"item_description": "CROISSANT BUTTER", "unit_quantity": "3", "line_price": "12.60"},
                    {"item_description": "MATCHA LATTE", "unit_quantity": "1", "line_price": "5.20"},
                ],
                "subtotal_amount": "17.80",
                "tax_amount": "1.78",
                "total_amount": "19.58",
            },
            separators=(",", ":"),
        ),
        json.dumps(
            {
                "merchant_name": "BREADTALK BAKERY",
                "store_location": "NORTH PLAZA",
                "line_items": [
                    {"item_description": "CROISSANT BUTTER", "unit_quantity": "1", "line_price": "4.20"},
                    {"item_description": "MATCHA LATTE", "unit_quantity": "2", "line_price": "10.40"},
                ],
                "subtotal_amount": "14.60",
                "tax_amount": "1.46",
                "total_amount": "16.06",
            },
            separators=(",", ":"),
        ),
        json.dumps(
            {
                "merchant_name": "BREADTALK BAKERY",
                "store_location": "SOUTH PLAZA",
                "line_items": [
                    {"item_description": "CROISSANT ALMOND", "unit_quantity": "2", "line_price": "9.60"},
                    {"item_description": "ICED AMERICANO", "unit_quantity": "1", "line_price": "4.50"},
                ],
                "subtotal_amount": "14.10",
                "tax_amount": "1.41",
                "total_amount": "15.51",
            },
            separators=(",", ":"),
        ),
        json.dumps(
            {
                "merchant_name": "BREADTALK BAKERY",
                "store_location": "NORTH PLAZA",
                "line_items": [
                    {"item_description": "CROISSANT BUTTER", "unit_quantity": "2", "line_price": "8.40"},
                    {"item_description": "MATCHA LATTE", "unit_quantity": "1", "line_price": "5.20"},
                ],
                "subtotal_amount": "13.60",
                "tax_amount": "1.36",
                "total_amount": "14.96",
            },
            separators=(",", ":"),
        ),
    ]
    dummy_img = Image.new("RGB", (64, 64), color=(255, 255, 255))

    # Arm A: default isolated per-document calls (outside structured_batch_suffix_scope).
    eng_off = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_off)
    off_results: list[OCRResult] = []
    off_fwds = 0
    off_accepted = 0
    for idx, rec_json in enumerate(receipts):
        _set_page_target(eng_off, rec_json)
        res = eng_off.ocr_image(
            dummy_img,
            page_index=idx,
            schema=receipt_schema,
            output_format="raw",
            speculative="self",
            draft_k=4,
            ff_splice=True,
        )
        off_results.append(res)
        off_fwds += eng_off.lm.forward_calls
        off_accepted += int(res.timings.accepted_draft_tokens)
        assert "speculative_session_suffix" not in res.metadata

    # Arm B: single-tenant `structured_batch_suffix_scope` across receipts with same schema.
    eng_on = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_on)
    on_results: list[OCRResult] = []
    on_fwds = 0
    on_accepted = 0
    session_accepted = 0
    with eng_on.structured_batch_suffix_scope(tenant_id="tenant-cord-receipts", max_slots=4) as pool:
        for idx, rec_json in enumerate(receipts):
            _set_page_target(eng_on, rec_json)
            res = eng_on.ocr_image(
                dummy_img,
                page_index=idx,
                schema=receipt_schema,
                output_format="raw",
                speculative="self",
                draft_k=4,
                ff_splice=True,
            )
            on_results.append(res)
            on_fwds += eng_on.lm.forward_calls
            on_accepted += int(res.timings.accepted_draft_tokens)
            ss = res.metadata["speculative_session_suffix"]
            assert ss["scope"] == "structured_batch"
            session_accepted += int(ss["session_accepted_tokens"])
        assert len(pool) == 1

    # 1. Exact 100% bit-for-bit greedy parity & JSON schema validity on every receipt.
    for idx, (r_off, r_on) in enumerate(zip(off_results, on_results, strict=True)):
        assert r_on.raw_text == r_off.raw_text == receipts[idx]
        assert r_on.text == r_off.text
        assert validate_json_against_schema(json.loads(r_on.text), receipt_schema) is None

    # 2. Measurable cross-document draft acceptance lift (> +30%) & forward-step speedup!
    assert session_accepted > 0
    assert on_fwds < off_fwds
    lift_pct = ((on_accepted - off_accepted) / max(1, off_accepted)) * 100.0
    assert lift_pct > 30.0, f"Expected >+30% accepted draft lift on structured JSON receipts, got +{lift_pct:.1f}%"
    assert len(eng_on._batch_suffix_pool) == 0


def test_html_table_replay_preserves_pool_across_inner_pdf_scopes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FinTabNet-style HTML tables reuse suffix state across PDFs inside outer batch scope with 0 greedy drift."""
    tok = _SimpleOCRTokenizer()
    tables = [
        "<table><tr><th>Line Item</th><th>FY2024</th><th>FY2025</th></tr>"
        "<tr><td>Total Revenue</td><td>1,240</td><td>1,480</td></tr>"
        "<tr><td>Operating Income</td><td>310</td><td>395</td></tr>"
        "<tr><td>Net Income</td><td>242</td><td>312</td></tr></table>",
        "<table><tr><th>Line Item</th><th>FY2024</th><th>FY2025</th></tr>"
        "<tr><td>Total Revenue</td><td>2,150</td><td>2,410</td></tr>"
        "<tr><td>Operating Income</td><td>520</td><td>610</td></tr>"
        "<tr><td>Net Income</td><td>405</td><td>478</td></tr></table>",
        "<table><tr><th>Line Item</th><th>FY2024</th><th>FY2025</th></tr>"
        "<tr><td>Total Revenue</td><td>3,080</td><td>3,520</td></tr>"
        "<tr><td>Operating Income</td><td>740</td><td>865</td></tr>"
        "<tr><td>Net Income</td><td>590</td><td>688</td></tr></table>",
        "<table><tr><th>Line Item</th><th>FY2024</th><th>FY2025</th></tr>"
        "<tr><td>Total Revenue</td><td>4,120</td><td>4,690</td></tr>"
        "<tr><td>Operating Income</td><td>980</td><td>1,140</td></tr>"
        "<tr><td>Net Income</td><td>785</td><td>912</td></tr></table>",
    ]
    dummy_img = Image.new("RGB", (64, 64), color=(255, 255, 255))

    # Arm A: per-PDF `document_suffix_scope()` resets between every table PDF.
    eng_off = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_off)
    off_results: list[OCRResult] = []
    off_fwds = 0
    off_acc = 0
    for idx, html in enumerate(tables):
        with eng_off.document_suffix_scope():
            _set_page_target(eng_off, html)
            res = eng_off.ocr_image(
                dummy_img,
                page_index=idx,
                output_format="raw",
                table_mode="html",
                speculative="self",
                draft_k=4,
            )
            off_results.append(res)
            off_fwds += eng_off.lm.forward_calls
            off_acc += int(res.timings.accepted_draft_tokens)

    # Arm B: outer `structured_batch_suffix_scope` with inner per-PDF `document_suffix_scope()`!
    eng_on = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_on)
    on_results: list[OCRResult] = []
    on_fwds = 0
    on_acc = 0
    with eng_on.structured_batch_suffix_scope(tenant_id="tenant-fintabnet", max_slots=4) as pool:
        for idx, html in enumerate(tables):
            # Inner `document_suffix_scope()` MUST NOT wipe the outer keyed pool on exit!
            with eng_on.document_suffix_scope():
                _set_page_target(eng_on, html)
                res = eng_on.ocr_image(
                    dummy_img,
                    page_index=idx,
                    output_format="raw",
                    table_mode="html",
                    speculative="self",
                    draft_k=4,
                )
                on_results.append(res)
                on_fwds += eng_on.lm.forward_calls
                on_acc += int(res.timings.accepted_draft_tokens)
            assert len(pool) == 1

    for r_off, r_on in zip(off_results, on_results, strict=True):
        assert r_on.raw_text == r_off.raw_text
        assert r_on.text == r_off.text
    assert on_fwds < off_fwds
    assert on_acc > off_acc
    assert on_results[1].metadata["speculative_session_suffix"]["session_accepted_tokens"] > 0
    assert on_results[3].metadata["speculative_session_suffix"]["session_accepted_tokens"] > 0
    assert len(eng_on._batch_suffix_pool) == 0


# ---------------------------------------------------------------------------
# 3. Isolation guarantees: cross-tenant, cross-schema, B>=2, temperature, LRU, shed/close
# ---------------------------------------------------------------------------


def test_zero_cross_tenant_bleed_and_default_recue_isolation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tenant A exit leaves 0 residual trees; Tenant B starts completely cold; outside-scope resets."""
    tok = _SimpleOCRTokenizer()
    eng = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng)
    dummy_img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    schema = {
        "type": "object",
        "properties": {"account": {"type": "string"}, "balance": {"type": "string"}},
        "required": ["account", "balance"],
        "additionalProperties": False,
    }
    secret_doc = '{"account":"TENANT_A_SECRET_999","balance":"88888"}'

    # 1. Tenant A warms the tree.
    with eng.structured_batch_suffix_scope(tenant_id="tenant_A") as pool_a:
        _set_page_target(eng, secret_doc)
        _ = eng.ocr_image(dummy_img, schema=schema, output_format="raw", speculative="self", draft_k=4)
        assert len(pool_a) == 1
        tree_a = next(iter(pool_a.values()))
        assert tree_a.total_tokens_streamed > 0

    # Tenant A exit deterministically resets and wipes the pool.
    assert len(eng._batch_suffix_pool) == 0
    assert eng._batch_suffix_tenant_id is None
    assert tree_a.total_tokens_streamed == 0

    # 2. Tenant B starts immediately with identical schema -> 100% cold (0 session drafts!).
    with eng.structured_batch_suffix_scope(tenant_id="tenant_B"):
        _set_page_target(eng, secret_doc)
        res_b = eng.ocr_image(dummy_img, schema=schema, output_format="raw", speculative="self", draft_k=4)
        ss_b = res_b.metadata["speculative_session_suffix"]
        assert ss_b["session_draft_calls"] == 0
        assert ss_b["session_accepted_tokens"] == 0

    # 3. Default outside-scope `ocr_images(..., same_document=False)` stays 100% isolated.
    orig_ocr_image = eng.ocr_image

    def _wrapped(*args: Any, **kwargs: Any) -> OCRResult:
        _set_page_target(eng, secret_doc)
        return orig_ocr_image(*args, **kwargs)

    monkeypatch.setattr(eng, "ocr_image", _wrapped)
    outs_iso = eng.ocr_images(
        [dummy_img, dummy_img],
        schemas=[schema, schema],
        batch_size=1,
        output_format="raw",
        speculative="self",
        draft_k=4,
        same_document=False,
    )
    assert all("speculative_session_suffix" not in r.metadata for r in outs_iso)
    assert len(eng._batch_suffix_pool) == 0
    assert eng._active_document_suffix_tree() is None


def test_zero_cross_schema_bleed_b1_and_b2_mixed_waves_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed schemas inside one tenant route to disjoint trees with zero cross-schema pollution."""
    tok = _SimpleOCRTokenizer()
    eng = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng)
    dummy_img = Image.new("RGB", (64, 64), color=(255, 255, 255))

    schema_a = {
        "type": "object",
        "properties": {"shared_header": {"type": "string"}, "alpha_code": {"type": "string"}},
        "required": ["shared_header", "alpha_code"],
        "additionalProperties": False,
    }
    schema_b = {
        "type": "object",
        "properties": {"shared_header": {"type": "string"}, "beta_code": {"type": "string"}},
        "required": ["shared_header", "beta_code"],
        "additionalProperties": False,
    }
    doc_a1 = '{"shared_header":"ACME_CORP_HEADER","alpha_code":"A100"}'
    doc_b1 = '{"shared_header":"ACME_CORP_HEADER","beta_code":"B200"}'
    doc_a2 = '{"shared_header":"ACME_CORP_HEADER","alpha_code":"A101"}'

    # Part A: B=1 mixed schemas in single tenant scope.
    with eng.structured_batch_suffix_scope(tenant_id="tenant-mixed", max_slots=4) as pool:
        _set_page_target(eng, doc_a1)
        _ = eng.ocr_image(dummy_img, schema=schema_a, output_format="raw", speculative="self", draft_k=4)
        assert len(pool) == 1

        # Schema B shares `"shared_header":"ACME_CORP_HEADER"` tokens with Schema A, yet MUST start
        # completely cold with 0 session drafts from Schema A's tree!
        _set_page_target(eng, doc_b1)
        res_b1 = eng.ocr_image(dummy_img, schema=schema_b, output_format="raw", speculative="self", draft_k=4)
        assert res_b1.metadata["speculative_session_suffix"]["session_draft_calls"] == 0
        assert res_b1.metadata["speculative_session_suffix"]["session_accepted_tokens"] == 0
        assert len(pool) == 2

        # Second Schema A doc hits Schema A's tree cleanly!
        _set_page_target(eng, doc_a2)
        res_a2 = eng.ocr_image(dummy_img, schema=schema_a, output_format="raw", speculative="self", draft_k=4)
        assert res_a2.metadata["speculative_session_suffix"]["session_accepted_tokens"] > 0

        key_a = structured_suffix_cache_key(
            tenant_id="tenant-mixed", schema=schema_a, output_format="raw", table_mode="gfm", strict_markdown_grammar=False
        )
        key_b = structured_suffix_cache_key(
            tenant_id="tenant-mixed", schema=schema_b, output_format="raw", table_mode="gfm", strict_markdown_grammar=False
        )
        assert pool[key_a] is not pool[key_b]

        # Verify `beta` tokens are completely absent from Schema A's tree and `alpha` absent from B's tree!
        beta_probe = tok.encode('"beta', add_special_tokens=False)
        alpha_probe = tok.encode('"alpha', add_special_tokens=False)
        pool[key_a].begin_request(())
        pool[key_b].begin_request(())
        assert pool[key_a].draft_tree(alpha_probe, budget=5, linear_only=True, auto_sync=False).size > 1
        assert pool[key_a].draft_tree(beta_probe, budget=5, linear_only=True, auto_sync=False).size == 1
        assert pool[key_b].draft_tree(beta_probe, budget=5, linear_only=True, auto_sync=False).size > 1
        assert pool[key_b].draft_tree(alpha_probe, budget=5, linear_only=True, auto_sync=False).size == 1

    # Part B: `ocr_images(..., schemas=[schema_a, schema_b, schema_a, schema_b], batch_size=1)`
    # verifies BOTH per-schema drafting AND per-schema ingestion with zero cross-schema bleed!
    seq_targets = [
        '{"shared_header":"ACME_BATCH_HDR","alpha_code":"A10"}',
        '{"shared_header":"ACME_BATCH_HDR","beta_code":"B20"}',
        '{"shared_header":"ACME_BATCH_HDR","alpha_code":"A11"}',
        '{"shared_header":"ACME_BATCH_HDR","beta_code":"B21"}',
    ]
    orig_ocr_image = eng.ocr_image
    call_cursor = [0]

    def _seq_ocr_image(*args: Any, **kwargs: Any) -> OCRResult:
        _set_page_target(eng, seq_targets[call_cursor[0]])
        call_cursor[0] += 1
        return orig_ocr_image(*args, **kwargs)

    with monkeypatch.context() as mp_seq:
        mp_seq.setattr(eng, "ocr_image", _seq_ocr_image)
        with eng.structured_batch_suffix_scope(tenant_id="tenant-b1-ocr-images", max_slots=4) as pool_b1:
            b1_outs = eng.ocr_images(
                [dummy_img, dummy_img, dummy_img, dummy_img],
                schemas=[schema_a, schema_b, schema_a, schema_b],
                batch_size=1,
                output_format="raw",
                speculative="self",
                draft_k=4,
            )
            assert [r.raw_text for r in b1_outs] == seq_targets
            # Item 0 (schema_a #1) and Item 1 (schema_b #1) both start completely cold (0 cross-schema drafts!).
            assert b1_outs[0].metadata["speculative_session_suffix"]["session_draft_calls"] == 0
            assert b1_outs[1].metadata["speculative_session_suffix"]["session_draft_calls"] == 0
            assert b1_outs[1].metadata["speculative_session_suffix"]["session_accepted_tokens"] == 0
            # Item 2 (schema_a #2) and Item 3 (schema_b #2) both draft & accept from their own keyed trees!
            assert b1_outs[2].metadata["speculative_session_suffix"]["session_accepted_tokens"] > 0
            assert b1_outs[3].metadata["speculative_session_suffix"]["session_accepted_tokens"] > 0
            assert len(pool_b1) == 2
            k_b1_a = structured_suffix_cache_key(
                tenant_id="tenant-b1-ocr-images", schema=schema_a, output_format="raw", table_mode="gfm", strict_markdown_grammar=False
            )
            k_b1_b = structured_suffix_cache_key(
                tenant_id="tenant-b1-ocr-images", schema=schema_b, output_format="raw", table_mode="gfm", strict_markdown_grammar=False
            )
            pool_b1[k_b1_a].begin_request(())
            pool_b1[k_b1_b].begin_request(())
            # `"lph"` only occurs in `alpha_code`; `"bet"` only occurs in `beta_code` (neither in `shared_header`).
            lph_probe = tok.encode("lph", add_special_tokens=False)
            bet_probe = tok.encode("bet", add_special_tokens=False)
            assert pool_b1[k_b1_a].draft_tree(lph_probe, budget=5, linear_only=True, auto_sync=False).size > 1
            assert pool_b1[k_b1_a].draft_tree(bet_probe, budget=5, linear_only=True, auto_sync=False).size == 1
            assert pool_b1[k_b1_b].draft_tree(bet_probe, budget=5, linear_only=True, auto_sync=False).size > 1
            assert pool_b1[k_b1_b].draft_tree(lph_probe, budget=5, linear_only=True, auto_sync=False).size == 1
    assert len(eng._batch_suffix_pool) == 0

    # Part C: B >= 2 waves — non-PLD waves (`schema` / `strict_markdown_grammar=True`) allocate 0 unused trees,
    # while unconstrained HTML table waves pass active per-item `_DocumentSessionPLDDrafter` and reuse across waves!
    a_toks = tok.encode('{"shared_header":"BATCH_A_ONLY","alpha_code":"AAA"}', add_special_tokens=False)
    b_toks = tok.encode('{"shared_header":"BATCH_B_ONLY","beta_code":"BBB"}', add_special_tokens=False)
    html_toks = tok.encode("<table><tr><td>Revenue</td><td>100</td></tr></table>", add_special_tokens=False)
    observed_drafters: list[Any] = []

    def _fake_batched_mm(**kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
        drafters = kwargs.get("drafters")
        observed_drafters.append(drafters)
        grammars = kwargs.get("grammars")
        n = len(kwargs["images_per_item"])
        outs = []
        for idx in range(n):
            if grammars and grammars[idx] is not None:
                gids = a_toks if idx % 2 == 0 else b_toks
            else:
                gids = html_toks
                if drafters and isinstance(drafters[idx], _DocumentSessionPLDDrafter):
                    # Exercise the real drafter against the wave's keyed tree!
                    _ = drafters[idx].draft(html_toks[:5], mode="self", max_k=4)
            outs.append(
                SimpleNamespace(
                    generated_ids=list(gids),
                    hit_eos=True,
                    hit_max_tokens=False,
                    evicted_loop=None,
                    finish_reason="stop",
                    vit_ms=1.0,
                    prefill_ms=1.0,
                    decode_ms=1.0,
                    prompt_tokens=10,
                    image_grids=[(1, 4, 4)],
                    dropped_visual_tokens=0,
                    drafted_tokens=0,
                    accepted_draft_tokens=0,
                    verify_passes=0,
                    telemetry=None,
                )
            )
        return outs, {"waves": 1}

    monkeypatch.setattr("fast_ocr.ovis_engine.batched_multimodal_generate", _fake_batched_mm)

    with eng.structured_batch_suffix_scope(tenant_id="tenant-b2", max_slots=4) as pool_b2:
        # 1. B=2 JSON-schema wave (`use_batch_pld=False`): `drafters=None` and ZERO unused tree allocation/ingestion!
        res_schema_b2 = eng.ocr_images(
            [dummy_img, dummy_img],
            schemas=[schema_a, schema_b],
            batch_size=2,
            output_format="raw",
            ff_splice=True,
        )
        assert observed_drafters[-1] is None
        assert len(pool_b2) == 0
        assert all("speculative_session_suffix" not in r.metadata for r in res_schema_b2)

        # 2. B=2 `strict_markdown_grammar=True` wave (`use_batch_pld=False`): `drafters=None` and ZERO unused trees!
        res_strict_b2 = eng.ocr_images(
            [dummy_img, dummy_img],
            batch_size=2,
            output_format="raw",
            strict_markdown_grammar=True,
            speculative="self",
        )
        assert observed_drafters[-1] is None
        assert len(pool_b2) == 0
        assert all("speculative_session_suffix" not in r.metadata for r in res_strict_b2)

        # 3. B=2 unconstrained HTML table waves (`use_batch_pld=True`): active per-item drafters + cross-wave reuse!
        _ = eng.ocr_images(
            [dummy_img, dummy_img],
            batch_size=2,
            output_format="raw",
            table_mode="html",
            speculative="self",
        )
        assert isinstance(observed_drafters[-1], list) and len(observed_drafters[-1]) == 2
        assert all(isinstance(d, _DocumentSessionPLDDrafter) for d in observed_drafters[-1])
        assert len(pool_b2) == 1
        wave2_res = eng.ocr_images(
            [dummy_img, dummy_img],
            batch_size=2,
            output_format="raw",
            table_mode="html",
            speculative="self",
        )
        assert isinstance(observed_drafters[-1], list) and len(observed_drafters[-1]) == 2
        assert all(isinstance(d, _DocumentSessionPLDDrafter) for d in observed_drafters[-1])
        assert wave2_res[0].metadata["speculative_session_suffix"]["scope"] == "structured_batch"
        assert wave2_res[0].metadata["speculative_session_suffix"]["session_draft_calls"] >= 1
    assert len(eng._batch_suffix_pool) == 0


def test_temperature_nonzero_fail_closed_without_mutating_pool_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`temperature > 0.0` disables suffix drafting & ingestion without corrupting/clearing existing keys."""
    tok = _SimpleOCRTokenizer()
    eng = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng)
    dummy_img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    schema_a = {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}
    schema_b = {"type": "object", "properties": {"m": {"type": "string"}}, "required": ["m"]}

    with eng.structured_batch_suffix_scope(tenant_id="tenant-temp", max_slots=4) as pool:
        _set_page_target(eng, '{"k":"warm_greedy_value"}')
        res_warm = eng.ocr_image(
            dummy_img, schema=schema_a, output_format="raw", speculative="self", temperature=0.0
        )
        assert res_warm.metadata["speculative_session_suffix"]["active"] is True
        assert len(pool) == 1
        tree_a = next(iter(pool.values()))
        streamed_before = tree_a.total_tokens_streamed
        assert streamed_before > 0

        # Sampling call on same schema (`temperature=0.7`): no drafting, no ingestion, pool untouched!
        _set_page_target(eng, '{"k":"sampled_temp_value"}')
        res_temp_same = eng.ocr_image(
            dummy_img, schema=schema_a, output_format="raw", speculative="self", temperature=0.7
        )
        assert "speculative_session_suffix" not in res_temp_same.metadata
        assert tree_a.total_tokens_streamed == streamed_before

        # Sampling call on brand-new schema (`temperature=0.5`): does NOT allocate a slot or evict!
        _set_page_target(eng, '{"m":"other_sampled_value"}')
        res_temp_other = eng.ocr_image(
            dummy_img, schema=schema_b, output_format="raw", speculative="self", temperature=0.5
        )
        assert "speculative_session_suffix" not in res_temp_other.metadata
        assert len(pool) == 1
        assert tree_a.total_tokens_streamed == streamed_before

        # Subsequent greedy call still reuses the untouched warmed tree!
        _set_page_target(eng, '{"k":"warm_greedy_value"}')
        res_after = eng.ocr_image(
            dummy_img, schema=schema_a, output_format="raw", speculative="self", temperature=0.0
        )
        assert res_after.metadata["speculative_session_suffix"]["session_accepted_tokens"] > 0

        # B >= 2 batched sampling (`temperature=0.7`) also disables suffix drafting/ingestion & leaves pool untouched!
        streamed_before_b2 = tree_a.total_tokens_streamed

        def _fake_temp_b2(**kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
            assert kwargs.get("drafters") is None
            return [
                SimpleNamespace(
                    generated_ids=tok.encode('{"k":"b2_sampled_0"}', add_special_tokens=False),
                    hit_eos=True, hit_max_tokens=False, evicted_loop=None, finish_reason="stop",
                    vit_ms=1.0, prefill_ms=1.0, decode_ms=1.0, prompt_tokens=8,
                    image_grids=[(1, 4, 4)], dropped_visual_tokens=0,
                    drafted_tokens=0, accepted_draft_tokens=0, verify_passes=0, telemetry=None,
                ),
                SimpleNamespace(
                    generated_ids=tok.encode('{"m":"b2_sampled_1"}', add_special_tokens=False),
                    hit_eos=True, hit_max_tokens=False, evicted_loop=None, finish_reason="stop",
                    vit_ms=1.0, prefill_ms=1.0, decode_ms=1.0, prompt_tokens=8,
                    image_grids=[(1, 4, 4)], dropped_visual_tokens=0,
                    drafted_tokens=0, accepted_draft_tokens=0, verify_passes=0, telemetry=None,
                ),
            ], {"waves": 1}

        monkeypatch.setattr("fast_ocr.ovis_engine.batched_multimodal_generate", _fake_temp_b2)
        res_b2_temp = eng.ocr_images(
            [dummy_img, dummy_img],
            schemas=[schema_a, schema_b],
            batch_size=2,
            output_format="raw",
            temperature=0.7,
            ff_splice=True,
        )
        assert all("speculative_session_suffix" not in r.metadata for r in res_b2_temp)
        assert len(pool) == 1
        assert tree_a.total_tokens_streamed == streamed_before_b2

    # Explicit `structured_batch_suffix_scope` works even on default `cross_page_suffix=False` engines,
    # while outside the scope `cross_page_suffix=False` allocates 0 per-PDF trees (strict tenant fail-closed still holds).
    eng_default_off = _build_stub_engine(tok, cross_page_suffix=False, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_default_off)
    assert eng_default_off.begin_document(reset=True) is None
    with eng_default_off.structured_batch_suffix_scope(tenant_id="tenant-default-off") as pool_default_off:
        _set_page_target(eng_default_off, '{"k":"enabled_value"}')
        res_scope = eng_default_off.ocr_image(
            dummy_img, schema=schema_a, output_format="raw", speculative="self", temperature=0.0
        )
        assert res_scope.metadata["speculative_session_suffix"]["scope"] == "structured_batch"
        assert len(pool_default_off) == 1
        with pytest.raises(ValueError, match="Cannot nest"):
            with eng_default_off.structured_batch_suffix_scope(tenant_id="tenant-other"):
                pass
    # After exiting the scope, `cross_page_suffix=False` keeps per-PDF trees disabled.
    assert eng_default_off._active_document_suffix_tree() is None


def test_bounded_memory_lru_eviction_and_shed_close_exception_cleanup_cpu() -> None:
    """Pool enforces <= 4 MiB/tree, <= 16 MiB total, LRU eviction with reset_session, and clean teardown."""
    tok = _SimpleOCRTokenizer()
    eng = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)

    # 1. 10 distinct schemas under `max_slots=4` -> strictly <= 4 live slots & <= 16 MiB total.
    evicted_refs: list[SessionSuffixTree] = []
    with eng.structured_batch_suffix_scope(tenant_id="tenant-lru", max_slots=4) as pool:
        for i in range(10):
            schema_i = {"type": "object", "properties": {f"field_{i}": {"type": "string"}}}
            tree_i, _ = eng._resolve_suffix_tree_for_item(
                schema=schema_i,
                output_format="raw",
                table_mode="hybrid",
                strict_markdown_grammar=False,
                temperature=0.0,
            )
            assert tree_i is not None
            eng._ingest_suffix_tokens_into(tree_i, [20 + i, 21 + i, 22 + i, 23 + i, 24 + i])
            evicted_refs.append(tree_i)
            assert len(pool) <= 4
            assert all(t.memory_bytes() <= _DEFAULT_PDF_SUFFIX_MAX_BYTES for t in pool.values())
            assert sum(t.memory_bytes() for t in pool.values()) <= 4 * _DEFAULT_PDF_SUFFIX_MAX_BYTES
            assert sum(t.memory_bytes() for t in pool.values()) <= _DEFAULT_BATCH_SUFFIX_MAX_BYTES_TOTAL

        # First 6 trees were LRU-evicted and explicitly reset!
        for old_tree in evicted_refs[:6]:
            assert old_tree.total_tokens_streamed == 0
        for live_tree in evicted_refs[6:]:
            assert live_tree.total_tokens_streamed > 0

    # 2. Explicit LRU promotion check (`max_slots=2`): touch S0 so S1 becomes LRU and gets evicted on S2.
    with eng.structured_batch_suffix_scope(tenant_id="tenant-lru-order", max_slots=2) as pool2:
        s0 = {"type": "object", "properties": {"s0": {"type": "string"}}}
        s1 = {"type": "object", "properties": {"s1": {"type": "string"}}}
        s2 = {"type": "object", "properties": {"s2": {"type": "string"}}}
        t0, k0 = eng._resolve_suffix_tree_for_item(
            schema=s0, output_format="raw", table_mode="gfm", strict_markdown_grammar=False, temperature=0.0
        )
        t1, k1 = eng._resolve_suffix_tree_for_item(
            schema=s1, output_format="raw", table_mode="gfm", strict_markdown_grammar=False, temperature=0.0
        )
        assert t0 is not None and t1 is not None and k0 is not None and k1 is not None
        eng._ingest_suffix_tokens_into(t0, [30, 31, 32, 33])
        eng._ingest_suffix_tokens_into(t1, [40, 41, 42, 43])
        # Touch s0 -> promotes k0 to MRU, making k1 LRU!
        t0_again, _ = eng._resolve_suffix_tree_for_item(
            schema=s0, output_format="raw", table_mode="gfm", strict_markdown_grammar=False, temperature=0.0
        )
        assert t0_again is t0
        # Insert s2 -> must evict & reset t1, keeping t0 intact!
        t2, k2 = eng._resolve_suffix_tree_for_item(
            schema=s2, output_format="raw", table_mode="gfm", strict_markdown_grammar=False, temperature=0.0
        )
        assert t2 is not None and k2 is not None
        assert list(pool2.keys()) == [k0, k2]
        assert t1.total_tokens_streamed == 0
        assert t0.total_tokens_streamed > 0

    # 3. `max_slots=8` still obeys <= 16 MiB total hard cap across 10 schemas!
    with eng.structured_batch_suffix_scope(tenant_id="tenant-max8", max_slots=8) as pool8:
        for i in range(10):
            t_i, _ = eng._resolve_suffix_tree_for_item(
                schema={"id": i}, output_format="raw", table_mode="hybrid", strict_markdown_grammar=False, temperature=0.0
            )
            assert t_i is not None
            assert t_i.memory_bytes() <= _DEFAULT_PDF_SUFFIX_MAX_BYTES
        assert len(pool8) == 8
        assert sum(t.memory_bytes() for t in pool8.values()) <= _DEFAULT_BATCH_SUFFIX_MAX_BYTES_TOTAL

    # 4. `_on_memory_shed()` wipes all pooled trees while keeping active scope tenant guard intact.
    with eng.structured_batch_suffix_scope(tenant_id="tenant-shed", max_slots=4) as pool_s:
        ts, _ = eng._resolve_suffix_tree_for_item(
            schema={"a": 1}, output_format="raw", table_mode="gfm", strict_markdown_grammar=False, temperature=0.0
        )
        assert ts is not None
        eng._ingest_suffix_tokens_into(ts, [50, 51, 52, 53])
        assert len(pool_s) == 1
        eng._on_memory_shed()
        assert len(pool_s) == 0
        assert ts.total_tokens_streamed == 0
        with pytest.raises(ValueError, match="Cannot nest"):
            with eng.structured_batch_suffix_scope(tenant_id="tenant-other"):
                pass

    # 5. `close()` wipes pool and resets scope cleanly.
    with eng.structured_batch_suffix_scope(tenant_id="tenant-close", max_slots=4) as pool_c:
        tc, _ = eng._resolve_suffix_tree_for_item(
            schema={"c": 1}, output_format="raw", table_mode="gfm", strict_markdown_grammar=False, temperature=0.0
        )
        assert tc is not None
        eng._ingest_suffix_tokens_into(tc, [60, 61, 62, 63])
        eng.close()
        assert len(pool_c) == 0
        assert tc.total_tokens_streamed == 0
        assert eng._batch_suffix_tenant_id is None

    # 6. Exception inside scope cleans up 100% deterministically.
    caught_tree: SessionSuffixTree | None = None
    with pytest.raises(RuntimeError, match="abort-batch"):
        with eng.structured_batch_suffix_scope(tenant_id="tenant-exc", max_slots=4):
            caught_tree, _ = eng._resolve_suffix_tree_for_item(
                schema={"e": 1}, output_format="raw", table_mode="gfm", strict_markdown_grammar=False, temperature=0.0
            )
            assert caught_tree is not None
            eng._ingest_suffix_tokens_into(caught_tree, [70, 71, 72, 73])
            raise RuntimeError("abort-batch")
    assert caught_tree is not None and caught_tree.total_tokens_streamed == 0
    assert len(eng._batch_suffix_pool) == 0
    assert eng._batch_suffix_tenant_id is None
    assert eng._batch_suffix_depth == 0


# ---------------------------------------------------------------------------
# 4. FastOCR lazy scope + CLI --reuse-batch-suffix + batch ordering helper
# ---------------------------------------------------------------------------


def test_fastocr_batch_scope_lazy_attach_and_multidoc_pdf_preservation_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`FastOCR.structured_batch_suffix_scope` never eagerly loads VLM and preserves pool across PDFs."""
    dummy_pdf = tmp_path / "invoice.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n")
    img = Image.new("RGB", (64, 64), color=(255, 255, 255))

    # 1. Native-only PDF inside `structured_batch_suffix_scope` -> zero VLM instantiation!
    pipe_native = FastOCR(backend="auto", cross_page_suffix=True, strip_headers_footers=False)
    monkeypatch.setattr(
        pipe_mod,
        "extract_native_pdf_text",
        lambda *a, **kw: [
            RenderedPDFPage(
                page_index=0,
                image=None,
                native_text="Clean born-digital invoice paragraph with sufficient characters for Tier-0 bypass.",
                native_char_count=82,
                native_body_char_count=82,
                native_control_char_count=0,
                native_garbled_ratio=0.0,
                width_pt=612.0,
                height_pt=792.0,
                image_count=0,
                path_count=0,
            )
        ],
    )
    with pipe_native.structured_batch_suffix_scope(tenant_id="tenant-native"):
        out_nat = pipe_native.ocr_pdf(dummy_pdf)
        assert len(out_nat) == 1
        assert pipe_native._ovis is None
    assert pipe_native._ovis is None

    # 2. Multi-PDF batch with injected spy Ovis -> NO `begin_document`/`reset` wipe between PDFs!
    events: list[str] = []

    class _SpyBatchOvis:
        def __init__(self) -> None:
            self.active_tenant: str | None = None

        @contextmanager
        def structured_batch_suffix_scope(self, *, tenant_id: str, max_slots: int = 4) -> Iterator[None]:
            events.append(f"batch_enter:{tenant_id}:{max_slots}")
            self.active_tenant = tenant_id
            try:
                yield
            finally:
                events.append(f"batch_exit:{tenant_id}")
                self.active_tenant = None

        def begin_document(self, *, reset: bool = True) -> None:
            events.append(f"doc_begin:{reset}")

        def reset_document_suffix_tree(self) -> None:
            events.append("doc_reset")

        def ocr_images(self, sources: Sequence[Any], **kwargs: Any) -> list[OCRResult]:
            events.append(f"ocr_images:tenant={self.active_tenant}:n={len(sources)}")
            idxs = kwargs.get("page_indices") or list(range(len(sources)))
            return [
                OCRResult(text=f"p{i}", raw_text=f"p{i}", backend_used="ovis:spy", page_index=int(i))
                for i in idxs
            ]

    monkeypatch.setattr(
        pipe_mod,
        "render_pdf_pages",
        lambda *a, **kw: [
            RenderedPDFPage(
                page_index=0, image=img, width_pt=612.0, height_pt=792.0,
                native_text="", native_char_count=0, native_garbled_ratio=0.0,
            ),
            RenderedPDFPage(
                page_index=1, image=img, width_pt=612.0, height_pt=792.0,
                native_text="", native_char_count=0, native_garbled_ratio=0.0,
            ),
        ],
    )

    spy = _SpyBatchOvis()
    pipe = FastOCR(backend="ovis", ovis_engine=spy, cross_page_suffix=True, strip_headers_footers=False)
    with pipe.structured_batch_suffix_scope(tenant_id="tenant-pdfs", max_slots=3):
        # Nested mismatched tenant fails closed!
        with pytest.raises(ValueError, match="Cannot nest"):
            with pipe.structured_batch_suffix_scope(tenant_id="tenant-other"):
                pass
        # Re-entrant identical tenant succeeds without tearing down inner scope.
        with pipe.structured_batch_suffix_scope(tenant_id="tenant-pdfs", max_slots=3):
            _ = pipe.ocr_pdf(dummy_pdf, use_native_text=False)
        _ = pipe.ocr_pdf(dummy_pdf, use_native_text=False)

    assert events == [
        "batch_enter:tenant-pdfs:3",
        "ocr_images:tenant=tenant-pdfs:n=2",
        "ocr_images:tenant=tenant-pdfs:n=2",
        "batch_exit:tenant-pdfs",
    ]
    assert spy.active_tenant is None

    # 3. Lazy instantiation of `_ovis` INSIDE an open `structured_batch_suffix_scope` attaches automatically!
    lazy_events: list[str] = []

    class _LazySpyOvis(_SpyBatchOvis):
        def __init__(self, **_kwargs: Any) -> None:
            super().__init__()
            lazy_events.append("constructed")

        @contextmanager
        def structured_batch_suffix_scope(self, *, tenant_id: str, max_slots: int = 4) -> Iterator[None]:
            lazy_events.append(f"lazy_enter:{tenant_id}:{max_slots}")
            self.active_tenant = tenant_id
            try:
                yield
            finally:
                lazy_events.append(f"lazy_exit:{tenant_id}")
                self.active_tenant = None

    import fast_ocr.ovis_engine as ovis_mod

    monkeypatch.setattr(ovis_mod, "FastOvisOCREngine", _LazySpyOvis)
    pipe_lazy = AutoOCRPipeline(backend="ovis", cross_page_suffix=True, strip_headers_footers=False)
    with pipe_lazy.structured_batch_suffix_scope(tenant_id="tenant-lazy", max_slots=2):
        assert pipe_lazy._ovis is None  # Still lazy on enter!
        _ = pipe_lazy.ocr_pdf(dummy_pdf, use_native_text=False)
        assert pipe_lazy._ovis is not None
        assert pipe_lazy._ovis.active_tenant == "tenant-lazy"
    assert lazy_events == ["constructed", "lazy_enter:tenant-lazy:2", "lazy_exit:tenant-lazy"]

    # 4. P1-1 regression: `_release_ovis_engine()` and `close()` mid-scope MUST immediately release
    #    strong references to dropped Ovis engines (GC-eligible before outer scope exit) while allowing
    #    lazily recreated engines to attach cleanly to the still-open scope!
    gc_events: list[str] = []

    class _GCSpyOvis(_SpyBatchOvis):
        _seq = 0

        def __init__(self, **_kwargs: Any) -> None:
            super().__init__()
            type(self)._seq += 1
            self.tag = f"ovis{type(self)._seq}"
            gc_events.append(f"init:{self.tag}")

        @contextmanager
        def structured_batch_suffix_scope(self, *, tenant_id: str, max_slots: int = 4) -> Iterator[None]:
            del max_slots
            gc_events.append(f"enter:{self.tag}:{tenant_id}")
            self.active_tenant = tenant_id
            try:
                yield
            finally:
                gc_events.append(f"exit:{self.tag}:{tenant_id}")
                self.active_tenant = None

        def close(self) -> None:
            gc_events.append(f"close:{self.tag}")

    monkeypatch.setattr(ovis_mod, "FastOvisOCREngine", _GCSpyOvis)
    initial_ovis = _GCSpyOvis()
    ref1 = weakref.ref(initial_ovis)
    pipe_gc = FastOCR(backend="ovis", ovis_engine=initial_ovis, cross_page_suffix=True, strip_headers_footers=False)
    del initial_ovis
    with pipe_gc.structured_batch_suffix_scope(tenant_id="tenant-gc", max_slots=2):
        # `_release_ovis_engine()` mid-scope (e.g. before Qwen4-35B handoff) frees `ovis1` immediately!
        pipe_gc._release_ovis_engine()
        gc.collect()
        assert ref1() is None, "Strong ref leak: ovis1 was not GC-collected after _release_ovis_engine() mid-scope"
        assert "exit:ovis1:tenant-gc" in gc_events and "close:ovis1" in gc_events

        # Lazily recreate `ovis2` inside the still-open scope -> attaches cleanly, then `close()` frees it immediately!
        _ = pipe_gc.ocr_pdf(dummy_pdf, use_native_text=False)
        assert pipe_gc._ovis is not None and pipe_gc._ovis.active_tenant == "tenant-gc"
        ref2 = weakref.ref(pipe_gc._ovis)
        pipe_gc.close()
        gc.collect()
        assert ref2() is None, "Strong ref leak: ovis2 was not GC-collected after close() mid-scope"
        assert "exit:ovis2:tenant-gc" in gc_events and "close:ovis2" in gc_events

        # Lazily recreate `ovis3` -> attaches to fresh ExitStack and exits cleanly when outer scope ends!
        _ = pipe_gc.ocr_pdf(dummy_pdf, use_native_text=False)
        assert pipe_gc._ovis is not None and pipe_gc._ovis.active_tenant == "tenant-gc"
        ref3 = weakref.ref(pipe_gc._ovis)

    assert "exit:ovis3:tenant-gc" in gc_events
    assert pipe_gc._ovis is not None and pipe_gc._ovis.active_tenant is None
    pipe_gc.close()
    gc.collect()
    assert ref3() is None


def test_cli_reuse_batch_suffix_mixed_images_and_pdfs_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLI `--reuse-batch-suffix` wraps mixed images+PDFs in one isolated scope, preserves exact order, and respects `--no-cross-page-suffix`."""
    parser = cli_mod.build_parser()
    assert parser.parse_args(["run", "a.png"]).reuse_batch_suffix is False
    assert parser.parse_args(["run", "a.png", "--reuse-batch-suffix"]).reuse_batch_suffix is True

    img1 = tmp_path / "01_receipt.png"
    pdf1 = tmp_path / "02_packet.pdf"
    img2 = tmp_path / "03_receipt.png"
    pdf2 = tmp_path / "04_packet.pdf"
    img3 = tmp_path / "05_receipt.png"
    for p in (img1, img2, img3):
        Image.new("RGB", (32, 32), (255, 255, 255)).save(p)
    for p in (pdf1, pdf2):
        p.write_bytes(b"%PDF-1.4\n")

    class _SpyCLIOCR:
        def __init__(self, *, cross_page_suffix: bool = True) -> None:
            self.cross_page_suffix = cross_page_suffix
            self.active_tenant: str | None = None
            self.tenants_seen: list[str] = []
            self.call_log: list[str] = []

        @contextmanager
        def structured_batch_suffix_scope(self, *, tenant_id: str, max_slots: int = 4) -> Iterator[None]:
            del max_slots
            self.active_tenant = tenant_id
            self.tenants_seen.append(tenant_id)
            self.call_log.append(f"enter:{tenant_id}")
            try:
                yield
            finally:
                self.call_log.append(f"exit:{tenant_id}")
                self.active_tenant = None

        def ocr_images(self, sources: Sequence[Path], **kwargs: Any) -> list[OCRResult]:
            del kwargs
            names = [p.name for p in sources]
            self.call_log.append(f"images:{names}:scoped={self.active_tenant is not None}")
            return [
                OCRResult(text=f"img:{p.name}", raw_text=f"img:{p.name}", backend_used="ovis:spy", page_index=0)
                for p in sources
            ]

        def ocr_pdf(self, pdf_path: Path, **kwargs: Any) -> list[OCRResult]:
            del kwargs
            self.call_log.append(f"pdf:{pdf_path.name}:scoped={self.active_tenant is not None}")
            return [
                OCRResult(
                    text=f"pdf:{pdf_path.name}:p{i}",
                    raw_text=f"pdf:{pdf_path.name}:p{i}",
                    backend_used="ovis:spy",
                    page_index=i,
                )
                for i in range(2)
            ]

        def __enter__(self) -> _SpyCLIOCR:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    mixed_paths = [img1, pdf1, img2, pdf2, img3]

    # 1. `_run_inputs(..., reuse_batch_suffix=True)` wraps ALL images & PDFs in ONE scope and preserves exact order!
    spy_on = _SpyCLIOCR(cross_page_suffix=True)
    recs = cli_mod._run_inputs(spy_on, mixed_paths, dpi=150, triage_dpi=None, batch_size=4, reuse_batch_suffix=True)  # type: ignore[arg-type]
    assert [(p.name, r.text) for p, r in recs] == [
        ("01_receipt.png", "img:01_receipt.png"),
        ("02_packet.pdf", "pdf:02_packet.pdf:p0"),
        ("02_packet.pdf", "pdf:02_packet.pdf:p1"),
        ("03_receipt.png", "img:03_receipt.png"),
        ("04_packet.pdf", "pdf:04_packet.pdf:p0"),
        ("04_packet.pdf", "pdf:04_packet.pdf:p1"),
        ("05_receipt.png", "img:05_receipt.png"),
    ]
    assert len(spy_on.tenants_seen) == 1
    assert spy_on.tenants_seen[0].startswith("cli-run-")
    assert spy_on.active_tenant is None
    assert spy_on.call_log[0].startswith("enter:cli-run-")
    assert spy_on.call_log[-1].startswith("exit:cli-run-")
    assert all(":scoped=True" in entry for entry in spy_on.call_log[1:-1])

    # Second CLI invocation gets a fresh isolated `tenant_id`.
    _ = cli_mod._run_inputs(spy_on, [img1], dpi=150, triage_dpi=None, batch_size=4, reuse_batch_suffix=True)  # type: ignore[arg-type]
    assert len(spy_on.tenants_seen) == 2
    assert spy_on.tenants_seen[0] != spy_on.tenants_seen[1]

    # 2. `reuse_batch_suffix=True` works independently of per-PDF `cross_page_suffix=False` (decoupled opt-in).
    spy_off = _SpyCLIOCR(cross_page_suffix=False)
    _ = cli_mod._run_inputs(spy_off, mixed_paths, dpi=150, triage_dpi=None, batch_size=4, reuse_batch_suffix=True)  # type: ignore[arg-type]
    assert len(spy_off.tenants_seen) == 1
    assert all(":scoped=True" in entry for entry in spy_off.call_log[1:-1])

    # 3. End-to-end `cli.main(["run", ..., "--reuse-batch-suffix"])` works with default `cross_page_suffix=False`,
    #    stays truthful under `--show-settings`, and honors `--reuse-batch-suffix` even with scenario `--no-cross-page-suffix`.
    created_spies: list[_SpyCLIOCR] = []

    def _fake_build_ocr(args: Any, *, backend_override: str | None = None) -> _SpyCLIOCR:
        del backend_override
        sp = _SpyCLIOCR(cross_page_suffix=not bool(getattr(args, "no_cross_page_suffix", True)))
        created_spies.append(sp)
        return sp

    monkeypatch.setattr(cli_mod, "_build_ocr_from_args", _fake_build_ocr)
    out_json = tmp_path / "out.json"
    rc1 = cli_mod.main(["run", str(img1), str(pdf1), "--reuse-batch-suffix", "--out", str(out_json)])
    assert rc1 == 0
    assert created_spies[-1].cross_page_suffix is False
    assert len(created_spies[-1].tenants_seen) == 1

    # Explicit `--no-cross-page-suffix` keeps per-PDF cross-page suffix False while `--reuse-batch-suffix` stays active.
    rc2 = cli_mod.main(
        ["run", str(img1), str(pdf1), "--reuse-batch-suffix", "--no-cross-page-suffix", "--out", str(out_json)]
    )
    assert rc2 == 0
    assert created_spies[-1].cross_page_suffix is False
    assert len(created_spies[-1].tenants_seen) == 1

    # Omitting `--reuse-batch-suffix` opens 0 batch suffix scopes.
    rc3 = cli_mod.main(["run", str(img1), str(pdf1), "--out", str(out_json)])
    assert rc3 == 0
    assert created_spies[-1].cross_page_suffix is False
    assert created_spies[-1].tenants_seen == []


def test_order_batch_by_structured_suffix_key_stability_and_inverse_roundtrip_cpu() -> None:
    """`order_batch_by_structured_suffix_key` stably groups canonical keys with exact inverse round-trip."""
    s_a1 = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "number"}}}
    s_a2 = '{"properties":{"b":{"type":"number"},"a":{"type":"string"}},"type":"object"}'
    s_b = {"type": "object", "properties": {"x": {"type": "integer"}}}
    s_c = {"type": "object", "properties": {"y": {"type": "boolean"}}}

    schemas = [s_b, s_a1, None, s_b, s_a2, s_c, None, s_a1]
    table_modes = ["html", "gfm", "html", "html", "gfm", "gfm", "gfm", "gfm"]
    items = [f"doc_{i}" for i in range(len(schemas))]

    order, inverse = order_batch_by_structured_suffix_key(
        tenant_id="tenant-sort",
        schemas=schemas,
        output_formats="raw",
        table_modes=table_modes,
        strict_markdown_grammars=False,
    )

    # Exact first-appearance contiguous buckets & relative stability within every bucket:
    #   bucket (s_b, html): [0, 3]
    #   bucket (s_a, gfm):  [1, 4, 7]  (s_a1 dict and s_a2 reordered JSON str share one bucket!)
    #   bucket (None, html): [2]
    #   bucket (s_c, gfm):  [5]
    #   bucket (None, gfm): [6]        (distinct table_mode from idx 2!)
    assert order == [0, 3, 1, 4, 7, 2, 5, 6]
    assert [order[pos] for pos in inverse] == list(range(len(items)))
    assert [inverse[idx] for idx in order] == list(range(len(items)))

    grouped_inputs = [items[idx] for idx in order]
    grouped_outputs = [f"OUT:{val}" for val in grouped_inputs]
    restored = [grouped_outputs[pos] for pos in inverse]
    assert restored == [f"OUT:doc_{i}" for i in range(len(items))]

    # Already-grouped input preserves exact identity permutation.
    id_order, id_inv = order_batch_by_structured_suffix_key(
        tenant_id="tenant-sort", schemas=[s_a1, s_a2, s_b, s_b, None]
    )
    assert id_order == [0, 1, 2, 3, 4]
    assert id_inv == [0, 1, 2, 3, 4]

    # Empty batch returns `([], [])` while still validating `tenant_id`.
    assert order_batch_by_structured_suffix_key(tenant_id="tenant-sort", schemas=[]) == ([], [])
    with pytest.raises(ValueError, match="tenant_id"):
        order_batch_by_structured_suffix_key(tenant_id=" ", schemas=[])

    # Misuse guards fail closed.
    with pytest.raises(TypeError, match="Sequence"):
        order_batch_by_structured_suffix_key(tenant_id="tenant-sort", schemas=s_a1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Mismatched"):
        order_batch_by_structured_suffix_key(
            tenant_id="tenant-sort", schemas=[s_a1, s_b], table_modes=["html"]
        )
    with pytest.raises(ValueError, match="Provide at least one sequence"):
        order_batch_by_structured_suffix_key(tenant_id="tenant-sort")
    for bad_strict_scalar in ("false", 1, None):
        with pytest.raises(TypeError, match="strict_markdown_grammars"):
            order_batch_by_structured_suffix_key(
                tenant_id="tenant-sort",
                schemas=[s_a1, s_b],
                strict_markdown_grammars=bad_strict_scalar,  # type: ignore[arg-type]
            )
    for bad_strict_elem in ("false", "0", 1, None):
        with pytest.raises(ValueError, match="strict_markdown_grammar"):
            order_batch_by_structured_suffix_key(
                tenant_id="tenant-sort",
                schemas=[s_a1, s_b],
                strict_markdown_grammars=[False, bad_strict_elem],  # type: ignore[list-item]
            )


def test_cli_reuse_batch_suffix_auto_groups_over_4_schemas_avoids_lru_thrash_and_restores_order_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Interleaved >4-schema CLI batch auto-groups contiguously under `--reuse-batch-suffix`, avoids 4-slot LRU thrash, and restores exact input order."""
    tok = _SimpleOCRTokenizer()

    # 6 distinct schemas (> 4-slot LRU pool cap!) interleaved as [S0..S5, S0..S5].
    # Schema 0 repeats as a reordered JSON string on its second occurrence to test canonical key grouping!
    schemas_base: list[dict[str, Any]] = [
        {
            "type": "object",
            "properties": {
                f"schema{s}_header": {"type": "string"},
                f"schema{s}_vendor": {"type": "string"},
                f"schema{s}_amount": {"type": "string"},
            },
            "required": [f"schema{s}_header", f"schema{s}_vendor", f"schema{s}_amount"],
            "additionalProperties": False,
        }
        for s in range(6)
    ]
    paths: list[Path] = []
    schemas_interleaved: list[Any] = []
    target_by_name: dict[str, str] = {}
    for rep in range(2):
        for s in range(6):
            idx = rep * 6 + s
            p = tmp_path / f"{idx:02d}_s{s}_r{rep}.png"
            Image.new("RGB", (48, 48), (255, 255, 255)).save(p)
            paths.append(p)
            if rep == 1 and s == 0:
                # Reordered top-level JSON string equivalent to `schemas_base[0]`
                # (preserves `"properties"` field order for llguidance key emission).
                schemas_interleaved.append(
                    json.dumps(
                        {
                            "additionalProperties": False,
                            "required": ["schema0_header", "schema0_vendor", "schema0_amount"],
                            "properties": {
                                "schema0_header": {"type": "string"},
                                "schema0_vendor": {"type": "string"},
                                "schema0_amount": {"type": "string"},
                            },
                            "type": "object",
                        }
                    )
                )
            else:
                schemas_interleaved.append(schemas_base[s])
            target_by_name[p.name] = json.dumps(
                {
                    f"schema{s}_header": f"FORM_TEMPLATE_ALPHA_{s}_STANDARD_HEADER",
                    f"schema{s}_vendor": f"VENDOR_CORP_GROUP_{s}",
                    f"schema{s}_amount": f"{100 + s * 10 + rep}.00",
                },
                separators=(",", ":"),
            )

    def _run_with_real_stub_engine(*, reuse_batch_suffix: bool, cross_page_suffix: bool = True) -> tuple[
        list[tuple[Path, OCRResult]], list[str], int, int
    ]:
        eng = _build_stub_engine(tok, cross_page_suffix=cross_page_suffix, draft_k=4)
        _patch_preprocess_for_cpu_stub(monkeypatch, eng)
        executed_names: list[str] = []
        total_fwds = 0
        max_pool_slots = 0
        orig_ocr_image = eng.ocr_image

        def _tracking_ocr_image(source: Any, *args: Any, **kwargs: Any) -> OCRResult:
            nonlocal total_fwds, max_pool_slots
            src_name = Path(source).name
            executed_names.append(src_name)
            _set_page_target(eng, target_by_name[src_name])
            res = orig_ocr_image(source, *args, **kwargs)
            total_fwds += eng.lm.forward_calls
            max_pool_slots = max(max_pool_slots, len(eng._batch_suffix_pool))
            return res

        monkeypatch.setattr(eng, "ocr_image", _tracking_ocr_image)
        pipe = FastOCR(
            backend="ovis",
            ovis_engine=eng,
            output_format="raw",
            cross_page_suffix=cross_page_suffix,
            strip_headers_footers=False,
        )
        recs = cli_mod._run_inputs(
            pipe,
            paths,
            dpi=150,
            triage_dpi=None,
            batch_size=1,
            reuse_batch_suffix=reuse_batch_suffix,
            schemas=schemas_interleaved,
            output_formats="raw",
        )
        assert len(eng._batch_suffix_pool) == 0
        assert eng._batch_suffix_tenant_id is None
        return recs, executed_names, total_fwds, max_pool_slots

    # 1. Default (`reuse_batch_suffix=False`): exact ungrouped execution order, 0 suffix pool slots.
    recs_off, exec_off, fwds_off, max_slots_off = _run_with_real_stub_engine(reuse_batch_suffix=False)
    expected_orig_names = [p.name for p in paths]
    assert exec_off == expected_orig_names
    assert [p.name for p, _ in recs_off] == expected_orig_names
    assert max_slots_off == 0
    assert all("speculative_session_suffix" not in r.metadata for _, r in recs_off)

    # 2. `--reuse-batch-suffix` enabled: auto-groups contiguously by schema key, avoids 4-slot LRU thrash,
    #    reduces LM forward calls, keeps 100% greedy parity, AND restores exact original caller input order!
    recs_on, exec_on, fwds_on, max_slots_on = _run_with_real_stub_engine(reuse_batch_suffix=True)
    expected_grouped_names = [
        f"{s:02d}_s{s}_r0.png" if r == 0 else f"{6 + s:02d}_s{s}_r1.png"
        for s in range(6)
        for r in range(2)
    ]
    assert exec_on == expected_grouped_names
    assert [p.name for p, _ in recs_on] == expected_orig_names
    assert max_slots_on <= 4
    assert fwds_on < fwds_off

    # Every second occurrence across ALL 6 schemas (>4 LRU slots!) hits its warm suffix tree with 0 thrash!
    for orig_idx, ((p_off, r_off), (p_on, r_on)) in enumerate(zip(recs_off, recs_on, strict=True)):
        assert p_on == p_off == paths[orig_idx]
        assert r_on.raw_text == r_off.raw_text == target_by_name[p_on.name]
        assert r_on.text == r_off.text
        schema_idx = orig_idx % 6
        assert validate_json_against_schema(json.loads(r_on.text), schemas_base[schema_idx]) is None
        ss = r_on.metadata["speculative_session_suffix"]
        assert ss["scope"] == "structured_batch"
        if orig_idx < 6:
            assert ss["session_draft_calls"] == 0
        else:
            assert ss["session_accepted_tokens"] > 0, (
                f"Schema {schema_idx} second item (orig_idx={orig_idx}) suffered LRU thrash!"
            )

    # 3. Default `cross_page_suffix=False` STILL supports opt-in `reuse_batch_suffix=True` cleanly!
    recs_default_off, exec_default_off, _, max_slots_default_off = _run_with_real_stub_engine(
        reuse_batch_suffix=True,
        cross_page_suffix=False,
    )
    assert exec_default_off == expected_grouped_names
    assert [p.name for p, _ in recs_default_off] == expected_orig_names
    assert max_slots_default_off <= 4 and max_slots_default_off >= 1


def test_cli_batch_manifest_end_to_end_mixed_images_pdfs_and_order_restore_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """End-to-end `cli.main(['run', '--batch-manifest', ...])` auto-groups mixed schemas/modes & PDFs and writes outputs in exact input order."""
    schema_file = tmp_path / "schema_s0.json"
    schema_file.write_text(
        json.dumps({"type": "object", "properties": {"s0": {"type": "string"}}, "required": ["s0"]}),
        encoding="utf-8",
    )
    img0 = tmp_path / "00_s0.png"
    pdf1 = tmp_path / "01_s1.pdf"
    img2 = tmp_path / "02_s2.png"
    img3 = tmp_path / "03_s3.png"
    img4 = tmp_path / "04_s4.png"
    pdf5 = tmp_path / "05_s0.pdf"
    img6 = tmp_path / "06_s1.png"
    img7 = tmp_path / "07_s2.png"
    img8 = tmp_path / "08_s3.png"
    img9 = tmp_path / "09_s4.png"
    for p in (img0, img2, img3, img4, img6, img7, img8, img9):
        Image.new("RGB", (32, 32), (255, 255, 255)).save(p)
    for p in (pdf1, pdf5):
        p.write_bytes(b"%PDF-1.4\n")

    manifest_rows = [
        {"path": img0.name, "schema": schema_file.name, "output_format": "raw"},
        {"path": pdf1.name, "schema": {"type": "object", "properties": {"s1": {"type": "string"}}}, "output_format": "raw"},
        {"path": img2.name, "schema": {"type": "object", "properties": {"s2": {"type": "string"}}}, "output_format": "raw"},
        {"path": img3.name, "schema": None, "output_format": "markdown", "table_mode": "html", "strict_markdown_grammar": False},
        {"path": img4.name, "schema": None, "output_format": "markdown", "table_mode": "gfm", "strict_markdown_grammar": True},
        {"path": pdf5.name, "schema": '{"properties":{"s0":{"type":"string"}},"required":["s0"],"type":"object"}', "output_format": "raw"},
        {"path": img6.name, "schema": {"type": "object", "properties": {"s1": {"type": "string"}}}, "output_format": "raw"},
        {"path": img7.name, "schema": {"type": "object", "properties": {"s2": {"type": "string"}}}, "output_format": "raw"},
        {"path": img8.name, "schema": None, "output_format": "markdown", "table_mode": "html", "strict_markdown_grammar": False},
        {"path": img9.name, "schema": None, "output_format": "markdown", "table_mode": "gfm", "strict_markdown_grammar": True},
    ]
    manifest_path = tmp_path / "batch.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    class _SpyMixedCLIOCR:
        def __init__(self, *, cross_page_suffix: bool = True) -> None:
            self.cross_page_suffix = cross_page_suffix
            self.output_format = "markdown"
            self.table_mode = "hybrid"
            self.strict_markdown_grammar = False
            self.active_tenant: str | None = None
            self.exec_order: list[str] = []
            self.tenants_seen: list[str] = []

        @contextmanager
        def structured_batch_suffix_scope(self, *, tenant_id: str, max_slots: int = 4) -> Iterator[None]:
            del max_slots
            self.active_tenant = tenant_id
            self.tenants_seen.append(tenant_id)
            try:
                yield
            finally:
                self.active_tenant = None

        def ocr_images(self, sources: Sequence[Path], **kwargs: Any) -> list[OCRResult]:
            fmt = kwargs.get("output_format") or self.output_format
            tmode = kwargs.get("table_mode") or self.table_mode
            self.exec_order.extend(p.name for p in sources)
            return [
                OCRResult(
                    text=f"img:{p.name}",
                    raw_text=f"img:{p.name}",
                    backend_used="ovis:spy",
                    output_format=fmt,
                    table_mode=tmode,
                    page_index=0,
                )
                for p in sources
            ]

        def ocr_pdf(self, pdf_path: Path, **kwargs: Any) -> list[OCRResult]:
            fmt = kwargs.get("output_format") or self.output_format
            tmode = kwargs.get("table_mode") or self.table_mode
            self.exec_order.append(pdf_path.name)
            return [
                OCRResult(
                    text=f"pdf:{pdf_path.name}:p{i}",
                    raw_text=f"pdf:{pdf_path.name}:p{i}",
                    backend_used="ovis:spy",
                    output_format=fmt,
                    table_mode=tmode,
                    page_index=i,
                )
                for i in range(2)
            ]

        def __enter__(self) -> _SpyMixedCLIOCR:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    spies: list[_SpyMixedCLIOCR] = []

    def _fake_build(args: Any, *, backend_override: str | None = None) -> _SpyMixedCLIOCR:
        del backend_override
        sp = _SpyMixedCLIOCR(cross_page_suffix=not bool(getattr(args, "no_cross_page_suffix", True)))
        spies.append(sp)
        return sp

    monkeypatch.setattr(cli_mod, "_build_ocr_from_args", _fake_build)

    expected_output_texts = [
        "img:00_s0.png",
        "pdf:01_s1.pdf:p0",
        "pdf:01_s1.pdf:p1",
        "img:02_s2.png",
        "img:03_s3.png",
        "img:04_s4.png",
        "pdf:05_s0.pdf:p0",
        "pdf:05_s0.pdf:p1",
        "img:06_s1.png",
        "img:07_s2.png",
        "img:08_s3.png",
        "img:09_s4.png",
    ]

    # 1. With `--reuse-batch-suffix`: grouped execution order across all 5 distinct keys, exact restored JSONL output!
    out_jsonl_on = tmp_path / "out_on.jsonl"
    rc_on = cli_mod.main(
        ["run", "--batch-manifest", str(manifest_path), "--reuse-batch-suffix", "--out", str(out_jsonl_on)]
    )
    assert rc_on == 0
    assert len(spies[-1].tenants_seen) == 1
    assert spies[-1].exec_order == [
        "00_s0.png",
        "05_s0.pdf",
        "01_s1.pdf",
        "06_s1.png",
        "02_s2.png",
        "07_s2.png",
        "03_s3.png",
        "08_s3.png",
        "04_s4.png",
        "09_s4.png",
    ]
    jsonl_lines_on = [json.loads(line) for line in out_jsonl_on.read_text(encoding="utf-8").splitlines()]
    assert [row["text"] for row in jsonl_lines_on] == expected_output_texts

    # 2. Without `--reuse-batch-suffix`: exact ungrouped execution order and identical JSON output order!
    out_json_off = tmp_path / "out_off.json"
    rc_off = cli_mod.main(["run", "--batch-manifest", str(manifest_path), "--out", str(out_json_off)])
    assert rc_off == 0
    assert spies[-1].tenants_seen == []
    assert spies[-1].exec_order == [r["path"] for r in manifest_rows]
    payload_off = json.loads(out_json_off.read_text(encoding="utf-8"))
    assert [row["text"] for row in payload_off["results"]] == expected_output_texts

    # 3. Single-item & empty-batch clean handling + fail-closed CLI arg/override guards.
    spy_edge = _SpyMixedCLIOCR()
    assert cli_mod._run_inputs(spy_edge, [], dpi=150, triage_dpi=None, batch_size=2, reuse_batch_suffix=True) == []  # type: ignore[arg-type]
    assert spy_edge.tenants_seen == []
    one = cli_mod._run_inputs(
        spy_edge,
        [img0],
        dpi=150,
        triage_dpi=None,
        batch_size=2,
        reuse_batch_suffix=True,
        schemas=[{"type": "object"}],
    )  # type: ignore[arg-type]
    assert len(one) == 1 and one[0][0] == img0
    with pytest.raises(ValueError, match="Expected 1 schemas"):
        cli_mod._run_inputs(
            spy_edge, [img0], dpi=150, triage_dpi=None, batch_size=2, schemas=[None, None]
        )  # type: ignore[arg-type]
    with pytest.raises(SystemExit) as exc_both:
        cli_mod.main(["run", str(img0), "--batch-manifest", str(manifest_path)])
    assert exc_both.value.code == 2
    with pytest.raises(SystemExit) as exc_neither:
        cli_mod.main(["run"])
    assert exc_neither.value.code == 2


def test_cli_manifest_validation_pdf_fallback_pil_cleanup_and_midbatch_teardown_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blind-review P1 fixes: fail-closed manifest keys/schemas/missing .json, real-signature PDF PIL cleanup + same_document=True, case normalization, and mid-batch teardown."""
    import fast_ocr.cli as cli_mod
    from fast_ocr.types import OCRResult

    img = tmp_path / "doc.png"
    img.write_bytes(b"png")
    pdf = tmp_path / "multi.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    def _write_manifest(name: str, obj: Any) -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(obj) + "\n", encoding="utf-8")
        return p

    # P1 #1: Unknown/security-sensitive keys (tenant_id, temperature, schema_path) fail closed.
    for bad_key_row in (
        {"path": str(img), "tenant_id": "tenant-b"},
        {"path": str(img), "temperature": 0.7},
        {"path": str(img), "schema_path": "x.json"},
    ):
        mp = _write_manifest(f"bad_key_{len(bad_key_row)}_{list(bad_key_row.keys())[-1]}.jsonl", bad_key_row)
        with pytest.raises(ValueError, match="unsupported key"):
            cli_mod._load_batch_manifest(
                mp,
                default_output_format="markdown",
                default_table_mode="hybrid",
                default_strict_markdown_grammar=False,
            )

    # P1 #1: Non-schema JSON primitives and blank schema strings fail closed.
    for bad_schema in (123, True, ["a"], "   "):
        mp = _write_manifest(f"bad_schema_{type(bad_schema).__name__}.jsonl", {"path": str(img), "schema": bad_schema})
        with pytest.raises(ValueError, match="schema"):
            cli_mod._load_batch_manifest(
                mp,
                default_output_format="markdown",
                default_table_mode="hybrid",
                default_strict_markdown_grammar=False,
            )

    # P1 #2: Missing .json schema file fails closed with FileNotFoundError; padded path still resolves.
    mp_miss = _write_manifest("missing_schema.jsonl", {"path": f"  {img}  ", "schema": "does_not_exist.json"})
    with pytest.raises(FileNotFoundError, match="schema path does not exist"):
        cli_mod._load_batch_manifest(
            mp_miss,
            default_output_format="markdown",
            default_table_mode="hybrid",
            default_strict_markdown_grammar=False,
        )

    # P1 #4: _normalize_cli_batch_overrides normalizes case & whitespace and rejects bad modes.
    from collections.abc import Iterator, Sequence
    from contextlib import contextmanager

    _, fmts, tmodes, _ = cli_mod._normalize_cli_batch_overrides(
        2,
        default_fmt="markdown",
        default_tmode="hybrid",
        default_strict=False,
        schemas=None,
        output_formats=[" RAW ", "Markdown"],
        table_modes=[" HTML ", "GFM"],
        strict_markdown_grammars=None,
    )
    assert fmts == ["raw", "markdown"]
    assert tmodes == ["html", "gfm"]

    # P1 #3: Real-signature FastOCR.ocr_pdf (NO **kwargs!) PDF override fallback:
    # (a) get_ovis() raising prevents render_pdf_pages() from running at all (0 PIL leaks).
    render_calls = 0

    class _FakeImg:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    created_imgs: list[_FakeImg] = []

    def _fake_render(path: Path, **kwargs: Any) -> list[Any]:
        nonlocal render_calls
        render_calls += 1
        im1, im2 = _FakeImg(), _FakeImg()
        created_imgs.extend([im1, im2])
        return [
            SimpleNamespace(page_index=0, image=im1),
            SimpleNamespace(page_index=1, image=im2),
        ]

    monkeypatch.setattr(cli_mod, "render_pdf_pages", _fake_render)

    class _StrictSigOCR:
        backend = "ovis"
        output_format = "markdown"
        table_mode = "hybrid"
        strict_markdown_grammar = False

        def __init__(self, ovis_factory: Any) -> None:
            self._ovis_factory = ovis_factory

        def ocr_pdf(
            self,
            pdf_path: Path,
            *,
            dpi: int = 150,
            batch_size: int = 8,
            max_pixels: int | None = None,
            output_format: str | None = None,
            table_mode: str | None = None,
        ) -> list[OCRResult]:
            raise AssertionError("Should route schema override through _get_ovis_engine")

        def _get_ovis_engine(self) -> Any:
            return self._ovis_factory()

    ocr_bad = _StrictSigOCR(lambda: (_ for _ in ()).throw(RuntimeError("bad model")))
    with pytest.raises(RuntimeError, match="bad model"):
        cli_mod._dispatch_pdf_item(
            ocr_bad,
            pdf,
            dpi=150,
            triage_dpi=None,
            batch_size=2,
            max_pdf_pixels=None,
            has_schema_override=True,
            schema={"type": "object"},
            output_format="raw",
            table_mode="hybrid",
            has_strict_override=False,
            strict_markdown_grammar=False,
        )
    assert render_calls == 0

    # (b) Successful real-signature PDF override passes same_document=True and closes all PIL images!
    seen_ovis_calls: list[dict[str, Any]] = []

    class _FakeOvis:
        def __init__(self, should_raise: bool = False) -> None:
            self.should_raise = should_raise

        def ocr_images(
            self,
            images: Sequence[Any],
            *,
            page_indices: Sequence[int] | None = None,
            schema: Any = None,
            output_format: str | None = None,
            table_mode: str | None = None,
            strict_markdown_grammar: bool = False,
            batch_size: int = 8,
            same_document: bool = False,
        ) -> list[OCRResult]:
            seen_ovis_calls.append(
                {
                    "n_images": len(images),
                    "same_document": same_document,
                    "schema": schema,
                    "strict": strict_markdown_grammar,
                }
            )
            if self.should_raise:
                raise RuntimeError("mid-pdf failure")
            return [
                OCRResult(text=f"p{pi}", raw_text=f"p{pi}", backend_used="ovis:spy", page_index=int(pi))
                for pi in (page_indices or range(len(images)))
            ]

    res_ok = cli_mod._dispatch_pdf_item(
        _StrictSigOCR(lambda: _FakeOvis(should_raise=False)),
        pdf,
        dpi=150,
        triage_dpi=None,
        batch_size=2,
        max_pdf_pixels=None,
        has_schema_override=True,
        schema={"type": "object"},
        output_format="raw",
        table_mode="hybrid",
        has_strict_override=False,
        strict_markdown_grammar=False,
    )
    assert len(res_ok) == 2
    assert seen_ovis_calls[-1]["same_document"] is True
    assert all(im.closed for im in created_imgs)

    # (c) Even if ovis.ocr_images raises, every rendered PIL image is closed!
    with pytest.raises(RuntimeError, match="mid-pdf failure"):
        cli_mod._dispatch_pdf_item(
            _StrictSigOCR(lambda: _FakeOvis(should_raise=True)),
            pdf,
            dpi=150,
            triage_dpi=None,
            batch_size=2,
            max_pdf_pixels=None,
            has_schema_override=True,
            schema={"type": "object"},
            output_format="raw",
            table_mode="hybrid",
            has_strict_override=False,
            strict_markdown_grammar=False,
        )
    assert all(im.closed for im in created_imgs)

    # (d) Mid-batch exception under reuse_batch_suffix=True cleanly tears down structured_batch_suffix_scope!
    scope_events: list[str] = []

    class _TeardownOCR:
        backend = "ovis"
        output_format = "markdown"
        table_mode = "hybrid"
        strict_markdown_grammar = False
        cross_page_suffix = True

        @contextmanager
        def structured_batch_suffix_scope(self, *, tenant_id: str) -> Iterator[None]:
            scope_events.append(f"enter:{tenant_id}")
            try:
                yield
            finally:
                scope_events.append("exit")

        def ocr_images(self, paths: Sequence[Path], **kwargs: Any) -> list[OCRResult]:
            raise RuntimeError("boom mid-batch")

    with pytest.raises(RuntimeError, match="boom mid-batch"):
        cli_mod._run_inputs(
            _TeardownOCR(),  # type: ignore[arg-type]
            [img, img],
            dpi=150,
            triage_dpi=None,
            batch_size=1,
            reuse_batch_suffix=True,
            schemas=[{"type": "object", "title": "A"}, {"type": "object", "title": "B"}],
        )
    assert len(scope_events) == 2 and scope_events[0].startswith("enter:cli-run-") and scope_events[1] == "exit"

    # (e) Default-constructed FastOCR (cross_page_suffix=False) + `--show-settings` / scenario / parquet parity.
    from fast_shared.workload_scenarios import scenario_settings

    default_pipe = FastOCR(backend="ovis", ovis_engine=_FakeOvis(should_raise=False))
    assert default_pipe.cross_page_suffix is False
    sc_cfg = tmp_path / "sc.json"
    sc_cfg.write_text(json.dumps({"layout": {"fast-ocr run": ["--no-cross-page-suffix"]}}), encoding="utf-8")
    parser = cli_mod.build_parser()
    ns_sc = parser.parse_args(
        ["run", str(img), "--scenario", "layout", "--scenario-config", str(sc_cfg), "--reuse-batch-suffix"]
    )
    assert "_cross_page_suffix_explicit_off" not in vars(ns_sc)
    assert ns_sc.no_cross_page_suffix is True
    assert ns_sc.reuse_batch_suffix is True
    assert scenario_settings(ns_sc)["requested"]["cross_page_suffix"] is False

    # `fast-ocr parquet --reuse-batch-suffix` enters structured_batch_suffix_scope even when cross_page_suffix=False.
    pq_events: list[str] = []

    class _FakeParquetOCR:
        cross_page_suffix = False

        def __enter__(self) -> _FakeParquetOCR:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        @contextmanager
        def structured_batch_suffix_scope(self, *, tenant_id: str) -> Iterator[None]:
            pq_events.append(f"enter:{tenant_id}")
            try:
                yield
            finally:
                pq_events.append("exit")

        def ocr_parquet(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            pq_events.append("run")
            return {
                "output_path": str(tmp_path / "out.parquet"),
                "total_rows": 1,
                "processed_rows": 1,
                "skipped_rows": 0,
                "valid_rows": 1,
                "total_ms": 1.0,
            }

    monkeypatch.setattr(cli_mod, "_build_ocr_from_args", lambda args, backend_override=None: _FakeParquetOCR())
    rc_pq = cli_mod.main(["parquet", str(tmp_path / "in.parquet"), str(tmp_path / "out.parquet"), "--reuse-batch-suffix"])
    assert rc_pq == 0
    assert len(pq_events) == 3 and pq_events[0].startswith("enter:cli-parquet-") and pq_events[1:] == ["run", "exit"]


def test_cli_manifest_strict_json_schema_validation_and_ovis_fallback_defaults_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-merge P1 guards: fail-closed JSON schema strings/files, dual path+input rejection, NaN rejection, and ovis fallback forwarding."""
    import fast_ocr.cli as cli_mod
    from fast_ocr.types import OCRResult

    img = tmp_path / "doc.png"
    img.write_bytes(b"png")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    def _load(name: str, text: str) -> Any:
        mp = tmp_path / name
        mp.write_text(text, encoding="utf-8")
        return cli_mod._load_batch_manifest(
            mp,
            default_output_format="markdown",
            default_table_mode="hybrid",
            default_strict_markdown_grammar=False,
        )

    # 1. Dual 'path' + 'input' fails closed instead of silently ignoring 'input'.
    with pytest.raises(ValueError, match="only one of 'path' or 'input'"):
        _load("dual_path.jsonl", json.dumps({"path": str(img), "input": str(img)}) + "\n")

    # 2. Inline invalid JSON or non-object JSON strings fail closed at manifest load time.
    for idx, bad_str in enumerate(("{not json", "[1, 2, 3]", "123", "true", "null", '"hello"')):
        with pytest.raises(ValueError, match="schema"):
            _load(f"bad_inline_{idx}.jsonl", json.dumps({"path": str(img), "schema": bad_str}) + "\n")

    # 3. .json schema files that are empty, invalid JSON, non-object JSON, or contain NaN fail closed.
    for idx, content in enumerate(("   \n", "{bad", "[1, 2]", "123", '{"default": NaN}')):
        sf = tmp_path / f"bad_schema_{idx}.json"
        sf.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="schema"):
            _load(f"bad_file_{idx}.jsonl", json.dumps({"path": str(img), "schema": sf.name}) + "\n")

    # 4. Non-standard JSON constants (NaN/Infinity) in manifest line fail closed.
    with pytest.raises(ValueError, match="Invalid JSON"):
        _load("nan_line.jsonl", f'{{"path": {json.dumps(str(img))}, "schema": {{"default": NaN}}}}\n')

    # 5. Direct _get_ovis_engine() fallback forwards ocr.output_format / ocr.table_mode / ocr.strict_markdown_grammar
    #    whenever per-item overrides are None (preventing injected ovis_engine defaults from diverging).
    seen_calls: list[dict[str, Any]] = []

    class _FakeImg:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _RecordingOvis:
        output_format = "markdown"
        table_mode = "hybrid"
        strict_markdown_grammar = False

        def ocr_images(
            self,
            sources: Sequence[Any],
            *,
            page_indices: Sequence[int] | None = None,
            schema: Any = None,
            schemas: Sequence[Any] | None = None,
            output_format: str | None = None,
            table_mode: str | None = None,
            strict_markdown_grammar: bool | None = None,
            batch_size: int = 8,
            same_document: bool = False,
        ) -> list[OCRResult]:
            seen_calls.append(
                {
                    "n": len(sources),
                    "schema": schema,
                    "schemas": schemas,
                    "output_format": output_format,
                    "table_mode": table_mode,
                    "strict_markdown_grammar": strict_markdown_grammar,
                    "same_document": same_document,
                }
            )
            return [
                OCRResult(
                    text="{}",
                    raw_text="{}",
                    backend_used="ovis:rec",
                    output_format=output_format or "markdown",  # type: ignore[arg-type]
                    table_mode=table_mode or "hybrid",  # type: ignore[arg-type]
                    page_index=int(pi),
                )
                for pi in (page_indices if page_indices is not None else range(len(sources)))
            ]

    rec_ovis = _RecordingOvis()
    pipe = FastOCR(
        backend="ovis",
        ovis_engine=rec_ovis,
        output_format="raw",
        table_mode="gfm",
        strict_markdown_grammar=True,
    )
    rendered_imgs: list[_FakeImg] = []

    def _fake_render_pdf(path: Path, **kwargs: Any) -> list[Any]:
        im = _FakeImg()
        rendered_imgs.append(im)
        return [SimpleNamespace(page_index=0, image=im)]

    monkeypatch.setattr(cli_mod, "render_pdf_pages", _fake_render_pdf)
    recs = cli_mod._run_inputs(
        pipe,
        [img, pdf],
        dpi=150,
        triage_dpi=None,
        batch_size=1,
        reuse_batch_suffix=False,
        schemas=[{"type": "object", "title": "A"}, {"type": "object", "title": "B"}],
    )
    assert len(recs) == 2
    assert len(seen_calls) == 2
    # Both image and PDF direct ovis fallbacks must inherit pipe's output_format='raw', table_mode='gfm', strict=True!
    assert seen_calls[0]["output_format"] == "raw"
    assert seen_calls[0]["table_mode"] == "gfm"
    assert seen_calls[0]["strict_markdown_grammar"] is True
    assert seen_calls[1]["output_format"] == "raw"
    assert seen_calls[1]["table_mode"] == "gfm"
    assert seen_calls[1]["strict_markdown_grammar"] is True
    assert seen_calls[1]["same_document"] is True
    assert all(im.closed for im in rendered_imgs)



