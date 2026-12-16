"""Check memory admission without touching model weights."""
from types import SimpleNamespace

import pytest
from fast_shared import kv_quant
from fast_qwen4.engine import resolve_qsa_indexer_mode
from fast_qwen4.model import _check_attention_allocation


@pytest.mark.parametrize("slots", [1, 2, 4, 8, 16])
def test_attention_allocation_rejects_memory_pressure(monkeypatch, slots):
    model = SimpleNamespace(config=SimpleNamespace(), layers=[SimpleNamespace(is_linear=False)])
    monkeypatch.setattr(kv_quant, "estimate_uma_headroom_bytes", lambda: 1)
    with pytest.raises(MemoryError, match="Reduce context length or batch size"):
        _check_attention_allocation(model, 8192, slots, SimpleNamespace(size=2), "q4_quarot", "bf16")
    monkeypatch.setattr(kv_quant, "estimate_uma_headroom_bytes", lambda: 48_000_000_000)
    _check_attention_allocation(model, 8192, slots, SimpleNamespace(size=2), "q4_quarot", "bf16")


def test_attention_modes_are_explicit():
    assert resolve_qsa_indexer_mode("auto", capacity=8191) == "bf16"
    with pytest.warns(RuntimeWarning, match="BF16 index"):
        assert resolve_qsa_indexer_mode("auto", capacity=8192) == "bf16"
    with pytest.raises(ValueError, match="Unsupported indexer mode"):
        resolve_qsa_indexer_mode("unknown", capacity=8192)
