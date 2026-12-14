"""Backward-compatible re-export shim for ``fast_search.backends.bm25_cpp``."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("fast_search.backends.bm25_cpp")
