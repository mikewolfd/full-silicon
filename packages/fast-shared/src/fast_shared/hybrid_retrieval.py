"""Backward-compatible re-export shim for ``fast_search.hybrid``."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("fast_search.hybrid")
