"""Backward-compatible re-export shim for ``fast_search.backends.ivf_native``."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("fast_search.backends.ivf_native")
