"""Backward-compatible re-export shim for ``fast_search.codecs.adaptive_rescore``."""

from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("fast_search.codecs.adaptive_rescore")
