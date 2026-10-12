"""Lazy loading for the middle-side training implementations."""

from __future__ import annotations

import importlib
from functools import lru_cache
from types import ModuleType


@lru_cache(maxsize=1)
def load_l1_query_only_heads() -> ModuleType:
    """Import the L1 implementation only when model functionality is used."""

    return importlib.import_module("filterguard.middle.training.l1_query_only_heads")


@lru_cache(maxsize=1)
def load_predicted_l1_binary_router() -> ModuleType:
    """Import the predicted-L1 binary-router implementation lazily."""

    return importlib.import_module(
        "filterguard.middle.training.predicted_l1_binary_router"
    )
