"""Backbone-specific truncated-forward implementations for neuron features."""

from .qwen3_truncated import make_filterguard_qwen3_model_classes

__all__ = [
    "make_filterguard_qwen3_model_classes",
]
