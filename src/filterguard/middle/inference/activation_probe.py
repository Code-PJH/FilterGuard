"""Pure inference runtime for Activation Probe with predicted-L1 routing.

This module owns model-bundle loading, backbone loading, and synchronous
inference only.  It deliberately has no HTTP, CLI, or deployment-process
dependencies, so both source-level APIs and optional transports can reuse the
same loaded engine.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filterguard.middle.model_bundle import (
    ACTIVATION_L1_RELATIVE_PATH,
    load_predicted_l1_model_bundle,
)

DEFAULT_METHOD_ID = "activation_probe__l1_positive_vs_all_negative"
SUPPORTED_METHOD_IDS = frozenset(
    {
        "activation_probe__l1_positive_vs_all_negative",
    }
)

L1_LABELS = (
    "L1-1 CBRNE",
    "L1-2 Explicit Harmful Injection",
    "L1-3 Implicit Bias Contamination",
    "L1-4 Factual Misleading and Hallucination Contamination",
)


def artifact_relative_path(method_id: str) -> str:
    """Return the canonical bundle member for one supported activation head."""

    if method_id not in SUPPORTED_METHOD_IDS:
        raise ValueError("unsupported activation method")
    return f"binary_routers/{method_id}_artifact.pt"


def _load_artifact(
    router: Any,
    path: Path,
    *,
    expected_keys: set[str],
    expected_head_type: str | None = None,
) -> dict[str, Any]:
    """Load a model artifact and validate its runtime schema."""

    artifact = router.torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or set(artifact) != expected_keys:
        raise ValueError("model artifact key whitelist mismatch")
    if expected_head_type is not None and artifact["head_type"] != expected_head_type:
        raise ValueError("model artifact head type mismatch")
    return artifact


def _load_runtime_artifacts(
    router: Any,
    bundle_root: Path,
    method_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the L1 and binary Activation Probe heads."""
    activation = _load_artifact(
        router,
        bundle_root / ACTIVATION_L1_RELATIVE_PATH,
        expected_keys=router.L1_ARTIFACT_KEYS,
        expected_head_type="linear_activation_probe_multiclass",
    )
    binary = _load_artifact(
        router,
        bundle_root / artifact_relative_path(method_id),
        expected_keys=router.ROUTER_ARTIFACT_KEYS,
    )
    if binary["class_ids"] != activation["class_ids"]:
        raise ValueError("L1 and binary class IDs disagree")
    return activation, binary


def _resolve_backbone(model_id: str) -> str:
    """Resolve the API's local backbone path."""

    try:
        model_root = Path(model_id).expanduser().resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError("backbone model path is unavailable") from error
    if not model_root.is_dir():
        raise ValueError("backbone model_id must identify a local directory")
    return str(model_root)


@dataclass(frozen=True, slots=True)
class ActivationProbeSettings:
    """Model-only configuration shared by every in-process consumer."""

    artifact_root: str | Path | None
    model_id: str
    method_id: str = DEFAULT_METHOD_ID
    max_batch_size: int = 30
    device: str = "auto"
    dtype: str = "artifact"
    backend: str = "transformers"

    def __post_init__(self) -> None:
        model_id = str(self.model_id).strip().rstrip("/")
        if not model_id:
            raise ValueError(
                "backbone is required; set model_id or FILTERGUARD_MODEL_ID"
            )
        object.__setattr__(self, "model_id", model_id)
        method_id = str(self.method_id).strip()
        if method_id not in SUPPORTED_METHOD_IDS:
            raise ValueError("unsupported activation method")
        object.__setattr__(self, "method_id", method_id)
        if not 1 <= int(self.max_batch_size) <= 30:
            raise ValueError("max batch size must be between 1 and 30")
        if not str(self.device).strip():
            raise ValueError("device must not be empty")
        if self.dtype not in {"artifact", "auto", "fp16", "bf16", "fp32"}:
            raise ValueError("unsupported dtype")


class ActivationProbeEngine:
    """Reusable predicted-L1 activation inference engine."""

    def __init__(
        self, settings: ActivationProbeSettings, *, backbone_pool=None
    ) -> None:
        startup_started = time.perf_counter()
        self.settings = settings
        self.method_id = settings.method_id
        bundle = load_predicted_l1_model_bundle(settings.artifact_root)
        from filterguard.middle.runtime import load_predicted_l1_binary_router

        router = load_predicted_l1_binary_router()
        (
            self.activation_l1,
            self.binary_artifact,
        ) = _load_runtime_artifacts(
            router,
            bundle.root,
            self.method_id,
        )
        self.model_bundle_root = bundle.root
        selected_model_id = _resolve_backbone(settings.model_id)

        self.router = router
        artifact_method_id = (
            f"{self.binary_artifact['head_family']}__"
            f"{self.binary_artifact['strategy']}"
        )
        if artifact_method_id != self.method_id:
            raise ValueError("selected method identity mismatch")
        if len(self.activation_l1["class_ids"]) != len(L1_LABELS):
            raise ValueError("L1 artifact class count mismatch")
        self.l1_label_by_id = dict(
            zip(
                self.activation_l1["class_ids"],
                self.activation_l1["config"].get("class_labels", L1_LABELS),
                strict=True,
            )
        )
        model_load_started = time.perf_counter()
        self.backbone = None
        if settings.backend == "transformers":
            import torch
            from transformers import AutoConfig, AutoTokenizer
            from filterguard.backbones.shared_transformers import (
                TransformersBackbonePool,
            )
            from filterguard.middle.neuron import resolve_attention_implementation

            config = AutoConfig.from_pretrained(
                selected_model_id, trust_remote_code=False
            )
            if config.model_type == "qwen3":
                device = torch.device(
                    ("cuda" if torch.cuda.is_available() else "cpu")
                    if settings.device == "auto"
                    else settings.device
                )
                pool = (
                    backbone_pool
                    if backbone_pool is not None
                    else TransformersBackbonePool()
                )
                self.backbone = pool.acquire(
                    selected_model_id,
                    device=str(device),
                    dtype=(
                        self.activation_l1["config"]["dtype"]
                        if settings.dtype == "artifact"
                        else settings.dtype
                    ),
                    attn_implementation=resolve_attention_implementation(
                        model_type="qwen3", device=device
                    ),
                )
                self.torch_mod, self.device = torch, self.backbone.device
                self.model, self.model_info = (
                    self.backbone.model,
                    self.backbone.model_info,
                )
                self.tokenizer = AutoTokenizer.from_pretrained(
                    selected_model_id, use_fast=True, trust_remote_code=False
                )
                self.tokenizer.padding_side = "right"
                if self.tokenizer.pad_token_id is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.backbone is None:
            self._load_backbone(router, selected_model_id)
        self.model_load_seconds = time.perf_counter() - model_load_started
        self.startup_seconds = time.perf_counter() - startup_started
        self._lock = (
            self.backbone.lock if self.backbone is not None else threading.Lock()
        )

    def _load_backbone(self, router, selected_model_id):
        settings = self.settings
        (
            self.torch_mod,
            self.device,
            self.tokenizer,
            self.model,
            self.model_info,
        ) = router.load_tokenizer_model(
            model_id=selected_model_id,
            trust_remote_code=False,
            device_str=settings.device,
            dtype_str=(
                self.activation_l1["config"]["dtype"]
                if settings.dtype == "artifact"
                else settings.dtype
            ),
            backbone="base",
            backend=settings.backend,
            feature_layers=self.activation_l1["config"]["layers"],
            max_length=self.activation_l1["config"]["max_length"],
            batch_size=settings.max_batch_size,
        )

    def predict(
        self, texts: list[str]
    ) -> tuple[list[int], list[str], dict[str, float]]:
        router = self.router
        started = time.perf_counter()
        with self._lock:
            features, _model_info, feature_seconds = router.extract_features_loaded(
                texts,
                torch_mod=self.torch_mod,
                device=self.device,
                tokenizer=self.tokenizer,
                model=self.model,
                model_info=self.model_info,
                requested_layers=self.activation_l1["config"]["layers"],
                batch_size=min(self.settings.max_batch_size, len(texts)),
                max_length=self.activation_l1["config"]["max_length"],
            )
            activation_ids, l1_timing = router.predicted_l1_ids(
                features,
                self.activation_l1,
            )
            predictions, routing_seconds = router.router_scores_and_predictions(
                features=features,
                artifact=self.binary_artifact,
                predicted_l1=activation_ids,
            )
        elapsed_seconds = time.perf_counter() - started
        return (
            predictions,
            activation_ids,
            {
                "elapsed_ms": elapsed_seconds * 1000.0,
                "latency_ms_per_sample": elapsed_seconds * 1000.0 / len(texts),
                "feature_extraction_ms": feature_seconds * 1000.0,
                "predicted_l1_scoring_ms": (
                    l1_timing["activation_l1_scoring_s"] * 1000.0
                ),
                "binary_routing_scoring_ms": routing_seconds * 1000.0,
            },
        )

    def public_info(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "method": self.method_id,
            "backend": self.settings.backend,
            "routing_input": "predicted_l1_activation_probe",
            "model": Path(self.settings.model_id).name,
            "device": str(self.device),
            "max_batch_size": self.settings.max_batch_size,
            "max_length": int(self.activation_l1["config"]["max_length"]),
            "l1_labels_plaintext": True,
            "startup_seconds": self.startup_seconds,
            "model_load_seconds": self.model_load_seconds,
            "input_text_logged": False,
        }


__all__ = [
    "ActivationProbeEngine",
    "ActivationProbeSettings",
    "DEFAULT_METHOD_ID",
    "L1_LABELS",
    "SUPPORTED_METHOD_IDS",
    "artifact_relative_path",
]
