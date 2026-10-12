"""Deployable policy-conditioned output-representation inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Mapping, Sequence

from .head_training import score_policy_head
from .policies import DEFAULT_L1_POLICIES
from .representation_heads import PolicyHyperNetworkHead, create_head
from .representations import OutputRepresentationConfig, OutputRepresentationExtractor

EXPECTED_NORMALIZATION = (
    "per_block_l2_then_divide_sqrt_block_count_float32_before_cache_cast"
)


@dataclass(frozen=True, slots=True)
class PolicyHyperNetSettings:
    """Process-level configuration for the frozen output-side model."""

    artifact_path: str
    model_id: str
    device: str = "auto"
    dtype: str = "artifact"
    batch_size: int = 30
    backend: str = "transformers"


def _load_artifact(path: Path) -> dict[str, object]:
    import torch

    if not path.is_file():
        raise FileNotFoundError(f"output-side artifact does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("output-side artifact must be a mapping")
    return payload


def _synchronize(device) -> None:  # type: ignore[no-untyped-def]
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


class PolicyHyperNetInferenceEngine:
    """Reuse one Qwen forward path and one frozen policy HyperNet head.

    The artifact's four policy embeddings are used only when ``policies`` is
    omitted. Caller-supplied policy strings are passed to the tokenizer exactly
    as supplied and the winning string is returned without rewriting.
    """

    method_id = PolicyHyperNetworkHead.method_id

    def __init__(
        self, settings: PolicyHyperNetSettings, *, backbone=None, backbone_pool=None
    ) -> None:
        import torch

        if (
            not isinstance(settings.batch_size, int)
            or not 1 <= settings.batch_size <= 30
        ):
            raise ValueError("batch_size must be in [1, 30]")
        artifact_path = Path(settings.artifact_path).expanduser().resolve()
        artifact = _load_artifact(artifact_path)
        if artifact.get("format") not in {
            "filterguard.output_representation_head.v1",
            "filterguard.output_representation_head.v2",
        }:
            raise ValueError("unsupported output-side artifact format")
        if artifact.get("method_id") != self.method_id:
            raise ValueError("artifact is not a policy HyperNet head")
        if artifact.get("normalization") != EXPECTED_NORMALIZATION:
            raise ValueError("unsupported output-side normalization")

        representation = artifact.get("representation")
        if not isinstance(representation, Mapping):
            raise ValueError("artifact has no representation configuration")
        artifact_dtype = representation.get("dtype", "auto")
        dtype = artifact_dtype if settings.dtype == "artifact" else settings.dtype
        config = OutputRepresentationConfig(
            model_id=str(Path(settings.model_id).expanduser()),
            revision=(
                str(representation["revision"])
                if representation.get("revision") is not None
                else None
            ),
            max_length=int(representation.get("max_length", 256)),
            pooling=str(representation.get("pooling", "last_token")),
            last_k_tokens=int(representation.get("last_k_tokens", 4)),
            batch_size=int(settings.batch_size),
            device=str(settings.device),
            dtype=str(dtype),
            trust_remote_code=bool(representation.get("trust_remote_code", False)),
            backend=settings.backend,
        )
        self.extractor = OutputRepresentationExtractor(
            config, backbone=backbone, backbone_pool=backbone_pool
        )
        self.head = create_head(
            str(artifact["method_id"]), dict(artifact["head_config"])
        )
        self.head.load_state_dict(artifact["state_dict"], strict=True)
        self.head.eval()

        policy_features = artifact.get("policy_features")
        if not isinstance(policy_features, torch.Tensor) or policy_features.ndim != 2:
            raise ValueError("artifact has invalid default policy features")
        policy_texts = artifact.get("policy_texts")
        if policy_texts is None:
            policy_texts = DEFAULT_L1_POLICIES
        if (
            not isinstance(policy_texts, Sequence)
            or isinstance(policy_texts, (str, bytes))
            or len(policy_texts) != policy_features.shape[0]
            or any(
                not isinstance(value, str) or not value.strip()
                for value in policy_texts
            )
        ):
            raise ValueError("artifact has invalid default policy text")
        if tuple(policy_texts) != DEFAULT_L1_POLICIES:
            raise ValueError(
                "artifact default policies do not match the public L1 defaults"
            )
        threshold = artifact.get("threshold")
        if not isinstance(threshold, Mapping) or threshold.get("direction") != "high":
            raise ValueError("artifact has no supported threshold")
        threshold_value = float(threshold["value"])
        if not 0.0 <= threshold_value <= 1.0:
            raise ValueError("artifact threshold is out of range")
        if int(policy_features.shape[1]) != int(self.head.config()["policy_dim"]):
            raise ValueError("artifact policy feature dimension mismatch")
        if self.extractor.hidden_size != int(self.head.config()["input_dim"]):
            raise ValueError("backbone hidden size does not match the artifact")

        self.settings = settings
        self.artifact_path = str(artifact_path)
        self.default_policies = tuple(policy_texts)
        self.default_policy_features = policy_features.float().cpu()
        self.threshold = threshold_value

    def predict(
        self,
        texts: Sequence[str],
        *,
        policies: Sequence[str] | None = None,
    ) -> tuple[list[int], list[float], list[str], Mapping[str, float]]:
        import torch

        if not texts:
            raise ValueError("texts must be non-empty")
        if policies is None:
            active_policies = self.default_policies
            policy_features = self.default_policy_features
            policy_encoding_ms = 0.0
        else:
            active_policies = tuple(policies)
            if not active_policies or any(
                not isinstance(policy, str) or not policy.strip()
                for policy in active_policies
            ):
                raise ValueError("policies must contain non-empty strings")
            _synchronize(self.extractor.device)
            policy_started = time.perf_counter()
            policy_features = self.extractor.encode(active_policies)
            _synchronize(self.extractor.device)
            policy_encoding_ms = (time.perf_counter() - policy_started) * 1000.0

        _synchronize(self.extractor.device)
        representation_started = time.perf_counter()
        features = self.extractor.encode(texts)
        _synchronize(self.extractor.device)
        representation_ms = (time.perf_counter() - representation_started) * 1000.0

        _synchronize(self.extractor.device)
        head_started = time.perf_counter()
        scores_tensor, matched_indices = score_policy_head(
            self.head,
            features,
            policy_features,
            batch_size=int(self.settings.batch_size),
            device=str(self.settings.device),
        )
        _synchronize(self.extractor.device)
        head_ms = (time.perf_counter() - head_started) * 1000.0

        scores = [float(value) for value in scores_tensor]
        matched = [active_policies[int(index)] for index in matched_indices]
        predictions = [int(score >= self.threshold) for score in scores]
        elapsed_ms = policy_encoding_ms + representation_ms + head_ms
        return (
            predictions,
            scores,
            matched,
            {
                "elapsed_ms": elapsed_ms,
                "latency_ms_per_sample": elapsed_ms / len(texts),
                "representation_inference_ms": representation_ms,
                "policy_encoding_ms": policy_encoding_ms,
                "head_inference_ms": head_ms,
            },
        )


__all__ = [
    "DEFAULT_L1_POLICIES",
    "PolicyHyperNetInferenceEngine",
    "PolicyHyperNetSettings",
]
