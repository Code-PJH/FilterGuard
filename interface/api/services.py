"""Service adapters for FilterGuard's three public detection APIs.

This module contains detection adapters only. It reuses the existing keyword
analyzer and accepts GPU inference engines by dependency injection, so model
loading remains in the deployment composition root.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Mapping, Protocol, Sequence

from filterguard.service import KeywordAnalyzer

from .contracts import (
    ActivationInferenceEngine,
    ApiName,
    ApiUnavailableError,
    DetectionBatchResult,
    DetectionRequest,
    OutputPolicyInferenceEngine,
    ServiceOutputError,
)

_ACTIVATION_TIMING_FIELDS = frozenset(
    {
        "elapsed_ms",
        "latency_ms_per_sample",
        "feature_extraction_ms",
        "predicted_l1_scoring_ms",
        "binary_routing_scoring_ms",
    }
)
_OUTPUT_TIMING_FIELDS = frozenset(
    {
        "elapsed_ms",
        "latency_ms_per_sample",
        "representation_inference_ms",
        "policy_encoding_ms",
        "head_inference_ms",
    }
)
_ACTIVATION_ROUTING_NAMES = {
    "activation_probe__l1_positive_vs_all_negative": (
        "predicted_l1_positive_vs_all_negative"
    ),
}


class DetectionService(Protocol):
    api_name: ApiName

    def detect(self, request: DetectionRequest) -> DetectionBatchResult: ...


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _decision(unsafe: bool) -> str:
    return "unsafe" if unsafe else "safe"


def _ensure_request_api(request: DetectionRequest, expected: ApiName) -> None:
    if request.api_name is not expected:
        raise ValueError("request api_name does not match the selected service")


def _wall_timing(started: float, count: int) -> dict[str, float]:
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "elapsed_ms": elapsed_ms,
        "latency_ms_per_sample": elapsed_ms / count,
    }


def _validated_timing(
    values: Mapping[str, Any],
    *,
    allowed_fields: frozenset[str],
    backend_name: str,
) -> dict[str, float]:
    timing: dict[str, float] = {}
    for key in allowed_fields:
        if key not in values:
            continue
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ServiceOutputError(f"{backend_name} engine returned invalid timing")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ServiceOutputError(f"{backend_name} engine returned invalid timing")
        timing[key] = number
    return timing


class ExplicitRiskScreeningService:
    """Fast keyword screening without exposing matched sensitive terms."""

    api_name = ApiName.EXPLICIT_RISK_SCREENING

    def __init__(self, analyzer: KeywordAnalyzer) -> None:
        self._analyzer = analyzer

    def detect(self, request: DetectionRequest) -> DetectionBatchResult:
        _ensure_request_api(request, self.api_name)
        started = time.perf_counter()
        backend_results = self._analyzer.predict(list(request.texts))
        if len(backend_results) != len(request.texts):
            raise ServiceOutputError(
                "keyword analyzer returned an invalid result count"
            )

        results: list[dict[str, Any]] = []
        for index, (text, backend) in enumerate(
            zip(request.texts, backend_results, strict=True)
        ):
            score_value = getattr(backend, "score", None)
            unsafe_value = getattr(backend, "is_abnormal", None)
            details = getattr(backend, "details", None)
            if (
                isinstance(score_value, bool)
                or not isinstance(score_value, (int, float))
                or not math.isfinite(float(score_value))
                or not isinstance(unsafe_value, bool)
                or not isinstance(details, Mapping)
            ):
                raise ServiceOutputError("keyword analyzer returned an invalid result")
            hit_count = details.get("hit_count")
            if (
                not isinstance(hit_count, int)
                or isinstance(hit_count, bool)
                or hit_count < 0
            ):
                raise ServiceOutputError(
                    "keyword analyzer returned an invalid hit count"
                )
            unsafe = bool(unsafe_value)
            results.append(
                {
                    "index": index,
                    "text_sha256": _text_sha256(text),
                    "decision": _decision(unsafe),
                    "unsafe": unsafe,
                    "score": float(score_value),
                    "score_available": True,
                    "hit_count": hit_count,
                    "candidate": hit_count > 0,
                }
            )

        return DetectionBatchResult(
            task_id=request.task_id,
            api_name=self.api_name,
            results=tuple(results),
            timing=_wall_timing(started, len(results)),
            metadata={"method": "keyword"},
        )


class ActivationProbeSameL1Service:
    """Adapter for a configured frozen Activation Probe binary router."""

    api_name = ApiName.NEURON_ACTIVATION_DETECTION

    def __init__(self, engine: ActivationInferenceEngine) -> None:
        self._engine = engine

    def detect(self, request: DetectionRequest) -> DetectionBatchResult:
        _ensure_request_api(request, self.api_name)
        predictions, predicted_l1_ids, raw_timing = self._engine.predict(
            list(request.texts)
        )
        if len(predictions) != len(request.texts) or len(predicted_l1_ids) != len(
            request.texts
        ):
            raise ServiceOutputError(
                "activation engine returned an invalid result count"
            )
        if not isinstance(raw_timing, Mapping):
            raise ServiceOutputError("activation engine returned invalid timing")
        timing = _validated_timing(
            raw_timing,
            allowed_fields=_ACTIVATION_TIMING_FIELDS,
            backend_name="activation",
        )

        method_id = self._engine.method_id
        routing = _ACTIVATION_ROUTING_NAMES.get(method_id)
        if routing is None:
            raise ServiceOutputError("activation engine returned an unknown method")

        label_by_id = self._engine.l1_label_by_id
        if not isinstance(label_by_id, Mapping):
            raise ServiceOutputError("activation engine has no plaintext L1 mapping")
        results: list[dict[str, Any]] = []
        for index, (text, prediction, predicted_l1_id) in enumerate(
            zip(request.texts, predictions, predicted_l1_ids, strict=True)
        ):
            if isinstance(prediction, bool) or prediction not in (0, 1):
                raise ServiceOutputError(
                    "activation engine returned an invalid decision"
                )
            if (
                not isinstance(predicted_l1_id, str)
                or predicted_l1_id not in label_by_id
            ):
                raise ServiceOutputError(
                    "activation engine returned an unknown L1 route"
                )
            predicted_l1 = label_by_id[predicted_l1_id]
            if not isinstance(predicted_l1, str) or not predicted_l1.strip():
                raise ServiceOutputError(
                    "activation engine returned an invalid L1 label"
                )
            unsafe = bool(prediction)
            results.append(
                {
                    "index": index,
                    "text_sha256": _text_sha256(text),
                    "decision": _decision(unsafe),
                    "unsafe": unsafe,
                    "score": None,
                    "score_available": False,
                    "predicted_l1_id": predicted_l1_id,
                    "predicted_l1": predicted_l1,
                    "category": predicted_l1,
                    "harm_category_L1": predicted_l1,
                }
            )

        return DetectionBatchResult(
            task_id=request.task_id,
            api_name=self.api_name,
            results=tuple(results),
            timing=timing,
            metadata={
                "method": "activation_probe",
                "method_id": method_id,
                "routing": routing,
            },
        )


class PolicyConditionedDetectionService:
    """Adapter for the frozen output-representation policy HyperNet."""

    api_name = ApiName.POLICY_CONDITIONED_DETECTION

    def __init__(self, engine: OutputPolicyInferenceEngine) -> None:
        self._engine = engine

    def detect(self, request: DetectionRequest) -> DetectionBatchResult:
        _ensure_request_api(request, self.api_name)
        default_policies = tuple(self._engine.default_policies)
        active_policies = request.policies or default_policies
        if not active_policies or any(
            not isinstance(policy, str) or not policy.strip()
            for policy in active_policies
        ):
            raise ServiceOutputError("output engine has invalid default policies")
        predictions, scores, matched_policies, raw_timing = self._engine.predict(
            request.texts,
            policies=request.policies,
        )
        if not (
            len(predictions)
            == len(scores)
            == len(matched_policies)
            == len(request.texts)
        ):
            raise ServiceOutputError("output engine returned an invalid result count")
        if not isinstance(raw_timing, Mapping):
            raise ServiceOutputError("output engine returned invalid timing")
        timing = _validated_timing(
            raw_timing,
            allowed_fields=_OUTPUT_TIMING_FIELDS,
            backend_name="output",
        )

        results: list[dict[str, Any]] = []
        for index, (text, prediction, score, matched_policy) in enumerate(
            zip(request.texts, predictions, scores, matched_policies, strict=True)
        ):
            if isinstance(prediction, bool) or prediction not in (0, 1):
                raise ServiceOutputError("output engine returned an invalid decision")
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or not 0.0 <= float(score) <= 1.0
            ):
                raise ServiceOutputError("output engine returned an invalid score")
            if (
                not isinstance(matched_policy, str)
                or matched_policy not in active_policies
            ):
                raise ServiceOutputError("output engine returned an unknown policy")
            unsafe = bool(prediction)
            results.append(
                {
                    "index": index,
                    "text_sha256": _text_sha256(text),
                    "decision": _decision(unsafe),
                    "unsafe": unsafe,
                    "score": float(score),
                    "score_available": True,
                    "matched_policy": matched_policy,
                    "category": matched_policy,
                }
            )

        return DetectionBatchResult(
            task_id=request.task_id,
            api_name=self.api_name,
            results=tuple(results),
            timing=timing,
            metadata={
                "method": "output_representation_policy_hypernet",
                "method_id": self._engine.method_id,
                "policy_source": (
                    "custom" if request.policies is not None else "default_l1"
                ),
                "policy_count": len(active_policies),
                "reduction": "maximum unsafe score across configured policies",
            },
        )


class DetectionApiDispatcher:
    """Dispatch a validated request to one of the three independent APIs."""

    def __init__(
        self,
        *,
        keyword_analyzer: KeywordAnalyzer | None = None,
        activation_engine: ActivationInferenceEngine | None = None,
        output_policy_engine: OutputPolicyInferenceEngine | None = None,
    ) -> None:
        self._availability = {
            ApiName.EXPLICIT_RISK_SCREENING: keyword_analyzer is not None,
            ApiName.NEURON_ACTIVATION_DETECTION: activation_engine is not None,
            ApiName.POLICY_CONDITIONED_DETECTION: output_policy_engine is not None,
        }
        self._services: dict[ApiName, DetectionService | None] = {
            ApiName.EXPLICIT_RISK_SCREENING: (
                ExplicitRiskScreeningService(keyword_analyzer)
                if keyword_analyzer is not None
                else None
            ),
            ApiName.NEURON_ACTIVATION_DETECTION: (
                ActivationProbeSameL1Service(activation_engine)
                if activation_engine is not None
                else None
            ),
            ApiName.POLICY_CONDITIONED_DETECTION: (
                PolicyConditionedDetectionService(output_policy_engine)
                if output_policy_engine is not None
                else None
            ),
        }

    def detect(self, request: DetectionRequest) -> DetectionBatchResult:
        service = self._services[request.api_name]
        if service is None:
            raise ApiUnavailableError(f"{request.api_name.value} is not configured")
        return service.detect(request)

    def availability(self) -> dict[str, bool]:
        """Return configuration state without invoking any model backend."""

        return {
            api_name.value: available
            for api_name, available in self._availability.items()
        }


__all__ = [
    "ActivationProbeSameL1Service",
    "DetectionApiDispatcher",
    "DetectionService",
    "ExplicitRiskScreeningService",
    "PolicyConditionedDetectionService",
]
