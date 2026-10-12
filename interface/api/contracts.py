"""Transport-neutral contracts for the three independent detection APIs.

Requests contain raw text because inference requires it.  Results are designed
for persistence and deliberately contain only stable text hashes and structured
decisions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

SCHEMA_VERSION = "1.0"
DEFAULT_MAX_BATCH_SIZE = 30
DEFAULT_MAX_TEXT_CHARS = 32_768
DEFAULT_MAX_POLICY_CHARS = 8_192
DEFAULT_MAX_POLICY_COUNT = 30

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_REQUEST_FIELDS = frozenset({"task_id", "api_name", "texts", "policies"})
_REQUIRED_REQUEST_FIELDS = frozenset({"task_id", "api_name", "texts"})


class ApiName(str, Enum):
    """Stable public identifiers; changing these values is a breaking change."""

    EXPLICIT_RISK_SCREENING = "explicit_risk_screening"
    NEURON_ACTIVATION_DETECTION = "neuron_activation_detection"
    POLICY_CONDITIONED_DETECTION = "policy_conditioned_detection"


class ActivationMethod(str, Enum):
    """Public, IDE-discoverable Activation Probe router choices."""

    PREDICTED_L1_POSITIVE_VS_ALL_NEGATIVE = "predicted_l1_positive_vs_all_negative"


DEFAULT_ACTIVATION_METHOD = ActivationMethod.PREDICTED_L1_POSITIVE_VS_ALL_NEGATIVE


class RequestValidationError(ValueError):
    """A caller-visible request validation failure with a stable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ApiUnavailableError(RuntimeError):
    """The selected API has no configured production implementation."""

    code = "api_unavailable"


class ServiceOutputError(RuntimeError):
    """A backend violated its adapter contract; details must stay internal."""

    code = "invalid_service_output"


def _validate_limit(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_identifier(name: str, value: object) -> str:
    if not isinstance(value, str) or _TASK_ID_RE.fullmatch(value) is None:
        raise RequestValidationError(
            "invalid_identifier",
            f"{name} must match the documented ASCII identifier format",
        )
    return value


@dataclass(frozen=True, slots=True)
class DetectionRequest:
    """One immutable invocation of exactly one detection API."""

    task_id: str
    api_name: ApiName
    texts: tuple[str, ...]
    policies: tuple[str, ...] | None = None

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, Any],
        *,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        max_policy_chars: int = DEFAULT_MAX_POLICY_CHARS,
        max_policy_count: int = DEFAULT_MAX_POLICY_COUNT,
    ) -> "DetectionRequest":
        """Strictly parse a JSON-object-like mapping.

        No arbitrary method options are accepted.  Consequently callers cannot
        provide labels, true L1 routes, thresholds, model paths, or artifact
        paths through this public boundary.
        """

        max_batch_size = _validate_limit("max_batch_size", max_batch_size)
        max_text_chars = _validate_limit("max_text_chars", max_text_chars)
        max_policy_chars = _validate_limit("max_policy_chars", max_policy_chars)
        max_policy_count = _validate_limit("max_policy_count", max_policy_count)
        if not isinstance(payload, Mapping):
            raise RequestValidationError("invalid_payload", "payload must be a mapping")

        keys = set(payload)
        if not all(isinstance(key, str) for key in keys):
            raise RequestValidationError(
                "invalid_fields", "request field names must be strings"
            )
        if keys - _REQUEST_FIELDS:
            raise RequestValidationError(
                "unknown_fields", "request contains unsupported fields"
            )
        if _REQUIRED_REQUEST_FIELDS - keys:
            raise RequestValidationError(
                "missing_fields", "request is missing required fields"
            )

        task_id = _validate_identifier("task_id", payload["task_id"])

        raw_api_name = payload["api_name"]
        if not isinstance(raw_api_name, str):
            raise RequestValidationError(
                "invalid_api_name", "api_name must be a string"
            )
        try:
            api_name = ApiName(raw_api_name)
        except ValueError as exc:
            raise RequestValidationError(
                "invalid_api_name", "unsupported api_name"
            ) from exc

        raw_texts = payload["texts"]
        if isinstance(raw_texts, (str, bytes)) or not isinstance(raw_texts, Sequence):
            raise RequestValidationError(
                "invalid_texts", "texts must be an array of strings"
            )
        if not 1 <= len(raw_texts) <= max_batch_size:
            raise RequestValidationError(
                "invalid_batch_size", "texts batch size is out of range"
            )
        texts: list[str] = []
        for value in raw_texts:
            if not isinstance(value, str):
                raise RequestValidationError(
                    "invalid_text", "each text must be a string"
                )
            if not value.strip() or len(value) > max_text_chars:
                raise RequestValidationError(
                    "invalid_text_length", "text length is out of range"
                )
            texts.append(value)

        if (
            "policies" in payload
            and api_name is not ApiName.POLICY_CONDITIONED_DETECTION
        ):
            raise RequestValidationError(
                "unsupported_policies",
                "policies are supported only by policy_conditioned_detection",
            )
        raw_policies = payload.get("policies")
        policies: tuple[str, ...] | None = None
        if raw_policies is not None:
            if isinstance(raw_policies, (str, bytes)) or not isinstance(
                raw_policies, Sequence
            ):
                raise RequestValidationError(
                    "invalid_policies", "policies must be an array of strings"
                )
            if not 1 <= len(raw_policies) <= max_policy_count:
                raise RequestValidationError(
                    "invalid_policy_count", "policy count is out of range"
                )
            parsed_policies: list[str] = []
            for value in raw_policies:
                if not isinstance(value, str):
                    raise RequestValidationError(
                        "invalid_policy", "each policy must be a string"
                    )
                if not value.strip() or len(value) > max_policy_chars:
                    raise RequestValidationError(
                        "invalid_policy_length", "policy length is out of range"
                    )
                parsed_policies.append(value)
            policies = tuple(parsed_policies)

        return cls(
            task_id=task_id,
            api_name=api_name,
            texts=tuple(texts),
            policies=policies,
        )


@runtime_checkable
class ActivationInferenceEngine(Protocol):
    """Minimal boundary implemented by the deployed predicted-L1 engine."""

    l1_label_by_id: Mapping[str, str]
    method_id: str

    def predict(
        self,
        texts: list[str],
    ) -> tuple[Sequence[int], Sequence[str], Mapping[str, float]]: ...


@runtime_checkable
class OutputPolicyInferenceEngine(Protocol):
    """Minimal boundary implemented by the frozen policy HyperNet engine."""

    method_id: str
    default_policies: Sequence[str]

    def predict(
        self,
        texts: Sequence[str],
        *,
        policies: Sequence[str] | None = None,
    ) -> tuple[Sequence[int], Sequence[float], Sequence[str], Mapping[str, float]]: ...


@dataclass(frozen=True, slots=True)
class DetectionBatchResult:
    """Persistence-safe public result that never contains request text."""

    task_id: str
    api_name: ApiName
    results: tuple[Mapping[str, Any], ...]
    timing: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_identifier("task_id", self.task_id)
        if not isinstance(self.api_name, ApiName):
            raise TypeError("api_name must be an ApiName")
        results = tuple(self.results)
        if any(not isinstance(item, Mapping) for item in results):
            raise TypeError("results must contain only mappings")
        object.__setattr__(self, "results", results)

    def to_dict(self) -> dict[str, Any]:
        serialized_results = [dict(item) for item in self.results]
        unsafe_count = sum(bool(item.get("unsafe")) for item in serialized_results)
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "api_name": self.api_name.value,
            "count": len(serialized_results),
            "safe_count": len(serialized_results) - unsafe_count,
            "unsafe_count": unsafe_count,
            "results": serialized_results,
            "timing": {key: float(value) for key, value in self.timing.items()},
        }
        if self.api_name is ApiName.EXPLICIT_RISK_SCREENING:
            payload["candidate_indices"] = [
                int(item["index"])
                for item in serialized_results
                if bool(item.get("candidate"))
            ]
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


__all__ = [
    "ActivationInferenceEngine",
    "ActivationMethod",
    "ApiName",
    "ApiUnavailableError",
    "DEFAULT_MAX_BATCH_SIZE",
    "DEFAULT_ACTIVATION_METHOD",
    "DEFAULT_MAX_POLICY_CHARS",
    "DEFAULT_MAX_POLICY_COUNT",
    "DEFAULT_MAX_TEXT_CHARS",
    "DetectionBatchResult",
    "DetectionRequest",
    "OutputPolicyInferenceEngine",
    "RequestValidationError",
    "SCHEMA_VERSION",
    "ServiceOutputError",
]
