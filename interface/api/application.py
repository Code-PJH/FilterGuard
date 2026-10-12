"""Application boundary for the three direct FilterGuard detection APIs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import (
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_MAX_POLICY_CHARS,
    DEFAULT_MAX_TEXT_CHARS,
    ApiName,
    DetectionRequest,
    RequestValidationError,
)
from .services import DetectionApiDispatcher

_SAFE_CORRELATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


@dataclass(frozen=True, slots=True)
class DetectionApiLimits:
    """Limits applied before a request reaches a detection backend."""

    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS
    max_policy_chars: int = DEFAULT_MAX_POLICY_CHARS

    def __post_init__(self) -> None:
        for field_name in ("max_batch_size", "max_text_chars", "max_policy_chars"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")


def success_envelope(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return the stable successful Python API envelope."""

    serialized = dict(data)
    api_name = serialized.pop("api_name")
    correlation = {"task_id": serialized.pop("task_id")}
    response_data = {
        "schema_version": serialized["schema_version"],
        "count": serialized["count"],
        "safe_count": serialized["safe_count"],
        "unsafe_count": serialized["unsafe_count"],
        "results": serialized["results"],
        "timing": serialized["timing"],
        "metadata": serialized.get("metadata", {}),
    }
    if "candidate_indices" in serialized:
        response_data["candidate_indices"] = serialized["candidate_indices"]
    return {
        "status": "success",
        "message": "completed",
        **correlation,
        "api_name": api_name,
        "data": response_data,
        "error": None,
    }


def safe_correlation_fields(payload: object) -> dict[str, str]:
    """Recover one already-valid caller ID for an error response, if possible."""

    if not isinstance(payload, Mapping):
        return {}
    value = payload.get("task_id")
    if not isinstance(value, str) or _SAFE_CORRELATION_ID.fullmatch(value) is None:
        return {}
    return {"task_id": value}


def error_envelope(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    correlation: Mapping[str, str] | None = None,
    api_name: ApiName | None = None,
) -> dict[str, Any]:
    """Return the stable error envelope without implementation details."""

    envelope: dict[str, Any] = {
        "status": "failed",
        "message": message,
        "data": None,
        "error": {"code": code, "message": message, "retryable": retryable},
    }
    if correlation:
        envelope.update(correlation)
    if api_name is not None:
        envelope["api_name"] = api_name.value
    return envelope


class DetectionApiApplication:
    """Method-specific application facade backed by a supplied dispatcher.

    Public callers cannot choose ``api_name``.  Each method injects its fixed
    method identifier only after rejecting caller-supplied ``api_name``.  The
    request contract then enforces the required ``task_id`` together with all
    batch and text constraints.
    """

    def __init__(
        self,
        dispatcher: DetectionApiDispatcher,
        limits: DetectionApiLimits | None = None,
    ) -> None:
        if not isinstance(dispatcher, DetectionApiDispatcher):
            raise TypeError("dispatcher must be a DetectionApiDispatcher")
        self._dispatcher = dispatcher
        self._limits = limits or DetectionApiLimits()

    def explicit_risk_screening(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run the fast explicit-risk keyword screen."""

        return self._execute(ApiName.EXPLICIT_RISK_SCREENING, payload)

    def neuron_activation_detection(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run the initialized predicted-L1 Activation Probe router."""

        return self._execute(ApiName.NEURON_ACTIVATION_DETECTION, payload)

    def policy_conditioned_detection(
        self, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Run the initialized output-representation policy HyperNet."""

        return self._execute(ApiName.POLICY_CONDITIONED_DETECTION, payload)

    def _execute(
        self,
        api_name: ApiName,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise RequestValidationError("invalid_payload", "payload must be a mapping")
        if "api_name" in payload:
            raise RequestValidationError(
                "unknown_fields",
                "api_name is selected by the public function and must not be supplied",
            )

        internal_payload = dict(payload)
        internal_payload["api_name"] = api_name.value
        request = DetectionRequest.from_mapping(
            internal_payload,
            max_batch_size=self._limits.max_batch_size,
            max_text_chars=self._limits.max_text_chars,
            max_policy_chars=self._limits.max_policy_chars,
        )
        result = self._dispatcher.detect(request)
        if result.api_name is not api_name:
            raise RuntimeError("dispatcher returned a result for another API")
        return success_envelope(result.to_dict())


__all__ = [
    "DetectionApiApplication",
    "DetectionApiLimits",
    "error_envelope",
    "safe_correlation_fields",
    "success_envelope",
]
