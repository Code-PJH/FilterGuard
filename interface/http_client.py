"""Python client for FilterGuard HTTP APIs"""

from __future__ import annotations

import json
import math
from http.client import HTTPException
from typing import Any, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

_base_url: str | None = None
_timeout: float = 120.0


def initialize(base_url: str, *, timeout: float = 120.0) -> None:
    """Configure the server URL and request timeout in seconds"""
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "base_url must be an HTTP(S) server URL without a query or fragment"
        )
    timeout = float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    global _base_url, _timeout
    _base_url, _timeout = base_url.rstrip("/"), timeout


def _failure(api_name, task_id, code, message, *, retryable=False):
    return {
        "status": "failed",
        "message": message,
        "task_id": task_id,
        "api_name": api_name,
        "data": None,
        "error": {"code": code, "message": message, "retryable": retryable},
    }


def _call(api_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    base_url, timeout = _base_url, _timeout
    task_id = payload.get("task_id")
    if base_url is None:
        return _failure(
            api_name,
            task_id,
            "client_not_initialized",
            "call initialize(base_url) first",
        )
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        return _failure(
            api_name, task_id, "invalid_request", "request must be JSON serializable"
        )
    request = Request(
        f"{base_url}/api/{api_name}",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        try:
            response = urlopen(request, timeout=timeout)
        except HTTPError as exc:
            response = (
                exc  # API validation failures also carry the standard result envelope.
            )
        with response:
            status = response.code
            raw = response.read()
    except (TimeoutError, URLError, OSError, HTTPException) as exc:
        timed_out = isinstance(exc, TimeoutError) or isinstance(
            getattr(exc, "reason", None), TimeoutError
        )
        return _failure(
            api_name,
            task_id,
            "request_timeout" if timed_out else "connection_error",
            (
                "HTTP request timed out"
                if timed_out
                else "could not connect to FilterGuard"
            ),
            retryable=True,
        )
    try:
        result = json.loads(raw)
    except (ValueError, UnicodeError):
        result = None
    if (
        isinstance(result, dict)
        and result.get("status") in ("success", "failed")
        and result.get("api_name") == api_name
        and "data" in result
        and "error" in result
        and (status < 400 or result["status"] == "failed")
    ):
        return result
    if status >= 400:
        return _failure(
            api_name,
            task_id,
            "http_error",
            f"HTTP service returned status {status}",
            retryable=status == 429 or status >= 500,
        )
    return _failure(
        api_name,
        task_id,
        "invalid_response",
        "service returned an invalid API response",
    )


def explicit_risk_screening(task_id: str, texts: Sequence[str]) -> dict[str, Any]:
    """Screen texts using the server's configured keyword rules."""
    return _call("explicit_risk_screening", {"task_id": task_id, "texts": texts})


def neuron_activation_detection(task_id: str, texts: Sequence[str]) -> dict[str, Any]:
    """Run the server's configured Activation Probe."""
    return _call("neuron_activation_detection", {"task_id": task_id, "texts": texts})


def policy_conditioned_detection(
    task_id: str,
    texts: Sequence[str],
    policies: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run Policy HyperNet with default policies or the supplied policy strings."""
    payload = {"task_id": task_id, "texts": texts}
    if policies is not None:
        payload["policies"] = policies
    return _call("policy_conditioned_detection", payload)


__all__ = [
    "initialize",
    "explicit_risk_screening",
    "neuron_activation_detection",
    "policy_conditioned_detection",
]
