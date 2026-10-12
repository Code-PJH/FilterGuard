"""In-process Python facade for FilterGuard's three detection APIs.

This module is deliberately transport-free.  It owns one process-local runtime
and reuses its keyword analyzer and optional GPU inference engines across
calls. Call :func:`initialize` before the first detection when Activation Probe
or policy-conditioned output detection is required; keyword
screening can initialize itself with the repository's bundled rules.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Sequence

from .application import (
    DetectionApiApplication,
    DetectionApiLimits,
    error_envelope,
    safe_correlation_fields,
)
from .contracts import (
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_ACTIVATION_METHOD,
    ActivationInferenceEngine,
    ActivationMethod,
    ApiName,
    ApiUnavailableError,
    DetectionRequest,
    OutputPolicyInferenceEngine,
    RequestValidationError,
    ServiceOutputError,
)
from .services import DetectionApiDispatcher

_DEFAULT_RULES_PACKAGE = "filterguard.input_side"
_DEFAULT_RULES_RESOURCE = "resources/keyword_rules_base.json"
_DEFAULT_ACTIVATION_BUNDLE = (
    Path(__file__).resolve().parents[2] / "Models" / "activation_probe"
)
_DEFAULT_OUTPUT_ARTIFACT = (
    Path(__file__).resolve().parents[2]
    / "Models"
    / "policy_hypernet"
    / "output_representation__policy_hypernet_artifact.pt"
)
_SUPPORTED_DTYPES = frozenset({"artifact", "auto", "fp16", "bf16", "fp32"})
_ACTIVATION_METHOD_IDS = {
    ActivationMethod.PREDICTED_L1_POSITIVE_VS_ALL_NEGATIVE: (
        "activation_probe__l1_positive_vs_all_negative"
    ),
}


@dataclass(frozen=True, slots=True)
class _ActivationConfig:
    backbone_model_path: str
    model_bundle_root: str | None
    device: str
    dtype: str
    activation_method: ActivationMethod = DEFAULT_ACTIVATION_METHOD
    backend: str = "transformers"


@dataclass(frozen=True, slots=True)
class _OutputPolicyConfig:
    backbone_model_path: str
    artifact_path: str
    device: str
    dtype: str
    batch_size: int
    backend: str = "transformers"


@dataclass(slots=True)
class _Runtime:
    backbone_pool: Any | None = None
    keyword_analyzer: Any | None = None
    activation_engine: ActivationInferenceEngine | None = None
    activation_config: _ActivationConfig | None = None
    output_policy_engine: OutputPolicyInferenceEngine | None = None
    output_policy_config: _OutputPolicyConfig | None = None
    application: DetectionApiApplication | None = None


_runtime_lock = threading.RLock()
_runtime: _Runtime | None = None


def _backbone_pool(runtime: _Runtime):
    if runtime.backbone_pool is None:
        from filterguard.backbones.shared_transformers import TransformersBackbonePool

        runtime.backbone_pool = TransformersBackbonePool()
    return runtime.backbone_pool


def _load_default_keyword_analyzer() -> Any:
    from filterguard.service import load_keyword_analyzer

    bundled = resources.files(_DEFAULT_RULES_PACKAGE).joinpath(_DEFAULT_RULES_RESOURCE)
    if not bundled.is_file():
        raise FileNotFoundError("bundled keyword rules resource is missing")
    with resources.as_file(bundled) as bundled_path:
        return load_keyword_analyzer(
            rules_config=str(bundled_path),
            no_base_rules=False,
            threshold=1,
        )


def _load_activation_engine(
    config: _ActivationConfig,
    *,
    backbone_pool=None,
) -> ActivationInferenceEngine:
    # The reusable engine is instantiated directly and kept process-local.
    from filterguard.middle.inference.activation_probe import (
        ActivationProbeEngine,
        ActivationProbeSettings,
    )

    settings = ActivationProbeSettings(
        artifact_root=config.model_bundle_root,
        model_id=config.backbone_model_path,
        method_id=_ACTIVATION_METHOD_IDS[config.activation_method],
        backend=config.backend,
        device=config.device,
        dtype=config.dtype,
    )
    return ActivationProbeEngine(settings, backbone_pool=backbone_pool)


def _load_output_policy_engine(
    config: _OutputPolicyConfig,
    *,
    backbone=None,
    backbone_pool=None,
) -> OutputPolicyInferenceEngine:
    from filterguard.output_side.inference import (
        PolicyHyperNetInferenceEngine,
        PolicyHyperNetSettings,
    )

    return PolicyHyperNetInferenceEngine(
        PolicyHyperNetSettings(
            artifact_path=config.artifact_path,
            model_id=config.backbone_model_path,
            device=config.device,
            dtype=config.dtype,
            batch_size=config.batch_size,
            backend=config.backend,
        ),
        backbone=backbone,
        backbone_pool=backbone_pool,
    )


def _configured_backbone_path(explicit: str | os.PathLike[str] | None) -> str | None:
    if explicit is not None:
        value = os.fspath(explicit).strip()
        if not value:
            raise ValueError("backbone_model_path must not be empty")
        return value
    value = os.environ.get("FILTERGUARD_MODEL_ID") or os.environ.get(
        "BACKBONE_MODEL_ID"
    )
    return value.strip() if value and value.strip() else None


def _configured_bundle_root(explicit: str | os.PathLike[str] | None) -> str | None:
    if explicit is not None:
        value = os.fspath(explicit).strip()
        if not value:
            raise ValueError("model_bundle_root must not be empty")
        return value
    value = os.environ.get("FILTERGUARD_MODEL_BUNDLE_ROOT") or os.environ.get(
        "MODEL_BUNDLE_ROOT"
    )
    if value and value.strip():
        return value.strip()
    return str(_DEFAULT_ACTIVATION_BUNDLE)


def _configured_output_backbone_path(
    explicit: str | os.PathLike[str] | None,
) -> str | None:
    if explicit is not None:
        value = os.fspath(explicit).strip()
        if not value:
            raise ValueError("output_backbone_model_path must not be empty")
        return value
    value = os.environ.get("FILTERGUARD_OUTPUT_MODEL_ID")
    return value.strip() if value and value.strip() else None


def _configured_output_artifact_path(
    explicit: str | os.PathLike[str] | None,
) -> str:
    if explicit is not None:
        value = os.fspath(explicit).strip()
        if not value:
            raise ValueError("output_artifact_path must not be empty")
        return value
    value = os.environ.get("FILTERGUARD_OUTPUT_ARTIFACT")
    if value and value.strip():
        return value.strip()
    return str(_DEFAULT_OUTPUT_ARTIFACT)


def _activation_config(
    *,
    backbone_model_path: str | os.PathLike[str] | None,
    model_bundle_root: str | os.PathLike[str] | None,
    device: str,
    dtype: str,
    activation_method: ActivationMethod | str,
    backend: str = "transformers",
) -> _ActivationConfig | None:
    try:
        normalized_method = ActivationMethod(activation_method)
    except (TypeError, ValueError) as error:
        raise ValueError("unsupported activation_method") from error
    resolved_backbone = _configured_backbone_path(backbone_model_path)
    if resolved_backbone is None:
        if model_bundle_root is not None:
            raise ValueError("model_bundle_root requires backbone_model_path")
        return None
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError("unsupported dtype")
    return _ActivationConfig(
        backbone_model_path=str(Path(resolved_backbone).expanduser()),
        model_bundle_root=_configured_bundle_root(model_bundle_root),
        device=device.strip(),
        dtype=dtype,
        activation_method=normalized_method,
        backend=backend,
    )


def _output_policy_config(
    *,
    backbone_model_path: str | os.PathLike[str] | None,
    artifact_path: str | os.PathLike[str] | None,
    device: str,
    dtype: str,
    batch_size: int,
    backend: str = "transformers",
) -> _OutputPolicyConfig | None:
    resolved_backbone = _configured_output_backbone_path(backbone_model_path)
    if resolved_backbone is None:
        if artifact_path is not None:
            raise ValueError("output_artifact_path requires output_backbone_model_path")
        return None
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError("unsupported dtype")
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or not 1 <= batch_size <= 30
    ):
        raise ValueError("output_batch_size must be in [1, 30]")
    return _OutputPolicyConfig(
        backbone_model_path=str(Path(resolved_backbone).expanduser()),
        artifact_path=str(
            Path(_configured_output_artifact_path(artifact_path)).expanduser()
        ),
        device=device.strip(),
        dtype=dtype,
        batch_size=batch_size,
        backend=backend,
    )


def _compose_application(runtime: _Runtime) -> DetectionApiApplication:
    return DetectionApiApplication(
        DetectionApiDispatcher(
            keyword_analyzer=runtime.keyword_analyzer,
            activation_engine=runtime.activation_engine,
            output_policy_engine=runtime.output_policy_engine,
        ),
        DetectionApiLimits(max_batch_size=DEFAULT_MAX_BATCH_SIZE),
    )


def initialize(
    *,
    backbone_model_path: str | os.PathLike[str] | None = None,
    model_bundle_root: str | os.PathLike[str] | None = None,
    device: str = "auto",
    dtype: str = "artifact",
    activation_method: ActivationMethod | str = DEFAULT_ACTIVATION_METHOD,
    output_backbone_model_path: str | os.PathLike[str] | None = None,
    output_artifact_path: str | os.PathLike[str] | None = None,
    output_batch_size: int = 30,
    backend: str = "transformers",
) -> None:
    """Initialize and retain the process-local detection runtime.

    The bundled keyword analyzer is loaded lazily by its own detection
    function. Activation Probe is enabled when ``backbone_model_path`` is
    supplied, or when
    ``FILTERGUARD_MODEL_ID``/``BACKBONE_MODEL_ID`` is set.  Its frozen heads
    default to the
    ``Models/activation_probe``
    bundle; ``model_bundle_root`` or the corresponding environment variable
    may override that location.
    ``activation_method`` selects one frozen Activation Probe router and
    defaults to
    ``ActivationMethod.PREDICTED_L1_POSITIVE_VS_ALL_NEGATIVE``. This
    source-level API validates paths and artifact schemas but does not require
    SHA manifests or hash the backbone directory during initialization.

    Repeated calls with the same configuration reuse already loaded objects.
    ``output_backbone_model_path`` enables the policy-conditioned output-side
    API. Its head defaults to
    ``Models/output_side_policy_hypernet_l1/output_representation__policy_hypernet_artifact.pt``.

    A process cannot silently swap a loaded backbone or output-side artifact;
    start a new process for a different configuration.
    """

    global _runtime

    if backend not in {"transformers", "vllm"}:
        raise ValueError("backend must be transformers or vllm")

    requested_activation = _activation_config(
        backbone_model_path=backbone_model_path,
        model_bundle_root=model_bundle_root,
        device=device,
        dtype=dtype,
        activation_method=activation_method,
        backend=backend,
    )
    requested_output = _output_policy_config(
        backbone_model_path=output_backbone_model_path,
        artifact_path=output_artifact_path,
        device=device,
        dtype=dtype,
        batch_size=output_batch_size,
        backend=backend,
    )
    with _runtime_lock:
        if _runtime is None:
            _runtime = _Runtime()

        runtime = _runtime
        pool = _backbone_pool(runtime) if backend == "transformers" else None
        changed = runtime.application is None
        if requested_activation is not None:
            if runtime.activation_engine is None:
                runtime.activation_engine = _load_activation_engine(
                    requested_activation,
                    backbone_pool=pool,
                )
                runtime.activation_config = requested_activation
                changed = True
            elif runtime.activation_config != requested_activation:
                raise RuntimeError(
                    "activation runtime is already initialized with another configuration"
                )

        if requested_output is not None:
            if runtime.output_policy_engine is None:
                shared = None
                if (
                    backend == "vllm"
                    and runtime.activation_engine is not None
                    and runtime.activation_config is not None
                    and Path(runtime.activation_config.backbone_model_path).resolve()
                    == Path(requested_output.backbone_model_path).resolve()
                    and runtime.activation_config.dtype == requested_output.dtype
                ):
                    shared = runtime.activation_engine.model
                runtime.output_policy_engine = _load_output_policy_engine(
                    requested_output,
                    backbone=shared,
                    backbone_pool=pool,
                )
                runtime.output_policy_config = requested_output
                changed = True
            elif runtime.output_policy_config != requested_output:
                raise RuntimeError(
                    "output-policy runtime is already initialized with another configuration"
                )

        if changed:
            runtime.application = _compose_application(runtime)


def _application(api_name: ApiName) -> DetectionApiApplication:
    """Initialize only the requested backend and return the shared facade.

    Backends remain independent: a keyword-resource failure cannot block an
    already configured GPU backend. Environment-based initialization is
    retried after a transient failure.
    """

    global _runtime

    with _runtime_lock:
        if _runtime is None:
            _runtime = _Runtime()
        runtime = _runtime
        changed = runtime.application is None

        if (
            api_name is ApiName.EXPLICIT_RISK_SCREENING
            and runtime.keyword_analyzer is None
        ):
            runtime.keyword_analyzer = _load_default_keyword_analyzer()
            changed = True

        if (
            api_name is ApiName.NEURON_ACTIVATION_DETECTION
            and runtime.activation_engine is None
        ):
            requested_activation = _activation_config(
                backbone_model_path=None,
                model_bundle_root=None,
                device="auto",
                dtype="artifact",
                activation_method=DEFAULT_ACTIVATION_METHOD,
            )
            if requested_activation is not None:
                runtime.activation_engine = _load_activation_engine(
                    requested_activation,
                    backbone_pool=_backbone_pool(runtime),
                )
                runtime.activation_config = requested_activation
                changed = True

        if (
            api_name is ApiName.POLICY_CONDITIONED_DETECTION
            and runtime.output_policy_engine is None
        ):
            requested_output = _output_policy_config(
                backbone_model_path=None,
                artifact_path=None,
                device="auto",
                dtype="artifact",
                batch_size=30,
            )
            if requested_output is not None:
                runtime.output_policy_engine = _load_output_policy_engine(
                    requested_output,
                    backbone_pool=_backbone_pool(runtime),
                )
                runtime.output_policy_config = requested_output
                changed = True

        if changed:
            runtime.application = _compose_application(runtime)
        if runtime.application is None:  # pragma: no cover
            raise RuntimeError("detection runtime initialization failed")
        return runtime.application


def _failed_result(
    api_name: ApiName,
    payload: object,
    operation: Any,
) -> dict[str, Any]:
    try:
        return operation(payload)
    except RequestValidationError as exc:
        return error_envelope(
            exc.code,
            str(exc),
            correlation=safe_correlation_fields(payload),
            api_name=api_name,
        )
    except ApiUnavailableError:
        return error_envelope(
            "api_unavailable",
            "requested API is not configured",
            correlation=safe_correlation_fields(payload),
            api_name=api_name,
        )
    except ServiceOutputError:
        return error_envelope(
            "service_error",
            "service operation failed",
            correlation=safe_correlation_fields(payload),
            api_name=api_name,
        )
    except Exception:
        return error_envelope(
            "service_error",
            "service operation failed",
            retryable=True,
            correlation=safe_correlation_fields(payload),
            api_name=api_name,
        )


def _invoke(
    api_name: ApiName, payload: dict[str, Any], method_name: str
) -> dict[str, Any]:
    try:
        DetectionRequest.from_mapping({**payload, "api_name": api_name.value})
    except RequestValidationError as exc:
        return error_envelope(
            exc.code,
            str(exc),
            correlation=safe_correlation_fields(payload),
            api_name=api_name,
        )
    try:
        application = _application(api_name)
    except Exception:
        return error_envelope(
            "service_error",
            "service initialization failed",
            retryable=True,
            correlation=safe_correlation_fields(payload),
            api_name=api_name,
        )
    return _failed_result(api_name, payload, getattr(application, method_name))


def explicit_risk_screening(
    task_id: str,
    texts: Sequence[str],
) -> dict[str, Any]:
    """Synchronously screen one ordered batch with the bundled keyword rules."""

    return _invoke(
        ApiName.EXPLICIT_RISK_SCREENING,
        {"task_id": task_id, "texts": texts},
        "explicit_risk_screening",
    )


def neuron_activation_detection(
    task_id: str,
    texts: Sequence[str],
) -> dict[str, Any]:
    """Synchronously run the initialized predicted-L1 Activation Probe."""

    return _invoke(
        ApiName.NEURON_ACTIVATION_DETECTION,
        {"task_id": task_id, "texts": texts},
        "neuron_activation_detection",
    )


def policy_conditioned_detection(
    task_id: str,
    texts: Sequence[str],
    policies: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the policy-conditioned output-representation HyperNet."""

    payload: dict[str, Any] = {"task_id": task_id, "texts": texts}
    if policies is not None:
        payload["policies"] = policies
    return _invoke(
        ApiName.POLICY_CONDITIONED_DETECTION,
        payload,
        "policy_conditioned_detection",
    )


__all__ = [
    "explicit_risk_screening",
    "initialize",
    "neuron_activation_detection",
    "policy_conditioned_detection",
]
