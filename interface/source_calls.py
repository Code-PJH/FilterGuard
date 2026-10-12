"""CLI/HTTP calls into the public Python API."""

from threading import Lock
from interface.api import python_api

SOURCE_METHODS = {"activation_probe", "policy_hypernet"}
_lock = Lock()


def initialize(args, methods):
    if not SOURCE_METHODS.intersection(methods):
        return
    if not args.model_id:
        raise ValueError("--model-id or FILTERGUARD_MODEL_ID is required")
    python_api.initialize(
        backbone_model_path=args.model_id if "activation_probe" in methods else None,
        model_bundle_root=args.artifact_root,
        activation_method=args.activation_method,
        output_backbone_model_path=(
            args.model_id if "policy_hypernet" in methods else None
        ),
        output_artifact_path=args.output_artifact,
        output_batch_size=args.batch_size,
        device=args.device,
        dtype=args.dtype,
        backend=args.backend,
    )


def detect(method, texts, *, task_id="transport", policies=None):
    with _lock:
        if method == "activation_probe":
            if policies is not None:
                raise ValueError("policies requires policy_hypernet")
            return python_api.neuron_activation_detection(task_id, texts)
        if method == "policy_hypernet":
            return python_api.policy_conditioned_detection(
                task_id, texts, policies=policies
            )
    raise ValueError("unsupported source API method")
