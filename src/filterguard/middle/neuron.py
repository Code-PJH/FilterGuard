from __future__ import annotations
from typing import Any, Sequence
from filterguard.middle.backbones.qwen3_truncated import (
    make_filterguard_qwen3_model_classes,
)
from filterguard.torchutil import resolve_torch_dtype


def get_transformer_layers(model: Any) -> Any:
    if (
        hasattr(model, "language_model")
        and hasattr(model.language_model, "layers")
        and len(model.language_model.layers) > 0
    ):
        return model.language_model.layers
    if (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and len(model.model.language_model.layers) > 0
    ):
        return model.model.language_model.layers
    if hasattr(model, "layers") and len(model.layers) > 0:
        return model.layers
    if (
        hasattr(model, "model")
        and hasattr(model.model, "layers")
        and len(model.model.layers) > 0
    ):
        return model.model.layers
    raise ValueError(
        "FilterGuard neuron extraction currently supports only Qwen3/Qwen3.5 models."
    )


def move_batch_to_device(batch: dict[str, Any], *, device: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        tensor = value
        if (
            getattr(device, "type", None) == "cuda"
            and getattr(tensor, "device", None) is not None
        ):
            if (
                tensor.device.type == "cpu"
                and hasattr(tensor, "pin_memory")
                and not tensor.is_pinned()
            ):
                tensor = tensor.pin_memory()
            moved[key] = tensor.to(device, non_blocking=True)
        else:
            moved[key] = tensor.to(device)
    return moved


def resolve_attention_implementation(*, model_type: str, device: Any) -> str | None:
    if getattr(device, "type", None) != "cuda":
        return None
    if model_type != "qwen3":
        return None
    try:
        from transformers.utils.import_utils import is_flash_attn_2_available
    except Exception:  # noqa: BLE001
        return None
    return "flash_attention_2" if is_flash_attn_2_available() else None


def load_tokenizer_model(
    *,
    model_id: str,
    trust_remote_code: bool,
    device_str: str,
    dtype_str: str,
    backbone: str,
    backend: str = "transformers",
    feature_layers: Sequence[int] | None = None,
    max_length: int = 256,
    batch_size: int = 30,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoConfig, AutoTokenizer

    if backend == "vllm":
        from filterguard.backbones.vllm_qwen import VllmQwenBackbone, SEARCH_LAYERS

        model = VllmQwenBackbone(
            model_id,
            layers=feature_layers if feature_layers is not None else SEARCH_LAYERS,
            max_length=max_length,
            batch_size=batch_size,
            dtype=dtype_str,
        )
        return (
            torch,
            model.device,
            model.tokenizer,
            model,
            {
                "model_id": str(model_id),
                "backbone": backbone,
                "backend": backend,
                "device": str(model.device),
                "dtype": dtype_str,
                "model_type": "qwen3",
            },
        )
    if backend != "transformers":
        raise ValueError("backend must be transformers or vllm")

    if device_str == "auto":
        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
    else:
        device = torch.device(device_str)
    dtype = resolve_torch_dtype(
        torch=torch, device=device, dtype=dtype_str, arg_name="--dtype"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, use_fast=True, trust_remote_code=trust_remote_code
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if backbone not in {"base", "causal_lm"}:
        raise ValueError("--backbone must be one of: base, causal_lm")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model_type = str(getattr(config, "model_type", ""))
    attn_implementation = resolve_attention_implementation(
        model_type=model_type, device=device
    )
    if model_type == "qwen3":
        FilterGuardQwen3Model, FilterGuardQwen3ForCausalLM = (
            make_filterguard_qwen3_model_classes()
        )
        model_cls = (
            FilterGuardQwen3Model if backbone == "base" else FilterGuardQwen3ForCausalLM
        )
    else:
        raise ValueError(
            f"FilterGuard activation extraction supports Qwen3; got {model_type!r}"
        )
    from_pretrained_kwargs = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": trust_remote_code,
    }
    if attn_implementation is not None:
        from_pretrained_kwargs["attn_implementation"] = attn_implementation
    model = model_cls.from_pretrained(model_id, **from_pretrained_kwargs)
    if getattr(getattr(model, "config", None), "use_cache", None) is not None:
        model.config.use_cache = False
    model.eval()
    model.to(device)

    info = {
        "model_id": str(model_id),
        "backbone": str(backbone),
        "backend": backend,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "model_type": model_type,
        "attn_implementation": attn_implementation
        or str(getattr(getattr(model, "config", None), "_attn_implementation", "")),
    }
    return torch, device, tokenizer, model, info
