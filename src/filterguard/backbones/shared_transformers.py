"""Process-local ownership of reusable Qwen3 Transformers weights."""

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any


@dataclass
class TransformersBackbone:
    model: Any
    device: Any
    dtype: Any
    model_info: dict[str, Any]
    lock: Any


def _load_model(model_id, kwargs):
    from filterguard.middle.backbones.qwen3_truncated import (
        make_filterguard_qwen3_model_classes,
    )

    model_type, _ = make_filterguard_qwen3_model_classes()
    return model_type.from_pretrained(model_id, **kwargs)


class TransformersBackbonePool:
    """Own compatible models for one API runtime; tokenizers remain per detector."""

    def __init__(self):
        self._models: dict[tuple, TransformersBackbone] = {}
        self._lock = threading.RLock()

    def acquire(
        self,
        model_id,
        *,
        device="auto",
        dtype="auto",
        revision=None,
        trust_remote_code=False,
        attn_implementation=None,
    ):
        import torch
        from filterguard.torchutil import resolve_torch_dtype

        local_path = Path(model_id).expanduser()
        path = str(local_path.resolve()) if local_path.exists() else str(model_id)
        resolved_device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        if resolved_device.type == "cuda" and resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        resolved_dtype = resolve_torch_dtype(
            torch=torch, device=resolved_device, dtype=dtype, arg_name="dtype"
        )
        # Qwen3's standard Transformers attention backend is SDPA.
        attention = attn_implementation or "sdpa"
        key = (
            path,
            revision,
            str(resolved_device),
            resolved_dtype,
            attention,
            trust_remote_code,
        )
        with self._lock:
            if key not in self._models:
                model = _load_model(
                    path,
                    {
                        "revision": revision,
                        "trust_remote_code": trust_remote_code,
                        "torch_dtype": resolved_dtype,
                        "low_cpu_mem_usage": True,
                        "attn_implementation": attention,
                    },
                )
                model.config.use_cache = False
                model.eval().requires_grad_(False).to(resolved_device)
                self._models[key] = TransformersBackbone(
                    model=model,
                    device=resolved_device,
                    dtype=resolved_dtype,
                    model_info={
                        "model_id": path,
                        "backbone": "base",
                        "backend": "transformers",
                        "device": str(resolved_device),
                        "dtype": str(resolved_dtype).replace("torch.", ""),
                        "model_type": "qwen3",
                        "attn_implementation": attention,
                    },
                    lock=threading.RLock(),
                )
            return self._models[key]
