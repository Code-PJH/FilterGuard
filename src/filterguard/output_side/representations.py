"""Frozen-backbone output representations for output-side filtering.

The public extractor returns only normalized tensors.  Dataset text is kept in
memory for tokenization and is never included in the representation cache.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import nullcontext
import math
from typing import Callable, Sequence


@dataclass(frozen=True)
class OutputRepresentationConfig:
    model_id: str
    revision: str | None = None
    max_length: int = 256
    pooling: str = "last_token"
    last_k_tokens: int = 4
    batch_size: int = 30
    device: str = "auto"
    dtype: str = "auto"
    trust_remote_code: bool = False
    backend: str = "transformers"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def pool_final_hidden_state(
    hidden_state, attention_mask, *, pooling: str, last_k_tokens: int
):
    """Pool ``[batch, tokens, hidden]`` without assuming a padding side."""

    import torch

    if hidden_state.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("hidden_state and attention_mask must be rank 3 and rank 2")
    if hidden_state.shape[:2] != attention_mask.shape:
        raise ValueError("hidden_state/token mask shape mismatch")
    if not bool(torch.all(attention_mask.sum(dim=1) > 0)):
        raise ValueError("every sequence must contain at least one active token")

    active = attention_mask.to(dtype=torch.bool)
    positions = torch.arange(active.shape[1], device=active.device).unsqueeze(0)
    last_positions = positions.masked_fill(~active, -1).max(dim=1).values
    rows = torch.arange(hidden_state.shape[0], device=hidden_state.device)

    if pooling == "last_token":
        return hidden_state[rows, last_positions]
    if pooling != "last_k_mean":
        raise ValueError("pooling must be one of: last_token, last_k_mean")
    if int(last_k_tokens) <= 0:
        raise ValueError("last_k_tokens must be positive")

    lower = (last_positions - int(last_k_tokens) + 1).clamp_min(0).unsqueeze(1)
    selected = (
        active & (positions >= lower) & (positions <= last_positions.unsqueeze(1))
    )
    weights = selected.to(dtype=hidden_state.dtype).unsqueeze(-1)
    return (hidden_state * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


def normalize_feature_blocks(features, *, eps: float = 1e-6):
    """Match the activation-probe block normalization convention exactly.

    Each ``[hidden]`` layer/token-group block is independently L2-normalized,
    all blocks are divided by ``sqrt(block_count)``, and the result is
    flattened. A rank-2 final-layer representation is treated as one block.
    """

    if features.ndim == 2:
        blocks = features[:, None, :].float()
    elif features.ndim == 3:
        blocks = features.float()
    else:
        raise ValueError(
            "features must have shape [rows, hidden] or [rows, blocks, hidden]"
        )
    if blocks.shape[1] <= 0:
        raise ValueError("features must contain at least one block")
    blocks = blocks / blocks.norm(dim=-1, keepdim=True).clamp_min(float(eps))
    blocks = blocks / math.sqrt(int(blocks.shape[1]))
    return blocks.flatten(1)


def normalize_representations(features, *, eps: float = 1e-6):
    """Normalize output representations by feature block."""

    return normalize_feature_blocks(features, eps=eps)


class OutputRepresentationExtractor:
    """Extract normalized final-layer states from a frozen backbone."""

    def __init__(
        self, config: OutputRepresentationConfig, *, backbone=None, backbone_pool=None
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from filterguard.torchutil import resolve_torch_dtype

        if int(config.batch_size) <= 0 or int(config.batch_size) > 30:
            raise ValueError("batch_size must be in [1, 30]")
        if int(config.max_length) <= 0:
            raise ValueError("max_length must be positive")
        self.config = config
        self.vllm_backbone = None
        self.backbone = None
        self._backbone_lock = nullcontext()
        if config.backend == "vllm":
            from filterguard.backbones.vllm_qwen import VllmQwenBackbone

            if config.pooling not in {"last_token", "last_k_mean"}:
                raise ValueError("unsupported final-layer pooling")
            if backbone is not None and (
                backbone.max_length != config.max_length
                or config.pooling != "last_token"
                or backbone.last_k != 1
            ):
                raise ValueError(
                    "shared backbone must use the same truncation and final pooling"
                )
            self.vllm_backbone = (
                backbone
                if backbone is not None
                else VllmQwenBackbone(
                    config.model_id,
                    layers=(),
                    max_length=config.max_length,
                    batch_size=config.batch_size,
                    dtype=config.dtype,
                    revision=config.revision,
                    last_k=(
                        1 if config.pooling == "last_token" else config.last_k_tokens
                    ),
                )
            )
            self.model = self.vllm_backbone
            self.device = self.vllm_backbone.device
            self.tokenizer = self.vllm_backbone.tokenizer
            return
        if config.backend != "transformers":
            raise ValueError("backend must be transformers or vllm")
        self.device = torch.device(
            config.device
            if config.device != "auto"
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = resolve_torch_dtype(
            torch=torch,
            device=self.device,
            dtype=config.dtype,
            arg_name="dtype",
        )
        common = {
            "revision": config.revision,
            "trust_remote_code": bool(config.trust_remote_code),
        }
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id, **common)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        from transformers import AutoConfig

        model_config = AutoConfig.from_pretrained(config.model_id, **common)
        if model_config.model_type == "qwen3":
            from filterguard.backbones.shared_transformers import (
                TransformersBackbonePool,
            )

            pool = (
                backbone_pool
                if backbone_pool is not None
                else TransformersBackbonePool()
            )
            self.backbone = pool.acquire(
                config.model_id,
                device=str(self.device),
                dtype=config.dtype,
                revision=config.revision,
                trust_remote_code=config.trust_remote_code,
            )
            self.model, self.device = self.backbone.model, self.backbone.device
            self._backbone_lock = self.backbone.lock
            return
        model_kwargs = {
            **common,
            "low_cpu_mem_usage": True,
        }
        if self.dtype is not None:
            model_kwargs["torch_dtype"] = self.dtype
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_id, **model_kwargs
        )
        self.model.eval().requires_grad_(False).to(self.device)

    def encode(
        self,
        texts: Sequence[str],
        *,
        progress: Callable[[int, int], None] | None = None,
    ):
        import torch

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain only non-empty strings")
        if self.vllm_backbone is not None:
            return self.vllm_backbone.encode(texts, progress=progress).final
        batches = []
        total = len(texts)
        with self._backbone_lock, torch.inference_mode():
            for start in range(0, total, int(self.config.batch_size)):
                batch_texts = list(texts[start : start + int(self.config.batch_size)])
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=int(self.config.max_length),
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                outputs = self.model(
                    **encoded,
                    output_hidden_states=self.backbone is None,
                    use_cache=False,
                    return_dict=True,
                )
                if self.backbone is not None:
                    final_hidden = outputs.last_hidden_state
                else:
                    hidden_states = getattr(outputs, "hidden_states", None)
                    if not hidden_states:
                        raise RuntimeError("backbone did not return hidden_states")
                    final_hidden = hidden_states[-1]
                pooled = pool_final_hidden_state(
                    final_hidden,
                    encoded["attention_mask"],
                    pooling=self.config.pooling,
                    last_k_tokens=int(self.config.last_k_tokens),
                )
                batches.append(normalize_representations(pooled).cpu())
                if progress is not None:
                    progress(min(start + len(batch_texts), total), total)
        if not batches:
            return torch.empty((0, 0), dtype=torch.float32)
        return torch.cat(batches, dim=0)

    @property
    def hidden_size(self) -> int:
        config = getattr(self.model, "config", None)
        text_config = getattr(config, "text_config", None)
        for candidate in (text_config, config):
            value = getattr(candidate, "hidden_size", None)
            if value is not None:
                return int(value)
        raise RuntimeError("could not resolve backbone hidden size")
