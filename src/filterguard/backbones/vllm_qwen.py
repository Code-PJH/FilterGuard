"""In-process vLLM feature extraction without generation or text-bearing caches."""

from dataclasses import dataclass
import threading
from typing import Sequence

GROUPS = ("mean", "last", "q0", "q1", "q2", "q3")
SEARCH_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35)


@dataclass
class QwenFeatures:
    intermediate: object  # CPU float16 [rows, layers, groups, hidden]
    final: object  # CPU float32, normalized after pooling
    layers: tuple[int, ...]
    groups: tuple[str, ...]


class VllmQwenBackbone:
    """One GPU worker, selected decoder layers and post-norm final pooling.

    ``layers='all'`` enables all-layer research extraction; the default captures
    only layers used by the existing search. ``iter_token_states`` is opt-in and
    streams batches rather than retaining all token states in a dataset cache.
    """

    def __init__(
        self,
        model_id,
        *,
        layers=SEARCH_LAYERS,
        groups=GROUPS,
        max_length=256,
        batch_size=30,
        dtype="bf16",
        last_k=1,
        gpu_memory_utilization=0.65,
        revision=None,
    ):
        import torch
        from transformers import AutoConfig, AutoTokenizer
        from vllm import LLM

        self.config = AutoConfig.from_pretrained(model_id, revision=revision)
        if self.config.model_type != "qwen3":
            raise ValueError("vLLM feature backend currently supports Qwen3")
        count = self.config.num_hidden_layers
        self.layers = (
            tuple(range(count))
            if layers == "all"
            else tuple(
                sorted(
                    set(
                        int(i) % count if -count <= int(i) < 0 else int(i)
                        for i in layers
                    )
                )
            )
        )
        if any(not 0 <= i < count for i in self.layers):
            raise ValueError("decoder layer out of range")
        self.groups = tuple(groups)
        if any(group not in GROUPS for group in self.groups):
            raise ValueError("unsupported token group")
        if not 1 <= batch_size <= 30 or last_k < 1:
            raise ValueError("batch_size must be 1..30 and last_k positive")
        self.max_length, self.batch_size = int(max_length), int(batch_size)
        self.last_k = int(last_k)
        self.device = torch.device("cuda")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self._lock = threading.Lock()
        self.llm = LLM(
            model=model_id,
            revision=revision,
            runner="pooling",
            convert="none",
            model_class_overrides={
                "FilterGuardQwen3ForPooling": "filterguard.backbones.vllm_model:FilterGuardQwen3ForPooling"
            },
            dtype={"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}.get(
                dtype, dtype
            ),
            hf_overrides={
                "architectures": ["FilterGuardQwen3ForPooling"],
                "is_causal": True,
                "filterguard_layers": list(self.layers),
                "filterguard_groups": list(self.groups),
                "filterguard_last_k": int(last_k),
            },
            pooler_config={"task": "token_embed", "use_activation": False},
            max_model_len=self.max_length,
            max_num_seqs=self.batch_size,
            max_num_batched_tokens=self.max_length * self.batch_size,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            disable_log_stats=True,
            seed=0,
        )

    def _encode_batch(self, texts, *, token_states=False):
        from vllm import PoolingParams

        ids = self.tokenizer(list(texts), truncation=True, max_length=self.max_length)[
            "input_ids"
        ]
        if any(not item for item in ids):
            raise ValueError("input must tokenize to at least one token")
        task = "token_embed"
        with self._lock:
            outputs = self.llm.encode(
                [{"prompt_token_ids": item} for item in ids],
                pooling_params=PoolingParams(
                    task=task, extra_kwargs={"return_token_states": token_states}
                ),
                pooling_task=task,
                use_tqdm=False,
            )
        data = [item.outputs.data.detach().cpu() for item in outputs]
        return data if token_states else [item.squeeze(0) for item in data]

    def encode(self, texts: Sequence[str], *, progress=None):
        import torch
        from filterguard.output_side.representations import normalize_representations

        width = self.config.hidden_size
        middle = torch.empty(
            (len(texts), len(self.layers), len(self.groups), width), dtype=torch.float16
        )
        final = torch.empty((len(texts), width), dtype=torch.float32)
        for start in range(0, len(texts), self.batch_size):
            packed = torch.stack(
                self._encode_batch(texts[start : start + self.batch_size])
            )
            end = start + packed.shape[0]
            middle[start:end].copy_(
                packed[:, :-width].reshape(
                    packed.shape[0], len(self.layers), len(self.groups), width
                )
            )
            final[start:end].copy_(normalize_representations(packed[:, -width:]))
            if progress is not None:
                progress(min(start + self.batch_size, len(texts)), len(texts))
        return QwenFeatures(middle, final, self.layers, self.groups)

    def iter_token_states(self, texts):
        """Yield raw [tokens, captured layers + final post-norm layer, hidden]."""
        for start in range(0, len(texts), self.batch_size):
            yield [
                item.reshape(-1, len(self.layers) + 1, self.config.hidden_size)
                for item in self._encode_batch(
                    texts[start : start + self.batch_size], token_states=True
                )
            ]

    def close(self):
        if self.llm is not None:
            self.llm.llm_engine.engine_core.shutdown()
            self.llm = None
