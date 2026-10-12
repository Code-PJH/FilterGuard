"""Qwen3 vLLM pooling plugin; decoder states are captured before final RMSNorm."""

import torch
from vllm.model_executor.layers.pooler import Pooler
from vllm.model_executor.models.adapters import as_embedding_model
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


class FeaturePooler(Pooler):
    def __init__(self, config):
        super().__init__()
        self.width = int(config.hidden_size)
        self.layers = tuple(config.filterguard_layers)
        self.groups = tuple(config.filterguard_groups)
        self.last_k = int(config.filterguard_last_k)

    def get_supported_tasks(self):
        return {"token_embed"}

    def forward(self, hidden_states, pooling_metadata):
        cursor = pooling_metadata.get_pooling_cursor()
        if cursor.is_partial_prefill():
            raise RuntimeError(
                "FilterGuard extraction requires complete, uncached prefill"
            )
        outputs = []
        offset = 0
        for length, params in zip(
            cursor.num_scheduled_tokens_cpu.tolist(), pooling_metadata.pooling_params
        ):
            sequence = hidden_states[offset : offset + length]
            offset += length
            if (params.extra_kwargs or {}).get("return_token_states", False):
                outputs.append(sequence)
                continue
            blocks = sequence[:, : len(self.layers) * self.width].reshape(
                length, len(self.layers), self.width
            )
            pooled = []
            for group in self.groups:
                if group == "last":
                    value = blocks[-1]
                else:
                    if group == "mean":
                        selected = blocks
                    else:
                        quarter = int(group[1])
                        # Relative-quarter bounds use ceiling division; short quarters may be empty.
                        begin = (length * quarter + 3) // 4
                        end = (length * (quarter + 1) + 3) // 4
                        selected = blocks[begin:end]
                    value = selected.sum(0) / max(1, selected.shape[0])
                pooled.append(value)
            intermediate = (
                torch.stack(pooled, dim=1).flatten()
                if pooled and self.layers
                else sequence.new_empty(0)
            )
            final = sequence[-self.last_k :, -self.width :].sum(0) / min(
                length, self.last_k
            )
            outputs.append(torch.cat((intermediate, final)).unsqueeze(0))
        return outputs


class FilterGuardQwen3ForPooling(as_embedding_model(Qwen3ForCausalLM)):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        self.model._set_aux_hidden_state_layers(
            tuple(layer + 1 for layer in config.filterguard_layers)
        )

    def _init_pooler(self, vllm_config, prefix=""):
        return FeaturePooler(vllm_config.model_config.hf_config)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        result = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        if isinstance(result, tuple):
            final, captured = result
            return torch.cat([*captured, final], dim=-1)
        return result
