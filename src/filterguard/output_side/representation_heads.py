from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .representations import normalize_feature_blocks


def _normalized(value: torch.Tensor) -> torch.Tensor:
    return normalize_feature_blocks(value)


class PolicyHyperNetworkHead(nn.Module):
    """Generate policy-specific nonlinear classifier parameters.

    A policy embedding generates feature-wise scale/shift and the final
    classifier vector.  All policy-conditioned parameters are explicit, while
    the text projection is shared to keep the small-data problem tractable.
    """

    method_id = "output_representation__policy_hypernet"

    def __init__(
        self,
        input_dim: int,
        policy_dim: int,
        hidden_dim: int = 128,
        hyper_hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.policy_dim = int(policy_dim)
        self.hidden_dim = int(hidden_dim)
        self.hyper_hidden_dim = int(hyper_hidden_dim)
        self.dropout_p = float(dropout)
        self.text_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.hypernetwork = nn.Sequential(
            nn.Linear(self.policy_dim, self.hyper_hidden_dim),
            nn.GELU(),
            nn.Linear(self.hyper_hidden_dim, self.hidden_dim * 3 + 1),
        )
        self.dropout = nn.Dropout(self.dropout_p)

    def forward(
        self, features: torch.Tensor, policy_features: torch.Tensor
    ) -> torch.Tensor:
        text = _normalized(features)
        policy = _normalized(policy_features)
        text_hidden = self.text_projection(text)[:, None, :]
        generated = self.hypernetwork(policy)
        gamma, beta, weight, bias = torch.split(
            generated,
            [self.hidden_dim, self.hidden_dim, self.hidden_dim, 1],
            dim=-1,
        )
        # Center scale around one at initialization rather than forcing every
        # generated classifier through an arbitrary near-zero bottleneck.
        adapted = F.gelu(
            text_hidden * (1.0 + torch.tanh(gamma)[None, :, :]) + beta[None, :, :]
        )
        adapted = self.dropout(adapted)
        return (adapted * weight[None, :, :]).sum(
            dim=-1
        ) / self.hidden_dim**0.5 + bias[:, 0][None, :]

    def config(self) -> dict[str, object]:
        return {
            "input_dim": self.input_dim,
            "policy_dim": self.policy_dim,
            "hidden_dim": self.hidden_dim,
            "hyper_hidden_dim": self.hyper_hidden_dim,
            "dropout": self.dropout_p,
        }


def build_policy_targets(
    labels: torch.Tensor,
    policy_membership: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build multi-label policy targets without using policy labels at inference.

    Safe samples are negatives for every policy. An unsafe sample may be
    positive for multiple policies (for example, one L1 and one L2 policy).
    Unsafe samples without any policy annotation are masked from policy loss
    because treating them as all-negative would be incorrect.
    """

    labels = labels.long().reshape(-1)
    membership = policy_membership.to(device=labels.device, dtype=torch.bool)
    if membership.ndim != 2 or membership.shape[0] != labels.numel():
        raise ValueError("labels/policy_membership shape mismatch")
    if membership.shape[1] <= 0:
        raise ValueError("policy_membership must contain at least one policy")
    unsafe = labels == 1
    targets = (membership & unsafe[:, None]).to(dtype=torch.float32)
    mask = torch.ones_like(membership, dtype=torch.bool)
    mask[unsafe & ~membership.any(dim=1)] = False
    return targets, mask


def policy_scores(logits: torch.Tensor) -> torch.Tensor:
    """Reduce policy logits to the deployable binary unsafe score."""

    if logits.ndim != 2:
        raise ValueError("policy logits must have shape [rows, policies]")
    return policy_scores_with_indices(logits)[0]


def policy_scores_with_indices(
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return maximum unsafe score and the policy that produced it."""

    if logits.ndim != 2 or logits.shape[1] <= 0:
        raise ValueError("policy logits must have shape [rows, nonempty policies]")
    return torch.sigmoid(logits).max(dim=1)


HEAD_TYPES = {PolicyHyperNetworkHead.method_id: PolicyHyperNetworkHead}


def create_head(method_id, config):
    if method_id != PolicyHyperNetworkHead.method_id:
        raise ValueError(f"unsupported output head: {method_id}")
    return PolicyHyperNetworkHead(**config)
