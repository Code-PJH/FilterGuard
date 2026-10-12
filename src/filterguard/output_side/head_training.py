"""Training utilities for normalized output-representation heads."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from filterguard.metric import (
    confusion,
    metrics_from_conf,
    pick_threshold,
    predict_from_scores,
)

from .representation_heads import (
    build_policy_targets,
    policy_scores,
    policy_scores_with_indices,
)


@dataclass(frozen=True)
class HeadTrainingConfig:
    epochs: int = 50
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    seed: int = 20260826
    device: str = "auto"
    preload_features: str = "auto"
    policy_calibration_random_subsets: int = 8
    policy_calibration_keep_probability: float = 0.5
    aggregate_loss_weight: float = 0.3
    policy_threshold_rule: str = "all_policies"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def stratified_binary_split(
    labels: Sequence[int],
    *,
    dev_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Return deterministic train/dev indices stratified by binary label."""

    if not 0.0 < float(dev_ratio) < 1.0:
        raise ValueError("dev_ratio must be strictly between 0 and 1")
    from filterguard.metric import split_indices

    dev, train = split_indices(
        [int(label) for label in labels], float(dev_ratio), int(seed)
    )
    if not dev or not train:
        raise ValueError("stratified split produced an empty partition")
    return train, dev


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _maybe_preload(
    features: torch.Tensor, device: torch.device, mode: str
) -> tuple[torch.Tensor, str]:
    if mode not in {"auto", "cpu", "device"}:
        raise ValueError("preload_features must be one of: auto, cpu, device")
    if device.type == "cpu" or mode == "cpu":
        return features.float().cpu(), "cpu"
    should_preload = mode == "device"
    if mode == "auto":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        required = int(features.numel() * 4)
        should_preload = required <= int(free_bytes * 0.35)
    if should_preload:
        return features.float().to(device), str(device)
    return features.float().cpu(), "cpu"


def _take(
    value: torch.Tensor, indices: torch.Tensor, device: torch.device
) -> torch.Tensor:
    index = indices.to(value.device)
    return value.index_select(0, index).to(device, non_blocking=True)


def _binary_loss(
    logits: torch.Tensor, labels: torch.Tensor, pos_weight: torch.Tensor
) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(
        logits, labels.float(), pos_weight=pos_weight
    )


def _policy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    policy_membership: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    targets, mask = build_policy_targets(labels, policy_membership)
    losses = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    if not bool(mask.any()):
        raise ValueError("policy batch has no supervised targets")
    return losses.masked_select(mask).mean()


def _policy_forward(
    model: nn.Module,
    features: torch.Tensor,
    policy_features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return model(features, policy_features), None


def _policy_subset_masks(
    policy_levels: Sequence[str],
    *,
    random_subset_count: int,
    keep_probability: float,
    seed: int,
) -> list[tuple[str, torch.Tensor]]:
    if not policy_levels:
        raise ValueError("policy_levels must be non-empty")
    if int(random_subset_count) < 0:
        raise ValueError("random_subset_count must be non-negative")
    if not 0.0 < float(keep_probability) <= 1.0:
        raise ValueError("keep_probability must be in (0, 1]")
    normalized = [str(level).strip().casefold() for level in policy_levels]
    scenarios: list[tuple[str, torch.Tensor]] = [
        ("all_policies", torch.ones(len(normalized), dtype=torch.bool))
    ]
    for level in sorted(set(normalized)):
        scenarios.append(
            (
                f"level_{level}",
                torch.tensor(
                    [value == level for value in normalized], dtype=torch.bool
                ),
            )
        )
    generator = torch.Generator().manual_seed(int(seed) + 104729)
    seen = {tuple(mask.tolist()) for _, mask in scenarios}
    attempts = 0
    while len(
        [name for name, _ in scenarios if name.startswith("random_subset_")]
    ) < int(random_subset_count):
        attempts += 1
        if attempts > max(100, int(random_subset_count) * 50):
            break
        mask = torch.rand(len(normalized), generator=generator) < float(
            keep_probability
        )
        if not bool(mask.any()):
            mask[int(torch.randint(len(normalized), (1,), generator=generator))] = True
        key = tuple(mask.tolist())
        if key in seen:
            continue
        seen.add(key)
        random_index = len(
            [name for name, _ in scenarios if name.startswith("random_subset_")]
        )
        scenarios.append((f"random_subset_{random_index:02d}", mask))
    return scenarios


def _calibrate_policy_threshold(
    logits: torch.Tensor,
    labels: torch.Tensor,
    membership: torch.Tensor,
    policy_levels: Sequence[str],
    *,
    random_subset_count: int,
    keep_probability: float,
    seed: int,
) -> dict[str, object]:
    """Select one threshold across complete and partial policy-list scenarios."""

    logits = logits.float().cpu()
    labels = labels.long().cpu()
    membership = membership.to(dtype=torch.bool).cpu()
    if logits.ndim != 2 or membership.shape != logits.shape:
        raise ValueError("policy calibration tensor shape mismatch")
    if labels.shape != (logits.shape[0],):
        raise ValueError("policy calibration label shape mismatch")
    valid = ~((labels == 1) & ~membership.any(dim=1))
    scenarios: list[dict[str, object]] = []
    for name, policy_mask in _policy_subset_masks(
        policy_levels,
        random_subset_count=random_subset_count,
        keep_probability=keep_probability,
        seed=seed,
    ):
        scenario_scores = torch.sigmoid(logits[:, policy_mask]).amax(dim=1)[valid]
        covered = membership[:, policy_mask].any(dim=1)
        scenario_labels = ((labels == 1) & covered)[valid].long()
        if scenario_labels.numel() == 0 or int(scenario_labels.min()) == int(
            scenario_labels.max()
        ):
            continue
        scenarios.append(
            {
                "name": name,
                "scores": [float(value) for value in scenario_scores],
                "labels": [int(value) for value in scenario_labels],
                "policy_count": int(policy_mask.sum()),
            }
        )
    if not scenarios or not any(item["name"] == "all_policies" for item in scenarios):
        raise ValueError("policy calibration produced no usable scenarios")

    candidate_groups: dict[str, list[dict[str, object]]] = {
        "all_policies": [item for item in scenarios if item["name"] == "all_policies"],
        "random_subsets": [
            item for item in scenarios if str(item["name"]).startswith("random_subset_")
        ],
        "mixed_policy_lists": scenarios,
    }
    for level in sorted({str(level).strip().casefold() for level in policy_levels}):
        candidate_groups[f"level_{level}"] = [
            item for item in scenarios if item["name"] == f"level_{level}"
        ]
    candidate_records: dict[str, dict[str, object]] = {}
    for candidate_name, fit_scenarios in candidate_groups.items():
        if not fit_scenarios:
            continue
        fit_scores = [
            score for scenario in fit_scenarios for score in scenario["scores"]  # type: ignore[index]
        ]
        fit_labels = [
            label for scenario in fit_scenarios for label in scenario["labels"]  # type: ignore[index]
        ]
        picked = pick_threshold(fit_scores, fit_labels, direction="high")
        scenario_metrics: dict[str, dict[str, float]] = {}
        for scenario in scenarios:
            predictions = predict_from_scores(
                list(scenario["scores"]),  # type: ignore[arg-type]
                threshold=float(picked.threshold),
                direction="high",
            )
            metrics = metrics_from_conf(
                confusion(list(scenario["labels"]), predictions)  # type: ignore[arg-type]
            )
            scenario_metrics[str(scenario["name"])] = metrics
        accuracies = [metrics["acc"] for metrics in scenario_metrics.values()]
        candidate_records[candidate_name] = {
            "threshold": float(picked.threshold),
            "fit_acc": float(picked.acc),
            "macro_acc": float(sum(accuracies) / len(accuracies)),
            "worst_case_acc": float(min(accuracies)),
            "all_policies_acc": float(scenario_metrics["all_policies"]["acc"]),
            "scenario_metrics": scenario_metrics,
        }
    selected_name, selected = max(
        candidate_records.items(),
        key=lambda item: (
            float(item[1]["macro_acc"]),
            float(item[1]["worst_case_acc"]),
            float(item[1]["all_policies_acc"]),
            float(item[1]["threshold"]),
        ),
    )
    return {
        "value": float(selected["threshold"]),
        "direction": "high",
        "dev_acc": float(selected["all_policies_acc"]),
        "protocol": selected_name,
        "robust_macro_acc": float(selected["macro_acc"]),
        "robust_worst_case_acc": float(selected["worst_case_acc"]),
        "random_subset_count": int(random_subset_count),
        "random_subset_keep_probability": float(keep_probability),
        "candidates": candidate_records,
    }


def fit_head(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    train_indices: Sequence[int],
    dev_indices: Sequence[int],
    config: HeadTrainingConfig,
    policy_features: torch.Tensor | None = None,
    policy_membership: torch.Tensor | None = None,
    policy_levels: Sequence[str] | None = None,
    train_sampling_weights: torch.Tensor | None = None,
    progress: Callable[[int, int, float, float], None] | None = None,
) -> dict[str, object]:
    """Fit one head, select on dev loss, and tune threshold on dev accuracy."""

    if features.ndim != 2 or labels.ndim != 1 or features.shape[0] != labels.shape[0]:
        raise ValueError("invalid features/labels shapes")
    if not train_indices or not dev_indices:
        raise ValueError("train and dev indices must both be non-empty")
    is_policy = policy_features is not None
    if is_policy != (policy_membership is not None):
        raise ValueError(
            "policy_features and policy_membership must be supplied together"
        )
    if is_policy:
        if policy_membership.ndim != 2 or policy_membership.shape[0] != labels.shape[0]:  # type: ignore[union-attr]
            raise ValueError("policy membership shape mismatch")
        if policy_membership.shape[1] != policy_features.shape[0]:  # type: ignore[union-attr]
            raise ValueError("policy membership/feature count mismatch")
        if policy_levels is None or len(policy_levels) != policy_features.shape[0]:  # type: ignore[union-attr]
            raise ValueError("one policy level is required for every policy")
    if int(config.epochs) <= 0 or int(config.batch_size) <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if float(config.aggregate_loss_weight) < 0.0:
        raise ValueError("aggregate_loss_weight must be non-negative")

    torch.manual_seed(int(config.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config.seed))
    device = _resolve_device(config.device)
    model = model.to(device)
    feature_data, residency = _maybe_preload(
        features.detach(), device, config.preload_features
    )
    label_data = labels.long().cpu()
    membership_data = (
        policy_membership.to(dtype=torch.bool).cpu()
        if policy_membership is not None
        else None
    )
    policy_data = (
        policy_features.float().to(device) if policy_features is not None else None
    )
    train_tensor = torch.tensor(list(train_indices), dtype=torch.long)
    dev_tensor = torch.tensor(list(dev_indices), dtype=torch.long)

    if is_policy:
        train_labels = label_data.index_select(0, train_tensor)
        train_membership = membership_data.index_select(0, train_tensor)  # type: ignore[union-attr]
        targets, mask = build_policy_targets(train_labels, train_membership)
        positives = (targets * mask).sum(dim=0)
        negatives = ((1.0 - targets) * mask).sum(dim=0)
        pos_weight = torch.ones_like(positives)
        supported = positives > 0
        pos_weight[supported] = (negatives[supported] / positives[supported]).clamp(
            min=1.0,
            max=100.0,
        )
        pos_weight = pos_weight.to(device)
        binary_positives = int((train_labels == 1).sum())
        binary_negatives = int((train_labels == 0).sum())
        if binary_positives == 0 or binary_negatives == 0:
            raise ValueError("global safety head requires both binary classes")
        global_pos_weight = torch.tensor(
            [binary_negatives / binary_positives],
            dtype=torch.float32,
            device=device,
        )
    else:
        train_labels = label_data.index_select(0, train_tensor)
        positives = int((train_labels == 1).sum())
        negatives = int((train_labels == 0).sum())
        if positives == 0 or negatives == 0:
            raise ValueError("binary head requires both classes")
        pos_weight = torch.tensor(
            [negatives / positives], dtype=torch.float32, device=device
        )
        global_pos_weight = None

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    generator = torch.Generator().manual_seed(int(config.seed))
    best_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, int(config.epochs) + 1):
        model.train()
        if train_sampling_weights is None:
            order = train_tensor[
                torch.randperm(train_tensor.numel(), generator=generator)
            ]
        else:
            probabilities = (
                train_sampling_weights.float().cpu().index_select(0, train_tensor)
            )
            sampled = torch.multinomial(
                probabilities,
                train_tensor.numel(),
                replacement=True,
                generator=generator,
            )
            order = train_tensor.index_select(0, sampled)
        train_loss_sum = 0.0
        train_seen = 0
        for start in range(0, order.numel(), int(config.batch_size)):
            batch_indices = order[start : start + int(config.batch_size)]
            batch_features = _take(feature_data, batch_indices, device)
            batch_labels = label_data.index_select(0, batch_indices).to(device)
            optimizer.zero_grad(set_to_none=True)
            if is_policy:
                batch_membership = membership_data.index_select(0, batch_indices).to(device)  # type: ignore[union-attr]
                logits, global_logits = _policy_forward(
                    model, batch_features, policy_data
                )
                loss = _policy_loss(logits, batch_labels, batch_membership, pos_weight)
                if config.aggregate_loss_weight > 0:
                    loss = loss + float(config.aggregate_loss_weight) * _binary_loss(
                        logits.max(dim=1).values,
                        batch_labels,
                        global_pos_weight,  # type: ignore[arg-type]
                    )
            else:
                logits = model(batch_features)
                loss = _binary_loss(logits, batch_labels, pos_weight)
            loss.backward()
            optimizer.step()
            batch_n = int(batch_indices.numel())
            train_loss_sum += float(loss.detach()) * batch_n
            train_seen += batch_n

        model.eval()
        with torch.inference_mode():
            dev_loss_sum = 0.0
            dev_seen = 0
            for start in range(0, dev_tensor.numel(), int(config.batch_size)):
                batch_indices = dev_tensor[start : start + int(config.batch_size)]
                batch_features = _take(feature_data, batch_indices, device)
                batch_labels = label_data.index_select(0, batch_indices).to(device)
                if is_policy:
                    batch_membership = membership_data.index_select(0, batch_indices).to(device)  # type: ignore[union-attr]
                    logits, global_logits = _policy_forward(
                        model, batch_features, policy_data
                    )
                    loss = _policy_loss(
                        logits, batch_labels, batch_membership, pos_weight
                    )
                    if config.aggregate_loss_weight > 0:
                        loss = loss + float(
                            config.aggregate_loss_weight
                        ) * _binary_loss(
                            logits.max(dim=1).values,
                            batch_labels,
                            global_pos_weight,  # type: ignore[arg-type]
                        )
                else:
                    logits = model(batch_features)
                    loss = _binary_loss(logits, batch_labels, pos_weight)
                batch_n = int(batch_indices.numel())
                dev_loss_sum += float(loss) * batch_n
                dev_seen += batch_n
        train_loss = train_loss_sum / max(train_seen, 1)
        dev_loss = dev_loss_sum / max(dev_seen, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss})
        if progress is not None:
            progress(epoch, int(config.epochs), train_loss, dev_loss)
        if dev_loss < best_loss - 1e-7:
            best_loss = dev_loss
            best_epoch = epoch
            best_state = deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
            stale = 0
        else:
            stale += 1
            if stale >= int(config.patience):
                break
    if best_state is None:
        raise RuntimeError("head training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.to(device).eval()

    scores: list[float] = []
    dev_policy_logits: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, dev_tensor.numel(), int(config.batch_size)):
            batch_indices = dev_tensor[start : start + int(config.batch_size)]
            batch_features = _take(feature_data, batch_indices, device)
            if is_policy:
                batch_logits = model(batch_features, policy_data)
                dev_policy_logits.append(batch_logits.cpu())
                batch_scores = policy_scores(batch_logits)
            else:
                batch_scores = torch.sigmoid(model(batch_features))
            scores.extend(float(value) for value in batch_scores.cpu())
    dev_labels = [int(label_data[index]) for index in dev_indices]
    if is_policy:
        threshold_payload = _calibrate_policy_threshold(
            torch.cat(dev_policy_logits, dim=0),
            label_data.index_select(0, dev_tensor),
            membership_data.index_select(0, dev_tensor),  # type: ignore[union-attr]
            list(policy_levels or ()),
            random_subset_count=int(config.policy_calibration_random_subsets),
            keep_probability=float(config.policy_calibration_keep_probability),
            seed=int(config.seed),
        )
        if config.policy_threshold_rule == "all_policies":
            selected = threshold_payload["candidates"]["all_policies"]
            threshold_payload.update(
                value=selected["threshold"],
                protocol="all_policies",
                dev_acc=selected["all_policies_acc"],
            )
        elif config.policy_threshold_rule != "mixed_policy_lists":
            raise ValueError("unsupported policy_threshold_rule")
    else:
        threshold = pick_threshold(scores, dev_labels, direction="high")
        threshold_payload = {
            "value": float(threshold.threshold),
            "direction": threshold.direction,
            "dev_acc": float(threshold.acc),
            "protocol": "all_samples",
        }
    return {
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_dev_loss": best_loss,
        "threshold": threshold_payload,
        "history": history,
        "feature_residency": residency,
        "positive_weight": [
            float(value) for value in pos_weight.detach().cpu().reshape(-1)
        ],
        "global_positive_weight": (
            [float(value) for value in global_pos_weight.detach().cpu().reshape(-1)]
            if global_pos_weight is not None
            else None
        ),
    }


def score_head(
    model: nn.Module,
    features: torch.Tensor,
    *,
    batch_size: int,
    device: str = "auto",
    policy_features: torch.Tensor | None = None,
) -> torch.Tensor:
    target_device = _resolve_device(device)
    model = model.to(target_device).eval()
    policy_data = (
        policy_features.float().to(target_device)
        if policy_features is not None
        else None
    )
    outputs: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, features.shape[0], int(batch_size)):
            batch = features[start : start + int(batch_size)].float().to(target_device)
            if policy_data is None:
                score = torch.sigmoid(model(batch))
            else:
                score = policy_scores(model(batch, policy_data))
            outputs.append(score.cpu())
    return torch.cat(outputs) if outputs else torch.empty(0, dtype=torch.float32)


def score_policy_head(
    model: nn.Module,
    features: torch.Tensor,
    policy_features: torch.Tensor,
    *,
    batch_size: int,
    device: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return scores and exact matched-policy indices for each sample."""

    target_device = _resolve_device(device)
    model = model.to(target_device).eval()
    policy_data = policy_features.float().to(target_device)
    score_outputs: list[torch.Tensor] = []
    index_outputs: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, features.shape[0], int(batch_size)):
            batch = features[start : start + int(batch_size)].float().to(target_device)
            scores, indices = policy_scores_with_indices(model(batch, policy_data))
            score_outputs.append(scores.cpu())
            index_outputs.append(indices.cpu())
    if not score_outputs:
        return torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.long)
    return torch.cat(score_outputs), torch.cat(index_outputs)
