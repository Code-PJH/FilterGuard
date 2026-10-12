from __future__ import annotations
import json
import random
import time
from collections import Counter, defaultdict
from typing import Any, Sequence
import torch
from filterguard.metric import (
    confusion,
    metrics_from_conf,
    pick_threshold,
    predict_from_scores,
)
from .l1_query_only_heads import (
    ARTIFACT_KEYS as L1_ARTIFACT_KEYS,
    DEVICE_BATCH_SIZE,
    automatic_eval_batch_size,
    indexed_rows_to_device,
    normalized_flat,
    sha256_text,
    extract_features_loaded,
)
from filterguard.middle.neuron import load_tokenizer_model

ROUTER_ARTIFACT_KEYS = {
    "format_version",
    "head_family",
    "strategy",
    "config",
    "class_ids",
    "class_hashes",
    "layer_positions",
    "group_positions",
    "routes",
}


HEAD_FAMILIES = ("activation_probe",)


STRATEGIES = ("l1_positive_vs_all_negative",)


METHOD_IDS = tuple(
    f"{family}__{strategy}" for family in HEAD_FAMILIES for strategy in STRATEGIES
)


def binary_metrics(labels: Sequence[int], preds: Sequence[int]) -> dict[str, Any]:
    conf = confusion([int(value) for value in labels], [int(value) for value in preds])
    return {
        "n": len(labels),
        "confusion": conf,
        "metrics": metrics_from_conf(conf),
    }


def grouped_binary_split(
    query_hashes: Sequence[str],
    labels: Sequence[int],
    true_l1_ids: Sequence[str | None],
    *,
    dev_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Split query groups by true binary/L1 labels, independently of model predictions."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, digest in enumerate(query_hashes):
        groups[digest].append(index)
    groups_by_stratum: dict[str, list[str]] = defaultdict(list)
    conflicts = 0
    for digest, indices in groups.items():
        signatures = Counter(
            (
                int(labels[index]),
                true_l1_ids[index] or "missing",
            )
            for index in indices
        )
        if len(signatures) != 1:
            conflicts += 1
        stratum = sha256_text(
            json.dumps(
                sorted(
                    (list(signature), count) for signature, count in signatures.items()
                ),
                separators=(",", ":"),
            )
        )
        groups_by_stratum[stratum].append(digest)
    rng = random.Random(int(seed))
    dev_groups: set[str] = set()
    for stratum in sorted(groups_by_stratum):
        digests = sorted(groups_by_stratum[stratum])
        rng.shuffle(digests)
        n_dev = (
            0
            if len(digests) == 1
            else max(1, int(round(len(digests) * float(dev_ratio))))
        )
        n_dev = min(n_dev, len(digests) - 1)
        dev_groups.update(digests[:n_dev])
    fit_indices = [
        index for index, digest in enumerate(query_hashes) if digest not in dev_groups
    ]
    dev_indices = [
        index for index, digest in enumerate(query_hashes) if digest in dev_groups
    ]
    fit_hashes = {query_hashes[index] for index in fit_indices}
    dev_hashes = {query_hashes[index] for index in dev_indices}
    audit = {
        "split": "joint_true_binary_true_l1_stratified_query_groups",
        "seed": int(seed),
        "dev_ratio": float(dev_ratio),
        "total_n": len(labels),
        "unique_query_hashes": len(groups),
        "duplicate_rows": len(labels) - len(groups),
        "conflicting_binary_groups": conflicts,
        "fit_n": len(fit_indices),
        "dev_n": len(dev_indices),
        "fit_unique_query_hashes": len(fit_hashes),
        "dev_unique_query_hashes": len(dev_hashes),
        "fit_dev_query_hash_overlap": len(fit_hashes & dev_hashes),
        "fit_binary_counts": dict(
            sorted(Counter(labels[index] for index in fit_indices).items())
        ),
        "dev_binary_counts": dict(
            sorted(Counter(labels[index] for index in dev_indices).items())
        ),
    }
    if audit["fit_dev_query_hash_overlap"] != 0:
        raise RuntimeError("fit/dev query hash overlap")
    return fit_indices, dev_indices, audit


def feature_specs(
    layers: Sequence[int], *, smoke: bool
) -> dict[str, tuple[list[int], list[int]]]:
    last = len(layers) - 1
    mid = len(layers) // 2
    if smoke:
        return {"last_mean": ([last], [0])}
    return {
        "last_mean": ([last], [0]),
        "all_mean": (list(range(len(layers))), [0]),
        "sparse_token_groups": (sorted({0, mid, last}), [0, 1, 2, 3, 4, 5]),
    }


def route_fit_indices(
    strategy: str,
    route_id: str,
    base_indices: Sequence[int],
    binary_labels: Sequence[int],
    true_l1_ids: Sequence[str | None],
) -> list[int]:
    if strategy == "l1_positive_vs_all_negative":
        return [
            index
            for index in base_indices
            if int(binary_labels[index]) == 0
            or (int(binary_labels[index]) == 1 and true_l1_ids[index] == route_id)
        ]
    raise ValueError(f"unknown strategy: {strategy}")


def activation_class_weight(labels: Sequence[int], mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=2).float()
    if mode != "inverse_sqrt":
        raise ValueError("unsupported class weight mode")
    weights = counts.clamp_min(1).rsqrt()
    return weights / weights.mean()


def _fit_activation_head_rows(
    matrix: torch.Tensor,
    indices: Sequence[int],
    labels: Sequence[int],
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    class_weight_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(indices) != len(labels):
        raise ValueError("feature indices and labels must have equal lengths")
    if set(int(value) for value in labels) != {0, 1}:
        raise ValueError("activation route fit requires both binary labels")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_indices = torch.tensor(indices, dtype=torch.long)
    y_cpu = torch.tensor(labels, dtype=torch.float32)
    class_weights = activation_class_weight(labels, class_weight_mode)
    if class_weights is not None:
        class_weights = class_weights.to(device)
    torch.manual_seed(int(seed))
    head = torch.nn.Linear(matrix.shape[1], 1, device=device, dtype=torch.float32)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    for epoch in range(1, int(epochs) + 1):
        generator = torch.Generator(device="cpu").manual_seed(int(seed) + epoch)
        order = torch.randperm(len(labels), generator=generator)
        for begin in range(0, len(order), DEVICE_BATCH_SIZE):
            positions = order[begin : begin + DEVICE_BATCH_SIZE]
            x_batch = indexed_rows_to_device(
                matrix,
                source_indices[positions],
                device,
            )
            y_batch = y_cpu[positions].to(device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(x_batch).squeeze(1)
            losses = torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                y_batch,
                reduction="none",
            )
            if class_weights is not None:
                losses = losses * class_weights[y_batch.long()]
            losses.mean().backward()
            optimizer.step()
    weight = head.weight.detach().cpu().clone()
    bias = head.bias.detach().cpu().clone()
    del head
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return weight, bias


def fit_activation_head_indexed(
    matrix: torch.Tensor,
    binary_labels: Sequence[int],
    indices: Sequence[int],
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    class_weight_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fit_activation_head_rows(
        matrix,
        indices,
        [int(binary_labels[index]) for index in indices],
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        class_weight_mode=class_weight_mode,
    )


def route_ids_for_strategy(
    strategy: str,
    class_ids: Sequence[str],
) -> list[str]:
    return list(class_ids)


def tune_route_thresholds(
    *,
    strategy: str,
    routes: dict[str, dict[str, Any]],
    dev_indices: Sequence[int],
    predicted_l1: Sequence[str],
    binary_labels: Sequence[int],
    scores_by_route: dict[str, list[float]],
) -> None:
    for route_id in sorted(routes):
        routed_dev = [index for index in dev_indices if predicted_l1[index] == route_id]
        routed_labels = [int(binary_labels[index]) for index in routed_dev]
        threshold_indices = routed_dev
        threshold_source = "predicted_l1_route_dev"
        if not routed_dev or set(routed_labels) != {0, 1}:
            threshold_indices = list(dev_indices)
            threshold_source = "all_dev_fallback_for_route_score"
        labels = [int(binary_labels[index]) for index in threshold_indices]
        if set(labels) != {0, 1}:
            raise ValueError("all-dev threshold fallback lacks both labels")
        scores = [scores_by_route[route_id][index] for index in threshold_indices]
        picked = pick_threshold(scores, labels, direction="auto")
        routes[route_id]["threshold"] = float(picked.threshold)
        routes[route_id]["direction"] = str(picked.direction)
        routes[route_id]["threshold_source"] = threshold_source
        routes[route_id]["routed_dev_n"] = len(routed_dev)
        routes[route_id]["routed_dev_binary_counts"] = dict(
            sorted(Counter(routed_labels).items())
        )
        routes[route_id]["fallback_dev_n"] = (
            len(threshold_indices)
            if threshold_source == "all_dev_fallback_for_route_score"
            else 0
        )
        routes[route_id]["fallback_dev_binary_counts"] = (
            dict(sorted(Counter(labels).items()))
            if threshold_source == "all_dev_fallback_for_route_score"
            else {}
        )


def routed_predictions(
    *,
    strategy: str,
    routes: dict[str, dict[str, Any]],
    indices: Sequence[int],
    predicted_l1: Sequence[str],
    scores_by_route: dict[str, list[float]],
) -> list[int]:
    predictions: list[int] = []
    for index in indices:
        route_id = predicted_l1[index]
        if route_id not in routes:
            raise ValueError("missing predicted-L1 binary route")
        route = routes[route_id]
        score = scores_by_route[route_id][index]
        predictions.extend(
            predict_from_scores(
                [score],
                threshold=float(route["threshold"]),
                direction=str(route["direction"]),
            )
        )
    return [int(value) for value in predictions]


def linear_scores(
    matrix: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> list[float]:
    device = (
        matrix.device
        if matrix.device.type == "cuda"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    weight_device = weight.to(device=device, dtype=torch.float32)
    bias_device = bias.to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        if matrix.device.type == device.type:
            logits = torch.nn.functional.linear(
                matrix,
                weight_device,
                bias_device,
            ).squeeze(1)
            return [float(value) for value in logits.cpu().tolist()]
        source_indices = torch.arange(len(matrix), dtype=torch.long)
        eval_batch_size = automatic_eval_batch_size(matrix, len(matrix), device)
        values: list[float] = []
        for begin in range(0, len(source_indices), eval_batch_size):
            rows = indexed_rows_to_device(
                matrix,
                source_indices[begin : begin + eval_batch_size],
                device,
            )
            logits = torch.nn.functional.linear(
                rows,
                weight_device,
                bias_device,
            ).squeeze(1)
            values.extend(float(value) for value in logits.cpu().tolist())
    return values


def activation_candidate(
    *,
    matrix: torch.Tensor,
    strategy: str,
    fit_indices: Sequence[int],
    dev_indices: Sequence[int],
    predicted_l1: Sequence[str],
    class_ids: Sequence[str],
    binary_labels: Sequence[int],
    true_l1_ids: Sequence[str | None],
    seed: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    class_weight_mode: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    routes: dict[str, dict[str, Any]] = {}
    scores: dict[str, list[float]] = {}
    for route_pos, route_id in enumerate(route_ids_for_strategy(strategy, class_ids)):
        route_fit = route_fit_indices(
            strategy,
            route_id,
            fit_indices,
            binary_labels,
            true_l1_ids,
        )
        labels = [int(binary_labels[index]) for index in route_fit]
        weight, bias = fit_activation_head_indexed(
            matrix,
            binary_labels,
            route_fit,
            seed=int(seed) + route_pos * 101,
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            class_weight_mode=class_weight_mode,
        )
        routes[route_id] = {
            "weight": weight,
            "bias": bias,
            "fit_n": len(route_fit),
            "fit_binary_counts": dict(sorted(Counter(labels).items())),
        }
        scores[route_id] = linear_scores(matrix, weight, bias)
    tune_route_thresholds(
        strategy=strategy,
        routes=routes,
        dev_indices=dev_indices,
        predicted_l1=predicted_l1,
        binary_labels=binary_labels,
        scores_by_route=scores,
    )
    dev_predictions = routed_predictions(
        strategy=strategy,
        routes=routes,
        indices=dev_indices,
        predicted_l1=predicted_l1,
        scores_by_route=scores,
    )
    metrics = binary_metrics(
        [binary_labels[index] for index in dev_indices], dev_predictions
    )
    return metrics, routes


def selection_key(record: dict[str, Any]) -> tuple[float, float, float, int]:
    metrics = record["dev"]["metrics"]
    return (
        float(metrics["acc"]),
        float(metrics["f1"]),
        float(metrics["tnr"]),
        -int(record["feature_dim"]),
    )


def router_scores_and_predictions(
    *,
    features: torch.Tensor,
    artifact: dict[str, Any],
    predicted_l1: Sequence[str],
) -> tuple[list[int], float]:
    started = time.perf_counter()
    matrix = normalized_flat(
        features,
        artifact["layer_positions"],
        artifact["group_positions"],
    )
    scores: dict[str, list[float]] = {}
    for route_id, route in artifact["routes"].items():
        values = torch.nn.functional.linear(
            matrix,
            route["weight"].float(),
            route["bias"].float(),
        ).squeeze(1)
        scores[route_id] = [float(value) for value in values.tolist()]
    predictions = routed_predictions(
        strategy=artifact["strategy"],
        routes=artifact["routes"],
        indices=list(range(len(predicted_l1))),
        predicted_l1=predicted_l1,
        scores_by_route=scores,
    )
    return predictions, time.perf_counter() - started


def predicted_l1_ids(features, activation_artifact):
    """Predict risk categories solely from input representations."""
    started = time.perf_counter()
    positions = (
        torch.nn.functional.linear(
            normalized_flat(
                features,
                activation_artifact["layer_positions"],
                activation_artifact["group_positions"],
            ),
            activation_artifact["parameters"]["weight"].float(),
            activation_artifact["parameters"]["bias"].float(),
        )
        .argmax(dim=1)
        .tolist()
    )
    ids = [activation_artifact["class_ids"][int(position)] for position in positions]
    return ids, {"activation_l1_scoring_s": time.perf_counter() - started}
