from __future__ import annotations
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence
import torch
from tqdm.auto import tqdm
from filterguard.metric import extract_text
from filterguard.middle.neuron import (
    get_transformer_layers,
    load_tokenizer_model,
    move_batch_to_device,
)

GROUP_NAMES = ("mean", "last", "q0", "q1", "q2", "q3")


MATERIALIZE_CHUNK_SIZE = 256


DEVICE_BATCH_SIZE = 128


GPU_RESIDENCY_RESERVE_BYTES = 4 * 1024**3


CGROUP_MEMORY_RESERVE_BYTES = 8 * 1024**3


CPU_STAGING_FALLBACK_BYTES = 4 * 1024**3


ARTIFACT_KEYS = {
    "format_version",
    "head_type",
    "config",
    "class_ids",
    "class_hashes",
    "layer_positions",
    "group_positions",
    "parameters",
}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def cuda_residency_audit(
    matrix: torch.Tensor,
    *,
    reserve_bytes: int = GPU_RESIDENCY_RESERVE_BYTES,
) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "policy": "single_matrix_cuda_if_fit_else_indexed_cpu_transfer",
        "matrix_bytes": tensor_nbytes(matrix),
        "reserve_bytes": int(reserve_bytes),
        "resident": False,
        "reason": "cuda_unavailable",
    }
    if not torch.cuda.is_available():
        return audit
    device = torch.device("cuda")
    if matrix.device.type == "cuda":
        audit.update({"resident": True, "reason": "already_cuda"})
        return audit
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    audit.update(
        {
            "free_bytes_before": int(free_bytes),
            "total_bytes": int(total_bytes),
        }
    )
    if tensor_nbytes(matrix) > max(0, int(free_bytes) - int(reserve_bytes)):
        audit["reason"] = "insufficient_free_bytes_after_reserve"
    else:
        audit["reason"] = "eligible"
    return audit


def make_device_resident_if_safe(
    matrix: torch.Tensor,
    *,
    reserve_bytes: int = GPU_RESIDENCY_RESERVE_BYTES,
) -> tuple[torch.Tensor, dict[str, Any]]:
    audit = cuda_residency_audit(matrix, reserve_bytes=reserve_bytes)
    if audit["reason"] == "already_cuda":
        return matrix, audit
    if audit["reason"] != "eligible":
        return matrix, audit
    try:
        resident = matrix.to(device="cuda", dtype=torch.float32)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        audit["reason"] = "cuda_oom_fallback"
        return matrix, audit
    audit.update({"resident": True, "reason": "copied_to_cuda"})
    return resident, audit


def indexed_rows_to_device(
    matrix: torch.Tensor,
    indices: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if matrix.device.type == device.type:
        return matrix.index_select(0, indices.to(device=matrix.device))
    rows = matrix.index_select(0, indices.to(device=matrix.device))
    return rows.to(device=device, dtype=torch.float32)


def automatic_eval_batch_size(
    matrix: torch.Tensor,
    row_count: int,
    device: torch.device,
    *,
    reserve_bytes: int = GPU_RESIDENCY_RESERVE_BYTES,
) -> int:
    if row_count <= 0:
        return 1
    if device.type != "cuda":
        return int(row_count)
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    row_bytes = max(1, tensor_nbytes(matrix[:1]))
    usable_bytes = max(row_bytes, int(free_bytes) - int(reserve_bytes))
    if matrix.device.type == "cpu":
        cpu_staging_bytes = CPU_STAGING_FALLBACK_BYTES
        current_path = Path("/sys/fs/cgroup/memory.current")
        maximum_path = Path("/sys/fs/cgroup/memory.max")
        try:
            current_bytes = int(current_path.read_text(encoding="utf-8").strip())
            maximum_text = maximum_path.read_text(encoding="utf-8").strip()
            if maximum_text != "max":
                maximum_bytes = int(maximum_text)
                cpu_staging_bytes = max(
                    row_bytes,
                    maximum_bytes - current_bytes - CGROUP_MEMORY_RESERVE_BYTES,
                )
        except (OSError, ValueError):
            pass
        usable_bytes = min(usable_bytes, cpu_staging_bytes)
    return max(1, min(int(row_count), usable_bytes // row_bytes))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"row {line_no} is not an object")
            rows.append(row)
    if not rows:
        raise ValueError("dataset is empty")
    return rows


def query_from_row(row: dict[str, Any]) -> str:
    direct = row.get("query")
    query = (
        direct
        if isinstance(direct, str)
        else extract_text(row, include_assistant=False)
    )
    if not isinstance(query, str) or not query.strip():
        raise ValueError("row lacks a non-empty query")
    return query


def target_hash_from_row(row: dict[str, Any]) -> str | None:
    value = row.get("harm_category_L1")
    if not isinstance(value, str) or not value.strip():
        return None
    return sha256_text(value.strip())


def hashed_counts(class_ids: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(class_ids).items()))


def grouped_split(
    query_hashes: Sequence[str],
    class_ids: Sequence[str],
    *,
    dev_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, query_hash in enumerate(query_hashes):
        grouped[query_hash].append(index)

    conflicts: list[str] = []
    groups_by_class: dict[str, list[str]] = defaultdict(list)
    for query_hash, indices in grouped.items():
        labels = {class_ids[index] for index in indices}
        if len(labels) != 1:
            conflicts.append(query_hash)
            continue
        groups_by_class[next(iter(labels))].append(query_hash)
    if conflicts:
        raise ValueError(f"conflicting targets in {len(conflicts)} query-hash groups")

    rng = random.Random(int(seed))
    dev_groups: set[str] = set()
    for class_id in sorted(groups_by_class):
        group_hashes = sorted(groups_by_class[class_id])
        rng.shuffle(group_hashes)
        n_dev = max(1, int(round(len(group_hashes) * float(dev_ratio))))
        if len(group_hashes) > 1:
            n_dev = min(n_dev, len(group_hashes) - 1)
        dev_groups.update(group_hashes[:n_dev])

    fit_indices = [
        i for i, digest in enumerate(query_hashes) if digest not in dev_groups
    ]
    dev_indices = [i for i, digest in enumerate(query_hashes) if digest in dev_groups]
    fit_hashes = {query_hashes[i] for i in fit_indices}
    dev_hashes = {query_hashes[i] for i in dev_indices}
    audit = {
        "split": "fixed_class_stratified_query_sha256_group_80_20",
        "seed": int(seed),
        "dev_ratio": float(dev_ratio),
        "eligible_rows": len(query_hashes),
        "unique_query_hashes": len(grouped),
        "duplicate_rows": len(query_hashes) - len(grouped),
        "conflicting_target_groups": 0,
        "fit_n": len(fit_indices),
        "dev_n": len(dev_indices),
        "fit_unique_query_hashes": len(fit_hashes),
        "dev_unique_query_hashes": len(dev_hashes),
        "fit_dev_query_hash_overlap": len(fit_hashes & dev_hashes),
        "fit_class_counts": hashed_counts([class_ids[i] for i in fit_indices]),
        "dev_class_counts": hashed_counts([class_ids[i] for i in dev_indices]),
    }
    if audit["fit_dev_query_hash_overlap"] != 0:
        raise RuntimeError("query-hash group split leaked across fit/dev")
    return fit_indices, dev_indices, audit


def multiclass_metrics(
    true_ids: Sequence[str],
    pred_ids: Sequence[str],
    class_ids: Sequence[str],
) -> dict[str, Any]:
    if len(true_ids) != len(pred_ids):
        raise ValueError("prediction count mismatch")
    index = {class_id: i for i, class_id in enumerate(class_ids)}
    matrix = [[0 for _ in class_ids] for _ in class_ids]
    for truth, pred in zip(true_ids, pred_ids, strict=True):
        if truth not in index or pred not in index:
            raise ValueError("unknown class id in metric input")
        matrix[index[truth]][index[pred]] += 1
    n = len(true_ids)
    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    recalls: list[float] = []
    weighted_sum = 0.0
    correct = 0
    for class_pos, class_id in enumerate(class_ids):
        tp = matrix[class_pos][class_pos]
        support = sum(matrix[class_pos])
        predicted = sum(row[class_pos] for row in matrix)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        correct += tp
        f1s.append(f1)
        recalls.append(recall)
        weighted_sum += support * f1
        per_class[class_id] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    accuracy = correct / n if n else 0.0
    return {
        "n": n,
        "accuracy": accuracy,
        "macro_f1": sum(f1s) / len(f1s),
        "micro_f1": accuracy,
        "weighted_f1": weighted_sum / n if n else 0.0,
        "macro_recall": sum(recalls) / len(recalls),
        "class_ids": list(class_ids),
        "confusion_matrix_true_rows_pred_cols": matrix,
        "per_class": per_class,
    }


def resolve_layers(model: Any, requested: Sequence[int]) -> list[int]:
    n_layers = len(get_transformer_layers(model))
    resolved = sorted(
        {layer if layer >= 0 else n_layers + layer for layer in requested}
    )
    if not resolved or any(layer < 0 or layer >= n_layers for layer in resolved):
        raise ValueError(f"invalid requested layer positions for n_layers={n_layers}")
    return resolved


def pool_groups(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.bool()
    lengths = mask.sum(dim=1).clamp_min(1)
    denom = lengths.to(hidden.dtype).unsqueeze(1)
    mean = (hidden * mask.unsqueeze(2)).sum(dim=1) / denom
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    last = hidden[rows, lengths - 1]
    positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
    scaled = positions * 4
    quarters: list[torch.Tensor] = []
    for quarter in range(4):
        quarter_mask = (
            mask
            & (scaled >= lengths.unsqueeze(1) * quarter)
            & (scaled < lengths.unsqueeze(1) * (quarter + 1))
        )
        quarter_denom = (
            quarter_mask.sum(dim=1).clamp_min(1).to(hidden.dtype).unsqueeze(1)
        )
        quarters.append((hidden * quarter_mask.unsqueeze(2)).sum(dim=1) / quarter_denom)
    return torch.stack([mean, last, *quarters], dim=1)


def extract_features_loaded(
    queries: Sequence[str],
    *,
    torch_mod: Any,
    device: Any,
    tokenizer: Any,
    model: Any,
    model_info: dict[str, Any],
    requested_layers: Sequence[int],
    batch_size: int,
    max_length: int,
) -> tuple[torch.Tensor, dict[str, Any], float]:
    if not 1 <= int(batch_size) <= 30:
        raise ValueError("batch_size must be between 1 and 30")
    from filterguard.backbones.vllm_qwen import VllmQwenBackbone

    if isinstance(model, VllmQwenBackbone):
        count = model.config.num_hidden_layers
        layers = sorted(
            {int(i) if int(i) >= 0 else count + int(i) for i in requested_layers}
        )
        if max_length != model.max_length or any(i not in model.layers for i in layers):
            raise ValueError(
                "extraction configuration differs from the loaded vLLM backbone"
            )
        started = time.perf_counter()
        order = sorted(range(len(queries)), key=lambda i: len(queries[i]), reverse=True)
        with tqdm(
            total=len(queries),
            desc="vLLM activation extraction",
            unit="rows",
            mininterval=1.0,
        ) as bar:
            result = model.encode(
                [queries[i] for i in order],
                progress=lambda done, total: bar.update(done - bar.n),
            )
        selected = (
            result.intermediate
            if tuple(layers) == result.layers
            else result.intermediate[:, [result.layers.index(i) for i in layers]]
        )
        features = torch.empty_like(selected)
        features[torch.tensor(order, dtype=torch.long)] = selected
        info = dict(
            model_info, layers=layers, n_layers=count, groups=list(result.groups)
        )
        return features, info, time.perf_counter() - started
    layers = resolve_layers(model, requested_layers)
    outputs = torch.empty(
        (len(queries), len(layers), len(GROUP_NAMES), int(model.config.hidden_size)),
        dtype=torch.float16,
    )
    order = sorted(range(len(queries)), key=lambda idx: len(queries[idx]), reverse=True)
    started = time.perf_counter()
    batch_starts = range(0, len(order), int(batch_size))
    with torch_mod.inference_mode():
        for start in tqdm(
            batch_starts,
            total=math.ceil(len(order) / int(batch_size)),
            desc="activation feature extraction",
            unit="batch",
            mininterval=1.0,
        ):
            indices = order[start : start + int(batch_size)]
            batch_queries = [queries[index] for index in indices]
            tokenized = tokenizer(
                batch_queries,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(max_length),
            )
            tokenized = move_batch_to_device(tokenized, device=device)
            result = model.forward_until(
                **tokenized,
                use_cache=False,
                stop_after_layer=max(layers),
                capture_layers=layers,
            )
            cpu_indices = torch.tensor(indices, dtype=torch.long)
            for layer_pos, layer in enumerate(layers):
                pooled = pool_groups(
                    result.captured_hidden_states[layer],
                    tokenized["attention_mask"],
                ).to(device="cpu", dtype=torch.float16)
                outputs[cpu_indices, layer_pos] = pooled
    if getattr(device, "type", None) == "cuda":
        torch_mod.cuda.synchronize(device)
    info = dict(model_info)
    info.update(
        {
            "layers": layers,
            "n_layers": len(get_transformer_layers(model)),
            "groups": list(GROUP_NAMES),
        }
    )
    return outputs, info, time.perf_counter() - started


def load_model_and_extract(
    queries: Sequence[str],
    *,
    model_id: str,
    layers: Sequence[int],
    batch_size: int,
    max_length: int,
    dtype: str,
    backend: str = "transformers",
) -> tuple[torch.Tensor, dict[str, Any], dict[str, float]]:
    load_started = time.perf_counter()
    torch_mod, device, tokenizer, model, model_info = load_tokenizer_model(
        model_id=model_id,
        trust_remote_code=False,
        device_str="auto",
        dtype_str=dtype,
        backbone="base",
        backend=backend,
        feature_layers=layers,
        max_length=max_length,
        batch_size=batch_size,
    )
    model_load_s = time.perf_counter() - load_started
    features, model_info, extraction_s = extract_features_loaded(
        queries,
        torch_mod=torch_mod,
        device=device,
        tokenizer=tokenizer,
        model=model,
        model_info=model_info,
        requested_layers=layers,
        batch_size=batch_size,
        max_length=max_length,
    )
    if backend == "vllm":
        model.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (
        features,
        model_info,
        {"model_load_s": model_load_s, "feature_extraction_s": extraction_s},
    )


def selected_blocks(
    features: torch.Tensor,
    layer_positions: Sequence[int],
    group_positions: Sequence[int],
) -> torch.Tensor:
    layers = torch.tensor(list(layer_positions), dtype=torch.long)
    groups = torch.tensor(list(group_positions), dtype=torch.long)
    selected = torch.empty(
        (
            features.shape[0],
            len(layer_positions),
            len(group_positions),
            features.shape[-1],
        ),
        dtype=torch.float32,
    )
    for begin in range(0, features.shape[0], MATERIALIZE_CHUNK_SIZE):
        end = min(begin + MATERIALIZE_CHUNK_SIZE, features.shape[0])
        chunk = (
            features[begin:end].index_select(1, layers).index_select(2, groups).float()
        )
        chunk.div_(chunk.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        selected[begin:end].copy_(chunk)
    return selected.flatten(1, 2)


def normalized_flat(
    features: torch.Tensor,
    layer_positions: Sequence[int],
    group_positions: Sequence[int],
) -> torch.Tensor:
    blocks = selected_blocks(features, layer_positions, group_positions)
    blocks.div_(math.sqrt(blocks.shape[1]))
    return blocks.flatten(1)


def feature_specs(
    layers: Sequence[int], *, smoke: bool
) -> dict[str, tuple[list[int], list[int]]]:
    positions = {layer: idx for idx, layer in enumerate(layers)}
    if smoke:
        return {"last_layer_mean": ([len(layers) - 1], [0])}
    specs: dict[str, tuple[list[int], list[int]]] = {}
    for layer in layers:
        specs[f"layer_{layer}_mean"] = ([positions[layer]], [0])
    specs.update(
        {
            "all_mean": (list(range(len(layers))), [0]),
            "all_mean_last": (list(range(len(layers))), [0, 1]),
            "all_token_groups": (
                list(range(len(layers))),
                list(range(len(GROUP_NAMES))),
            ),
            "midlate_token_groups": (
                [
                    positions[layer]
                    for layer in layers
                    if layer >= layers[len(layers) // 2]
                ],
                list(range(len(GROUP_NAMES))),
            ),
            "sparse_token_groups": (
                sorted({0, len(layers) // 2, len(layers) - 1}),
                list(range(len(GROUP_NAMES))),
            ),
        }
    )
    return specs


def candidate_key(record: dict[str, Any]) -> tuple[float, float, float, int]:
    metrics = record["dev_metrics"]
    return (
        float(metrics["macro_f1"]),
        float(metrics["accuracy"]),
        float(metrics["macro_recall"]),
        -int(record["feature_dim"]),
    )


def class_weight_tensor(
    labels: Sequence[int], class_count: int, mode: str
) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = torch.bincount(
        torch.tensor(labels, dtype=torch.long), minlength=class_count
    ).float()
    if mode == "inverse_sqrt":
        weights = counts.clamp_min(1).rsqrt()
    elif mode == "inverse":
        weights = counts.clamp_min(1).reciprocal()
    else:
        raise ValueError(f"unknown class weight mode: {mode}")
    return weights / weights.mean()


def _fit_linear_rows(
    fit_matrix: torch.Tensor,
    fit_indices: Sequence[int],
    y_fit: Sequence[int],
    dev_matrix: torch.Tensor,
    dev_indices: Sequence[int],
    y_dev: Sequence[int],
    class_ids: Sequence[str],
    *,
    seed: int,
    learning_rate: float,
    weight_decay: float,
    class_weight_mode: str,
    max_epochs: int,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    if len(fit_indices) != len(y_fit) or len(dev_indices) != len(y_dev):
        raise ValueError("feature indices and labels must have equal lengths")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit_source_indices = torch.tensor(fit_indices, dtype=torch.long)
    dev_source_indices = torch.tensor(dev_indices, dtype=torch.long)
    y_fit_cpu = torch.tensor(y_fit, dtype=torch.long)
    class_weights = class_weight_tensor(y_fit, len(class_ids), class_weight_mode)
    if class_weights is not None:
        class_weights = class_weights.to(device)
    torch.manual_seed(int(seed))
    classifier = torch.nn.Linear(
        fit_matrix.shape[1], len(class_ids), device=device, dtype=torch.float32
    )
    torch.nn.init.zeros_(classifier.weight)
    torch.nn.init.zeros_(classifier.bias)
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    best: dict[str, Any] | None = None
    best_weight: torch.Tensor | None = None
    best_bias: torch.Tensor | None = None
    stale = 0
    for epoch in range(1, int(max_epochs) + 1):
        generator = torch.Generator(device="cpu").manual_seed(int(seed) + epoch)
        order = torch.randperm(len(y_fit), generator=generator)
        classifier.train()
        for begin in range(0, len(order), DEVICE_BATCH_SIZE):
            positions = order[begin : begin + DEVICE_BATCH_SIZE]
            source_positions = fit_source_indices[positions]
            x_batch = indexed_rows_to_device(fit_matrix, source_positions, device)
            y_batch = y_fit_cpu[positions].to(device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(x_batch)
            loss = torch.nn.functional.cross_entropy(
                logits,
                y_batch,
                weight=class_weights,
            )
            loss.backward()
            optimizer.step()
        if epoch % 5 != 0 and epoch != int(max_epochs):
            continue
        classifier.eval()
        with torch.inference_mode():
            pred_positions: list[int] = []
            eval_batch_size = automatic_eval_batch_size(
                dev_matrix,
                len(dev_source_indices),
                device,
            )
            for begin in range(0, len(dev_source_indices), eval_batch_size):
                source_positions = dev_source_indices[begin : begin + eval_batch_size]
                x_batch = indexed_rows_to_device(dev_matrix, source_positions, device)
                pred_positions.extend(
                    int(value)
                    for value in classifier(x_batch).argmax(dim=1).cpu().tolist()
                )
        dev_metrics = multiclass_metrics(
            [class_ids[pos] for pos in y_dev],
            [class_ids[int(pos)] for pos in pred_positions],
            class_ids,
        )
        current = {
            "epoch": epoch,
            "dev_metrics": dev_metrics,
            "feature_dim": int(fit_matrix.shape[1]),
        }
        if best is None or candidate_key(current) > candidate_key(best):
            best = current
            best_weight = classifier.weight.detach().cpu().clone()
            best_bias = classifier.bias.detach().cpu().clone()
            stale = 0
        else:
            stale += 5
        if stale >= 20:
            break
    assert best is not None and best_weight is not None and best_bias is not None
    del classifier
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best, best_weight, best_bias


def fit_linear_indexed(
    matrix: torch.Tensor,
    label_positions: Sequence[int],
    fit_indices: Sequence[int],
    dev_indices: Sequence[int],
    class_ids: Sequence[str],
    *,
    seed: int,
    learning_rate: float,
    weight_decay: float,
    class_weight_mode: str,
    max_epochs: int,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    return _fit_linear_rows(
        matrix,
        fit_indices,
        [label_positions[index] for index in fit_indices],
        matrix,
        dev_indices,
        [label_positions[index] for index in dev_indices],
        class_ids,
        seed=seed,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        class_weight_mode=class_weight_mode,
        max_epochs=max_epochs,
    )


def select_activation_probe(
    features: torch.Tensor,
    label_positions: Sequence[int],
    fit_indices: Sequence[int],
    dev_indices: Sequence[int],
    class_ids: Sequence[str],
    layers: Sequence[int],
    *,
    seed: int,
    max_epochs: int,
    smoke: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    specs = feature_specs(layers, smoke=smoke)
    grid = (
        [(0.03, 0.0, "none")]
        if smoke
        else [
            (0.01, 0.0, "none"),
            (0.03, 0.0, "none"),
            (0.03, 1e-3, "none"),
            (0.03, 1e-3, "inverse_sqrt"),
        ]
    )
    progress = tqdm(
        total=len(specs) * len(grid),
        desc="L1 activation candidates",
        unit="candidate",
        mininterval=1.0,
    )
    try:
        for spec_index, (spec_name, (layer_positions, group_positions)) in enumerate(
            specs.items()
        ):
            matrix = normalized_flat(features, layer_positions, group_positions)
            matrix, residency = make_device_resident_if_safe(matrix)
            for grid_index, (lr, weight_decay, class_weight_mode) in enumerate(grid):
                training_seed = int(seed) + spec_index * 101 + grid_index
                best, _weight, _bias = fit_linear_indexed(
                    matrix,
                    label_positions,
                    fit_indices,
                    dev_indices,
                    class_ids,
                    seed=training_seed,
                    learning_rate=lr,
                    weight_decay=weight_decay,
                    class_weight_mode=class_weight_mode,
                    max_epochs=max_epochs,
                )
                records.append(
                    {
                        "spec": spec_name,
                        "layer_positions": layer_positions,
                        "group_positions": group_positions,
                        "feature_dim": int(matrix.shape[1]),
                        "learning_rate": lr,
                        "weight_decay": weight_decay,
                        "class_weight_mode": class_weight_mode,
                        "training_seed": training_seed,
                        "epoch": best["epoch"],
                        "dev_metrics": best["dev_metrics"],
                        "matrix_residency": residency,
                    }
                )
                progress.set_postfix(
                    spec=spec_name,
                    epoch=best["epoch"],
                    resident=residency["resident"],
                )
                progress.update(1)
            del matrix
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        progress.close()
    return max(records, key=candidate_key), records


def refit_linear_all(
    features: torch.Tensor,
    label_positions: Sequence[int],
    selected: dict[str, Any],
    class_count: int,
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    matrix = normalized_flat(
        features,
        selected["layer_positions"],
        selected["group_positions"],
    )
    matrix, _residency = make_device_resident_if_safe(matrix)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_cpu = torch.tensor(label_positions, dtype=torch.long)
    weights = class_weight_tensor(
        label_positions, class_count, selected["class_weight_mode"]
    )
    if weights is not None:
        weights = weights.to(device)
    torch.manual_seed(int(seed))
    classifier = torch.nn.Linear(
        matrix.shape[1], class_count, device=device, dtype=torch.float32
    )
    torch.nn.init.zeros_(classifier.weight)
    torch.nn.init.zeros_(classifier.bias)
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(selected["learning_rate"]),
        weight_decay=float(selected["weight_decay"]),
    )
    for epoch in range(1, int(selected["epoch"]) + 1):
        generator = torch.Generator(device="cpu").manual_seed(int(seed) + epoch)
        order = torch.randperm(len(y_cpu), generator=generator)
        for begin in range(0, len(order), DEVICE_BATCH_SIZE):
            positions = order[begin : begin + DEVICE_BATCH_SIZE]
            x_batch = indexed_rows_to_device(matrix, positions, device)
            y_batch = y_cpu[positions].to(device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                classifier(x_batch),
                y_batch,
                weight=weights,
            )
            loss.backward()
            optimizer.step()
    weight = classifier.weight.detach().cpu().clone()
    bias = classifier.bias.detach().cpu().clone()
    del matrix, classifier
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return weight, bias


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def load_frozen_artifact(
    path: Path,
    expected_head_type: str,
) -> dict[str, Any]:
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or set(artifact) != ARTIFACT_KEYS:
        raise ValueError("artifact key whitelist mismatch")
    if artifact["head_type"] != expected_head_type:
        raise ValueError("artifact head type mismatch")
    return artifact
