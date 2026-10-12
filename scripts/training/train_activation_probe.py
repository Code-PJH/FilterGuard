"""Train the L1 predictor and L1-positive versus all-negative Activation Probe."""

import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--backend", choices=["transformers", "vllm"], default="transformers"
    )
    parser.add_argument("--layers", default="3,7,11,15,19,23,27,31,35")
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--dev-ratio", type=float, default=0.2)
    parser.add_argument("--l1-epochs", type=int, default=80)
    parser.add_argument("--binary-epochs", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "src")]
    import torch
    from filterguard.data import abnormal_label
    from filterguard.middle.training import l1_query_only_heads as l1
    from filterguard.middle.training import predicted_l1_binary_router as binary
    from filterguard.output_side.policies import DEFAULT_L1_POLICIES, trim_policy_label

    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("output directory must be empty")
    (out / "l1_predictors").mkdir(parents=True, exist_ok=True)
    (out / "binary_routers").mkdir(parents=True, exist_ok=True)
    rows = l1.load_jsonl(Path(args.train_path))
    queries = [l1.query_from_row(r) for r in rows]
    hashes = [l1.sha256_text(q) for q in queries]
    targets = [l1.target_hash_from_row(r) for r in rows]
    eligible = [i for i, t in enumerate(targets) if t is not None]
    vocabulary = sorted(set(targets[i] for i in eligible))
    if len(vocabulary) != 4:
        raise ValueError("training requires the four supported L1 categories")
    names_by_hash = {
        targets[i]: str(rows[i]["harm_category_L1"]).strip() for i in eligible
    }
    class_labels = [names_by_hash[h] for h in vocabulary]
    if set(map(trim_policy_label, class_labels)) != set(DEFAULT_L1_POLICIES):
        raise ValueError("training requires the four supported L1 category names")
    class_ids = [f"c{i:02d}" for i in range(len(vocabulary))]
    mapping = dict(zip(vocabulary, class_ids))
    true_l1 = [mapping.get(t) for t in targets]
    labels = [abnormal_label(r) for r in rows]
    features, model_info, timing = l1.load_model_and_extract(
        queries,
        model_id=args.model_id,
        layers=[int(x) for x in args.layers.split(",")],
        batch_size=args.batch_size,
        max_length=args.max_length,
        dtype=args.dtype,
        backend=args.backend,
    )
    l1_features = features if len(eligible) == len(rows) else features[eligible]
    positions = [vocabulary.index(targets[i]) for i in eligible]
    fit, dev, l1_split = l1.grouped_split(
        [hashes[i] for i in eligible],
        [true_l1[i] for i in eligible],
        dev_ratio=args.dev_ratio,
        seed=args.seed,
    )
    selected, candidates = l1.select_activation_probe(
        l1_features,
        positions,
        fit,
        dev,
        class_ids,
        model_info["layers"],
        seed=args.seed,
        max_epochs=args.l1_epochs,
        smoke=args.smoke,
    )
    weight, bias = l1.refit_linear_all(
        l1_features, positions, selected, len(class_ids), seed=args.seed + 9001
    )
    config = dict(
        model_id=args.model_id,
        layers=model_info["layers"],
        groups=list(l1.GROUP_NAMES),
        batch_size=args.batch_size,
        max_length=args.max_length,
        dtype=args.dtype,
        split_seed=args.seed,
        dev_ratio=args.dev_ratio,
        class_labels=class_labels,
    )
    l1_artifact = dict(
        format_version=1,
        head_type="linear_activation_probe_multiclass",
        config=config | {"selected_spec": selected["spec"]},
        class_ids=class_ids,
        class_hashes=vocabulary,
        layer_positions=selected["layer_positions"],
        group_positions=selected["group_positions"],
        parameters={"weight": weight, "bias": bias},
    )
    torch.save(l1_artifact, out / "l1_predictors/activation_probe_l1_artifact.pt")
    predicted, _ = binary.predicted_l1_ids(features, l1_artifact)
    fit, dev, binary_split = binary.grouped_binary_split(
        hashes, labels, true_l1, dev_ratio=args.dev_ratio, seed=args.seed
    )
    results = []
    for spec_index, (name, (layers, groups)) in enumerate(
        binary.feature_specs(model_info["layers"], smoke=args.smoke).items()
    ):
        matrix = l1.normalized_flat(features, layers, groups)
        matrix, _ = l1.make_device_resident_if_safe(matrix)
        grid = (
            [(0.0, "none")]
            if args.smoke
            else [(0.0, "none"), (1e-3, "none"), (1e-3, "inverse_sqrt")]
        )
        for grid_index, (decay, class_weight) in enumerate(grid):
            metrics, routes = binary.activation_candidate(
                matrix=matrix,
                strategy="l1_positive_vs_all_negative",
                fit_indices=fit,
                dev_indices=dev,
                predicted_l1=predicted,
                class_ids=class_ids,
                binary_labels=labels,
                true_l1_ids=true_l1,
                seed=args.seed + 20000 + spec_index * 1000 + grid_index * 100,
                epochs=args.binary_epochs,
                learning_rate=0.03,
                weight_decay=decay,
                class_weight_mode=class_weight,
            )
            record = dict(
                spec=name,
                layer_positions=layers,
                group_positions=groups,
                feature_dim=int(matrix.shape[1]),
                dev=metrics,
                weight_decay=decay,
                class_weight_mode=class_weight,
            )
            results.append((record, routes))
            print(
                f'binary candidate={len(results)} dev_acc={metrics["metrics"]["acc"]:.4f}',
                flush=True,
            )
        del matrix
    best, routes = max(results, key=lambda item: binary.selection_key(item[0]))
    artifact = dict(
        format_version=1,
        head_family="activation_probe",
        strategy="l1_positive_vs_all_negative",
        config=config | {"parameters_fit_scope": "fit_split_only"},
        class_ids=class_ids,
        class_hashes=vocabulary,
        layer_positions=best["layer_positions"],
        group_positions=best["group_positions"],
        routes=routes,
    )
    torch.save(
        artifact,
        out
        / "binary_routers/activation_probe__l1_positive_vs_all_negative_artifact.pt",
    )
    l1.write_json(
        out / "training_summary.json",
        dict(
            l1_selected=selected,
            l1_candidates=candidates,
            l1_split=l1_split,
            binary_selected=best,
            binary_candidates=[r for r, _ in results],
            binary_split=binary_split,
            feature_timing=timing,
        ),
    )
    print("Saved Activation Probe heads:", out, flush=True)


if __name__ == "__main__":
    main()
