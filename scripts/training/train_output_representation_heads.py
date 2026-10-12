"""Train the source-balanced Policy HyperNet over frozen representations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-cache", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=20260826)
    p.add_argument("--dev-ratio", type=float, default=0.2)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--hyper-hidden-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--aggregate-loss-weight", type=float, default=0.3)
    p.add_argument(
        "--source-balanced", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--threshold-rule",
        choices=["all_policies", "mixed_policy_lists"],
        default="all_policies",
    )
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "src")]
    import torch
    from filterguard.data import load_rows
    from filterguard.output_side.head_training import (
        HeadTrainingConfig,
        fit_head,
        stratified_binary_split,
    )
    from filterguard.output_side.representation_heads import PolicyHyperNetworkHead

    cache = torch.load(a.train_cache, map_location="cpu", weights_only=True)
    out = Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    labels = cache["labels"].long()
    fit, dev = stratified_binary_split(
        labels.tolist(), dev_ratio=a.dev_ratio, seed=a.seed
    )
    weights = None
    if a.source_balanced:
        rows = load_rows(cache["dataset"]["path"])
        if len(rows) != labels.numel():
            raise ValueError("source metadata count mismatch")
        sources = [str(r.get("source") or "__missing_source__").strip() for r in rows]
        counts = Counter((sources[i], int(labels[i])) for i in fit)
        weights = torch.zeros(labels.numel(), dtype=torch.float64)
        for i in fit:
            weights[i] = 1 / counts[sources[i], int(labels[i])]
    config = HeadTrainingConfig(
        epochs=a.epochs,
        batch_size=a.batch_size,
        learning_rate=a.learning_rate,
        weight_decay=a.weight_decay,
        patience=a.patience,
        seed=a.seed,
        device=a.device,
        aggregate_loss_weight=a.aggregate_loss_weight,
        policy_threshold_rule=a.threshold_rule,
    )
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    head = PolicyHyperNetworkHead(
        cache["features"].shape[1],
        cache["policy_features"].shape[1],
        hidden_dim=a.hidden_dim,
        hyper_hidden_dim=a.hyper_hidden_dim,
        dropout=a.dropout,
    )
    result = fit_head(
        head,
        cache["features"].float(),
        labels,
        train_indices=fit,
        dev_indices=dev,
        config=config,
        policy_features=cache["policy_features"].float(),
        policy_membership=cache["policy_membership"].bool(),
        policy_levels=cache["policy_levels"],
        train_sampling_weights=weights,
        progress=lambda e, n, t, d: print(
            f"epoch={e}/{n} train_loss={t:.6f} dev_loss={d:.6f}", flush=True
        ),
    )
    artifact = dict(
        format="filterguard.output_representation_head.v2",
        method_id=head.method_id,
        head_config=head.config(),
        state_dict=result.pop("state_dict"),
        threshold=result["threshold"],
        representation=cache["representation"],
        normalization=cache["normalization"],
        policy_features=cache["policy_features"],
        policy_ids=cache["policy_ids"],
        policy_levels=cache["policy_levels"],
        policy_texts=cache["policy_texts"],
        training=config.as_dict(),
        source_balanced=a.source_balanced,
    )
    torch.save(artifact, out / "output_representation__policy_hypernet_artifact.pt")
    (out / "training_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Saved Policy HyperNet:", out, flush=True)


if __name__ == "__main__":
    main()
