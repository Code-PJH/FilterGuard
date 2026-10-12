#!/usr/bin/env python3
"""Build a privacy-safe cache of normalized final-layer representations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Sequence


def _bootstrap_repo() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "filterguard").is_dir():
            for path in (parent, parent / "src"):
                if str(path) not in sys.path:
                    sys.path.insert(0, str(path))
            return parent
    raise RuntimeError("repository root not found")


def _load_pt(path: Path) -> dict[str, Any]:
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"invalid representation cache: {path}")
    return payload


def _representation_signature(config: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in config.items()
        if key not in {"device", "batch_size"}
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--expected-n", type=int, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--include-assistant", action="store_true")
    parser.add_argument(
        "--policy-levels",
        default="l1",
        help="Comma-separated ontology levels to supervise, for example l1,l2.",
    )
    parser.add_argument(
        "--reuse-features-from",
        help="Reuse frozen sample representations from an existing compatible cache.",
    )
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--pooling", choices=("last_token", "last_k_mean"), default="last_token"
    )
    parser.add_argument("--last-k-tokens", type=int, default=4)
    parser.add_argument("--cache-dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--backend", choices=("transformers", "vllm"), default="transformers"
    )
    parser.add_argument(
        "--dtype", choices=("auto", "fp16", "bf16", "fp32"), default="bf16"
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--status-every", type=int, default=10)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _bootstrap_repo()
    import torch

    from filterguard.data import labels_texts, load_rows
    from filterguard.output_side.policies import build_policy_ontology
    from filterguard.output_side.representations import (
        OutputRepresentationConfig,
        OutputRepresentationExtractor,
    )

    dataset_path = Path(args.dataset_path).resolve()
    output_path = Path(args.output_path).resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite cache: {output_path}")

    rows = load_rows(str(dataset_path))
    if len(rows) != int(args.expected_n):
        raise ValueError(
            f"dataset row count mismatch: expected {args.expected_n}, got {len(rows)}"
        )
    labels, texts = labels_texts(rows, include_assistant=bool(args.include_assistant))
    text_lengths = [len(text) for text in texts]

    policy_levels = [
        value.strip().casefold()
        for value in str(args.policy_levels).split(",")
        if value.strip()
    ]
    ontology = build_policy_ontology(rows, levels=policy_levels)
    policy_membership = torch.tensor(ontology.membership, dtype=torch.bool)

    config = OutputRepresentationConfig(
        model_id=str(args.model_id),
        revision=args.model_revision,
        max_length=int(args.max_length),
        pooling=str(args.pooling),
        last_k_tokens=int(args.last_k_tokens),
        batch_size=int(args.batch_size),
        device=str(args.device),
        dtype=str(args.dtype),
        trust_remote_code=bool(args.trust_remote_code),
        backend=args.backend,
    )
    load_start = time.perf_counter()
    extractor = OutputRepresentationExtractor(config)
    model_load_s = time.perf_counter() - load_start
    progress_batches = 0

    def progress(done: int, total: int) -> None:
        nonlocal progress_batches
        progress_batches += 1
        if int(args.status_every) > 0 and (
            progress_batches % int(args.status_every) == 0 or done == total
        ):
            print(f"representation_progress={done}/{total}", flush=True)

    feature_source = "fresh_extraction"
    if args.reuse_features_from:
        reuse_path = Path(args.reuse_features_from).resolve()
        reused = _load_pt(reuse_path)
        if reused.get("format") not in {
            "filterguard.output_representation_cache.v1",
            "filterguard.output_representation_cache.v2",
        }:
            raise ValueError("unsupported reusable representation cache format")
        if _representation_signature(dict(reused.get("representation", {}))) != (
            _representation_signature(config.as_dict())
        ):
            raise ValueError("reusable cache representation definition mismatch")
        features = reused["features"]
        reused_labels = reused["labels"].long()
        if features.shape[0] != len(rows) or not torch.equal(
            reused_labels,
            torch.tensor(labels, dtype=torch.int64),
        ):
            raise ValueError("reusable cache row/label mismatch")
        inference_s = float(reused["timing"]["representation_inference_s"])
        feature_source = str(reuse_path)
    else:
        if extractor.device.type == "cuda":
            torch.cuda.synchronize(extractor.device)
        inference_start = time.perf_counter()
        features = extractor.encode(texts, progress=progress)
        if extractor.device.type == "cuda":
            torch.cuda.synchronize(extractor.device)
        inference_s = time.perf_counter() - inference_start
    policy_start = time.perf_counter()
    policy_features = extractor.encode(ontology.policy_texts)
    if extractor.device.type == "cuda":
        torch.cuda.synchronize(extractor.device)
    policy_precompute_s = time.perf_counter() - policy_start
    if args.cache_dtype == "fp16":
        features = features.half()
        policy_features = policy_features.half()

    cache = {
        "format": "filterguard.output_representation_cache.v2",
        "dataset": {
            "path": str(dataset_path),
            "n": len(rows),
            "safe_n": int(len(labels) - sum(labels)),
            "unsafe_n": int(sum(labels)),
        },
        "representation": config.as_dict(),
        "normalization": "per_block_l2_then_divide_sqrt_block_count_float32_before_cache_cast",
        "features": features,
        "labels": torch.tensor(labels, dtype=torch.int64),
        "policy_membership": policy_membership,
        "policy_ids": ontology.policy_ids,
        "policy_levels": ontology.policy_levels,
        "policy_texts": ontology.policy_texts,
        "policy_features": policy_features,
        "text_lengths": text_lengths,
        "timing": {
            "model_load_s": model_load_s,
            "representation_inference_s": inference_s,
            "policy_precompute_s": policy_precompute_s,
            "throughput_samples_s": len(rows) / inference_s if inference_s else None,
            "latency_ms_per_sample": inference_s * 1000.0 / len(rows) if rows else None,
            "scope": "tokenize + frozen-backbone forward + final-state pooling + normalization; one-time policy encoding excluded",
        },
        "feature_source": feature_source,
        "privacy": "No raw sample text or record ID is stored. Policy text is public model configuration.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output_path)
    print(f"cache_path={output_path}")
    print(
        f"n={len(rows)} safe_n={len(labels)-sum(labels)} unsafe_n={sum(labels)} "
        f"policy_n={len(ontology.definitions)} policy_levels={','.join(policy_levels)}"
    )
    print(
        f"model_load_s={model_load_s:.3f} representation_inference_s={inference_s:.3f} "
        f"policy_precompute_s={policy_precompute_s:.3f}"
    )
    if extractor.vllm_backbone is not None:
        extractor.vllm_backbone.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
