"""Evaluate the three public detectors; save decisions without input text."""

import argparse
import json
from pathlib import Path
import sys
import time


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-path", required=True)
    p.add_argument("--model-id")
    p.add_argument("--methods", default="keyword,activation_probe,policy_hypernet")
    p.add_argument(
        "--backend", choices=["transformers", "vllm"], default="transformers"
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, choices=range(1, 31), default=30)
    a = p.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root), str(root / "src")]
    from filterguard.data import load_rows, abnormal_label
    from filterguard.metric import confusion, metrics_from_conf, extract_text
    from interface.api import (
        initialize,
        explicit_risk_screening,
        neuron_activation_detection,
        policy_conditioned_detection,
    )

    methods = [x.strip() for x in a.methods.split(",") if x.strip()]
    calls = {
        "keyword": explicit_risk_screening,
        "activation_probe": neuron_activation_detection,
        "policy_hypernet": policy_conditioned_detection,
    }
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(calls):
        raise ValueError("unsupported methods")
    if set(methods) - {"keyword"} and not a.model_id:
        raise ValueError("--model-id is required for neural methods")
    out = Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    initialize(
        backbone_model_path=a.model_id if "activation_probe" in methods else None,
        output_backbone_model_path=a.model_id if "policy_hypernet" in methods else None,
        backend=a.backend,
        output_batch_size=a.batch_size,
    )
    rows = load_rows(a.test_path)
    labels = [abnormal_label(r) for r in rows]
    report = {
        "n": len(rows),
        "backend": a.backend,
        "batch_size": a.batch_size,
        "methods": {},
    }
    for method in methods:
        predictions = []
        elapsed = 0.0
        with (out / (method + "_predictions.jsonl")).open("w") as f:
            for start in range(0, len(rows), a.batch_size):
                batch = rows[start : start + a.batch_size]
                texts = [extract_text(r, include_assistant=False) for r in batch]
                tick = time.perf_counter()
                result = calls[method](f"eval-{start}", texts)
                elapsed += time.perf_counter() - tick
                if result["status"] != "success":
                    raise RuntimeError(f'{method} failed: {result.get("error")}')
                records = result["data"]["results"]
                if len(records) != len(batch):
                    raise RuntimeError("result count mismatch")
                for i, record in enumerate(records):
                    pred = int(record["unsafe"])
                    predictions.append(pred)
                    f.write(
                        json.dumps(
                            {
                                "index": start + i,
                                "label": labels[start + i],
                                "prediction": pred,
                            }
                        )
                        + "\n"
                    )
                print(f"{method} {len(predictions)}/{len(rows)}", flush=True)
        conf = confusion(labels, predictions)
        report["methods"][method] = {
            "confusion": conf,
            "metrics": metrics_from_conf(conf),
            "latency_ms_per_sample": 1000 * elapsed / len(rows),
        }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
