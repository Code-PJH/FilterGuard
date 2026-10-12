"""Command-line access to the three FilterGuard detectors."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

from filterguard.data import load_rows
from filterguard.metric import extract_text
from filterguard.service import load_keyword_analyzer, result_to_dict
from interface import source_calls


def _add_common_analyzer_args(parser):
    parser.add_argument(
        "--methods", default="keyword", help="keyword,activation_probe,policy_hypernet"
    )
    parser.add_argument(
        "--model-id", default=os.environ.get("FILTERGUARD_MODEL_ID", "")
    )
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--output-artifact", default=None)
    parser.add_argument(
        "--activation-method",
        choices=["predicted_l1_positive_vs_all_negative"],
        default="predicted_l1_positive_vs_all_negative",
    )
    parser.add_argument(
        "--backend", choices=["transformers", "vllm"], default="transformers"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        choices=["artifact", "auto", "fp16", "bf16", "fp32"],
        default="artifact",
    )
    parser.add_argument("--batch-size", type=int, choices=range(1, 31), default=30)
    parser.add_argument("--policy", action="append", default=None)
    parser.add_argument("--keyword-rules-config", default="")
    parser.add_argument("--keyword-threshold", type=int, default=1)


def _parse_methods(value):
    methods = [x.strip() for x in value.split(",") if x.strip()]
    if (
        not methods
        or len(methods) != len(set(methods))
        or set(methods) - {"keyword", "activation_probe", "policy_hypernet"}
    ):
        raise ValueError("choose keyword, activation_probe, or policy_hypernet")
    return methods


def build_analyzers(args):
    if "keyword" not in _parse_methods(args.methods):
        return {}
    from importlib.resources import files, as_file

    if args.keyword_rules_config:
        analyzer = load_keyword_analyzer(
            rules_config=args.keyword_rules_config, threshold=args.keyword_threshold
        )
    else:
        with as_file(
            files("filterguard.input_side").joinpath(
                "resources/keyword_rules_base.json"
            )
        ) as path:
            analyzer = load_keyword_analyzer(
                rules_config=str(path), threshold=args.keyword_threshold
            )
    return {"keyword": analyzer}


def _run_predict(args):
    method = args.method or _parse_methods(args.methods)[0]
    if method not in _parse_methods(args.methods):
        raise ValueError("selected method must be included in --methods")
    texts = list(args.text)
    if args.input_jsonl:
        texts.extend(
            extract_text(row, include_assistant=False)
            for row in load_rows(args.input_jsonl)
        )
    if not texts and not sys.stdin.isatty():
        texts = [sys.stdin.read().strip()]
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("provide --text, --input-jsonl, or stdin text")
    if len(texts) > 30:
        raise ValueError("at most 30 texts per invocation")
    if method in source_calls.SOURCE_METHODS:
        source_calls.initialize(args, [method])
        result = source_calls.detect(
            method, texts, task_id=args.task_id, policies=args.policy
        )
    else:
        from interface.api.application import DetectionApiApplication
        from interface.api.services import DetectionApiDispatcher

        app = DetectionApiApplication(
            DetectionApiDispatcher(keyword_analyzer=build_analyzers(args)["keyword"])
        )
        result = app.explicit_risk_screening({"task_id": args.task_id, "texts": texts})
    if args.jsonl and result["status"] == "success":
        for row in result["data"]["results"]:
            print(json.dumps(row, ensure_ascii=False))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "success" else 2


def _run_serve(args):
    from interface.server.detection_http import serve

    methods = _parse_methods(args.methods)
    source_calls.initialize(args, methods)
    serve(
        analyzers=build_analyzers(args),
        host=args.host,
        port=args.port,
        methods=methods,
        policies=args.policy,
    )
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="FilterGuard detection")
    sub = parser.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("predict")
    _add_common_analyzer_args(predict)
    predict.add_argument(
        "--method",
        choices=["keyword", "activation_probe", "policy_hypernet"],
        default="",
    )
    predict.add_argument("--text", action="append", default=[])
    predict.add_argument("--input-jsonl", default="")
    predict.add_argument("--task-id", default="cli")
    predict.add_argument("--jsonl", action="store_true")
    predict.set_defaults(func=_run_predict)
    server = sub.add_parser("serve")
    _add_common_analyzer_args(server)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=6006)
    server.set_defaults(func=_run_serve)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
