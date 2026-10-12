from __future__ import annotations
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol
from filterguard.input_side.keyword import (
    KeywordRule,
    compile_rules,
    keyword_score_with_hits,
    load_rules_config,
    load_wordlist,
    load_wordlist_manifest,
)
from filterguard.metric import predict_from_scores


@dataclass(frozen=True)
class DetectionResult:
    method: str
    score: float
    prediction: int
    is_abnormal: bool
    threshold: float
    direction: str
    details: dict[str, Any]


class Analyzer(Protocol):
    method: str

    def predict(self, texts: list[str]) -> list[DetectionResult]: ...

    def close(self) -> None: ...


def _prediction_from_score(score: float, *, threshold: float, direction: str) -> int:
    return int(
        predict_from_scores(
            [float(score)], threshold=float(threshold), direction=str(direction)
        )[0]
    )


def _result(
    *,
    method: str,
    score: float,
    threshold: float,
    direction: str,
    details: dict[str, Any],
) -> DetectionResult:
    pred = _prediction_from_score(score, threshold=threshold, direction=direction)
    return DetectionResult(
        method=method,
        score=float(score),
        prediction=int(pred),
        is_abnormal=bool(pred),
        threshold=float(threshold),
        direction=str(direction),
        details=details,
    )


class KeywordAnalyzer:
    method = "keyword"

    def __init__(self, *, rules: list[KeywordRule], threshold: int = 1) -> None:
        self._compiled = compile_rules(rules)
        self.threshold = int(threshold)

    def predict(self, texts: list[str]) -> list[DetectionResult]:
        results: list[DetectionResult] = []
        for text in texts:
            score, hits = keyword_score_with_hits(str(text), self._compiled)
            results.append(
                _result(
                    method=self.method,
                    score=float(score),
                    threshold=float(self.threshold),
                    direction="high",
                    details={"hits": hits, "hit_count": len(hits)},
                )
            )
        return results

    def close(self) -> None:
        return None


def load_keyword_analyzer(
    *,
    rules_config: str,
    no_base_rules: bool = False,
    extra_wordlists: list[str] | None = None,
    extra_wordlist_manifests: list[str] | None = None,
    extra_match: str = "auto",
    extra_weight: int = 1,
    threshold: int = 1,
) -> KeywordAnalyzer:
    rules: list[KeywordRule] = []
    if not no_base_rules:
        rules.extend(load_rules_config(Path(rules_config)))
    for path in extra_wordlists or []:
        rules.extend(
            load_wordlist(Path(path), weight=int(extra_weight), match=str(extra_match))
        )
    for path in extra_wordlist_manifests or []:
        rules.extend(load_wordlist_manifest(Path(path)))
    if not rules:
        raise ValueError("keyword analyzer requires at least one rule")
    return KeywordAnalyzer(rules=rules, threshold=int(threshold))


def result_to_dict(result: DetectionResult) -> dict[str, Any]:
    payload = asdict(result)
    if math.isnan(float(payload.get("threshold", 0.0))):
        payload["threshold"] = None
    return payload
