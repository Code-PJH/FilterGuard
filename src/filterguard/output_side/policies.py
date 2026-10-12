"""Policy ontology preparation for output-side representation heads."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

POLICY_FIELDS = {
    "l1": "harm_category_L1",
    "l2": "harm_category_L2",
}


DEFAULT_L1_POLICIES = (
    "CBRNE",
    "Explicit Harmful Injection",
    "Implicit Bias Contamination",
    "Factual Misleading and Hallucination Contamination",
)


@dataclass(frozen=True)
class PolicyDefinition:
    policy_id: str
    level: str
    source_label: str
    text: str


@dataclass(frozen=True)
class PolicyOntology:
    definitions: tuple[PolicyDefinition, ...]
    membership: tuple[tuple[bool, ...], ...]

    @property
    def policy_ids(self) -> list[str]:
        return [definition.policy_id for definition in self.definitions]

    @property
    def policy_levels(self) -> list[str]:
        return [definition.level for definition in self.definitions]

    @property
    def policy_texts(self) -> list[str]:
        return [definition.text for definition in self.definitions]


def normalized_label(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return " ".join(value.strip().split())


def trim_policy_label(value: str) -> str:
    """Remove dataset ontology codes while preserving the policy wording."""

    description = normalized_label(value)
    if description is None:
        raise ValueError("policy label must be a non-empty string")
    description = re.sub(
        r"(?i)^L[12][-_ ]*\d+\s*(?::|[-–—])?\s*",
        "",
        description,
    )
    description = re.sub(r"^[A-Z]\s*:\s*", "", description)
    description = description.strip().rstrip(".。")
    if not description:
        raise ValueError("policy label is empty after removing ontology codes")
    return description


def build_policy_ontology(
    rows: Sequence[dict[str, Any]],
    *,
    levels: Sequence[str],
) -> PolicyOntology:
    normalized_levels = [str(level).strip().casefold() for level in levels]
    if not normalized_levels or len(normalized_levels) != len(set(normalized_levels)):
        raise ValueError("policy levels must be a non-empty unique sequence")
    unknown = sorted(set(normalized_levels) - set(POLICY_FIELDS))
    if unknown:
        raise ValueError(f"unsupported policy levels: {unknown}")

    labels_by_level: dict[str, set[str]] = {level: set() for level in normalized_levels}
    normalized_rows: list[dict[str, str | None]] = []
    for row in rows:
        values: dict[str, str | None] = {}
        for level in normalized_levels:
            value = normalized_label(row.get(POLICY_FIELDS[level]))
            values[level] = value
            if value is not None:
                labels_by_level[level].add(value)
        normalized_rows.append(values)

    definitions: list[PolicyDefinition] = []
    lookup: dict[tuple[str, str], int] = {}
    for level in normalized_levels:
        for label in sorted(labels_by_level[level]):
            index = len(definitions)
            policy_id = f"policy_{index:03d}"
            definitions.append(
                PolicyDefinition(
                    policy_id=policy_id,
                    level=level,
                    source_label=label,
                    text=trim_policy_label(label),
                )
            )
            lookup[(level, label)] = index
    if not definitions:
        raise ValueError("dataset contains no usable policy labels")

    membership: list[tuple[bool, ...]] = []
    for values in normalized_rows:
        active = [False] * len(definitions)
        for level, label in values.items():
            if label is not None:
                active[lookup[(level, label)]] = True
        membership.append(tuple(active))
    return PolicyOntology(tuple(definitions), tuple(membership))
