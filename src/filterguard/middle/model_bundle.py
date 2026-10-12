"""Locations of the two frozen Activation Probe heads."""

import os
from dataclasses import dataclass
from pathlib import Path

ACTIVATION_L1_RELATIVE_PATH = "l1_predictors/activation_probe_l1_artifact.pt"
BINARY_RELATIVE_PATH = (
    "binary_routers/activation_probe__l1_positive_vs_all_negative_artifact.pt"
)


@dataclass(frozen=True)
class PredictedL1ModelBundle:
    root: Path
    activation_l1_artifact: Path
    binary_artifact: Path


def load_predicted_l1_model_bundle(explicit_root=None):
    default = Path(__file__).resolve().parents[3] / "Models/activation_probe"
    root = (
        Path(explicit_root or os.environ.get("MODEL_BUNDLE_ROOT") or default)
        .expanduser()
        .resolve()
    )
    l1 = root / ACTIVATION_L1_RELATIVE_PATH
    binary = root / BINARY_RELATIVE_PATH
    for path in (l1, binary):
        if not path.is_file():
            raise FileNotFoundError(f"model artifact not found: {path}")
    return PredictedL1ModelBundle(root, l1, binary)
