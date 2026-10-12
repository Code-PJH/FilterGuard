#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FILTERGUARD_ROOT="${FILTERGUARD_ROOT:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}"
FILTERGUARD_PYTHON="${FILTERGUARD_PYTHON:-python3}"

export PYTHONPATH="${FILTERGUARD_ROOT}:${FILTERGUARD_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

exec "${FILTERGUARD_PYTHON}" -u -m interface.server.detection_http \
  --methods keyword,activation_probe,policy_hypernet \
  --host "${FILTERGUARD_HOST:-0.0.0.0}" \
  --port "${FILTERGUARD_PORT:-6006}" \
  --backend "${FILTERGUARD_BACKEND:-transformers}" \
  --device "${FILTERGUARD_DEVICE:-auto}" \
  --dtype "${FILTERGUARD_DTYPE:-artifact}" \
  --batch-size "${FILTERGUARD_BATCH_SIZE:-30}" \
  "$@"
