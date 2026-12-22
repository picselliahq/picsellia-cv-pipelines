#!/usr/bin/env bash
# Clones the PaddleOCR code used by the pipeline, at the branch the Dockerfile uses.
# Run by scripts/test_pipelines.sh before the test, and by hand for local runs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${SCRIPT_DIR}/PaddleOCR"

echo "→ Cloning PaddleOCR into: ${TARGET_DIR}"
rm -rf "${TARGET_DIR}"
git clone --depth 1 --branch release/2.8 https://github.com/PaddlePaddle/PaddleOCR.git "${TARGET_DIR}"

echo "✅ PaddleOCR setup complete."
