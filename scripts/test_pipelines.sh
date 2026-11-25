#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# Usage:
#   scripts/test_pipelines.sh --pipeline <name|all> \
#       [--organization ORG] [--env ENV] [--token TOKEN] [--report]
#
# Examples:
#   scripts/test_pipelines.sh --pipeline all \
#       --organization Picsellia_CI --env STAGING --token "$PXL_API_TOKEN"
#
#   scripts/test_pipelines.sh --pipeline yolov8/pre_annotation \
#       --organization Picsellia_CI --env STAGING --token "$PXL_API_TOKEN" --report
#
# The run_configs under tests/ hold @placeholders (dataset / model / datalake)
# that are resolved, by name, to the Picsellia_CI fixtures just before each
# test, see scripts/render_run_config.py. This needs a token (--token or
# PXL_API_TOKEN) to look the fixtures up.
# ---------------------------------------------------------------------------

command -v pxl-pipeline >/dev/null || { echo "❌ 'pxl-pipeline' not found in PATH"; exit 1; }

PIPE="all"                           # all | <top> | <top/sub>
ORGANIZATION="${ORGANIZATION:-Picsellia_CI}"
ENVIRONMENT="${ENVIRONMENT:-STAGING}"
TOKEN="${PXL_API_TOKEN:-}"           # can also be provided via --token
WRITE_REPORT=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pipeline)     PIPE="${2:-all}"; shift 2 ;;
    --organization) ORGANIZATION="${2:?--organization requires a value}"; shift 2 ;;
    --env)          ENVIRONMENT="${2:?--env requires a value}"; shift 2 ;;
    --token)        TOKEN="${2:?--token requires a value}"; shift 2 ;;
    --report)       WRITE_REPORT=true; shift ;;
    *) echo "Unknown argument: $1"; exit 2 ;;
  esac
done

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TESTS_DIR="$BASE_DIR/tests"
PIPELINES_DIR="$BASE_DIR/pipelines"
REPORT_FILE="$BASE_DIR/test_report.txt"
if [ "$WRITE_REPORT" = true ]; then
  : > "$REPORT_FILE"
fi

RESULTS=()
ANY_FAILURE=false

log_header() {
  echo "🧪 Tests dir:     $TESTS_DIR"
  echo "📦 Pipelines dir: $PIPELINES_DIR"
  echo "🎯 Selection:     ${PIPE}"
  echo "🏢 Organization:  $ORGANIZATION"
  echo "🌍 Environment:   $ENVIRONMENT"
  if [ "$WRITE_REPORT" = true ]; then
    echo "📝 Report file:   $REPORT_FILE"
  fi
}

logr() {
  if [ "$WRITE_REPORT" = true ]; then
    echo -e "$*" | tee -a "$REPORT_FILE"
  else
    echo -e "$*"
  fi
}

# --------------------
# Non-interactive login (optional)
# --------------------
if [[ -n "$TOKEN" ]]; then
  echo "🔐 Performing non-interactive login..."
  set +e
  pxl-pipeline login --organization "$ORGANIZATION" --env "$ENVIRONMENT" --token "$TOKEN"
  status=$?
  set -e
  if [[ $status -ne 0 ]]; then
    echo "❌ Login failed (organization / env / token invalid?)."
    exit 1
  fi
else
  echo "ℹ️  No token provided (neither --token nor PXL_API_TOKEN)."
  echo "    The script assumes a valid token/context is already configured."
fi

log_header

run_pipeline_test() {
  local PIPELINE_NAME="$1"   # e.g. pre_annotation or training or grounding_dino
  local RUN_CONFIG="$2"
  local PIPELINE_DIR="$3"    # e.g. pipelines/yolov8 or pipelines/grounding_dino
  local DISPLAY_NAME="$4"    # e.g. yolov8/pre_annotation or grounding_dino

  echo
  echo "─────────────────────────────────────────────"
  echo "Pipeline: $DISPLAY_NAME"
  echo "Folder:   $PIPELINE_DIR"
  echo "Config:   $RUN_CONFIG"
  echo "─────────────────────────────────────────────"
  echo

  # Resolve the @placeholders of the run_config to the Picsellia_CI fixture ids.
  # exit 3 = fixture intentionally not tested (on hold / not provisioned yet).
  local RENDERED_DIR RENDERED_CONFIG render_status render_msg
  RENDERED_DIR="$(mktemp -d)"
  RENDERED_CONFIG="$RENDERED_DIR/run_config.toml"
  set +e
  render_msg="$(PXL_API_TOKEN="$TOKEN" python3 "$BASE_DIR/scripts/render_run_config.py" \
    --fixture "$DISPLAY_NAME" --config "$RUN_CONFIG" --out "$RENDERED_CONFIG" \
    --organization "$ORGANIZATION")"
  render_status=$?
  set -e
  if [[ $render_status -eq 3 ]]; then
    echo "⏭️  $DISPLAY_NAME: $render_msg"
    RESULTS+=("⏭️ $DISPLAY_NAME ($render_msg)")
    rm -rf "$RENDERED_DIR"
    return
  elif [[ $render_status -ne 0 ]]; then
    echo "❌ Could not render the run_config of $DISPLAY_NAME"
    RESULTS+=("❌ $DISPLAY_NAME (render run_config)")
    ANY_FAILURE=true
    rm -rf "$RENDERED_DIR"
    return
  fi
  RUN_CONFIG="$RENDERED_CONFIG"

  pushd "$PIPELINE_DIR" >/dev/null || {
    echo "⚠️  Failed to cd into $PIPELINE_DIR, skipping $DISPLAY_NAME"
    RESULTS+=("❌ $DISPLAY_NAME (cd failed)")
    ANY_FAILURE=true
    return
  }

  # ------------------------------------------
  # Optional per-pipeline setup.sh
  # ------------------------------------------
  # 1) pipelines/<top>/setup.sh
  # 2) pipelines/<top>/<mode>/setup.sh (ex: yolov8/pre_annotation/setup.sh)
  local SETUP_PATH=""

  if [[ -f "setup.sh" ]]; then
    SETUP_PATH="setup.sh"
  elif [[ -n "$PIPELINE_NAME" && -f "$PIPELINE_NAME/setup.sh" ]]; then
    SETUP_PATH="$PIPELINE_NAME/setup.sh"
  fi

  if [[ -n "$SETUP_PATH" ]]; then
    echo "🔧 Found $SETUP_PATH in $PIPELINE_DIR, preparing environment before running setup..."

    # If this folder is an uv project (has pyproject.toml),
    # we bootstrap the env and make sure setuptools exists.
    if [[ -f "pyproject.toml" ]]; then
      echo "🔄 Running 'uv sync' in $(pwd) (before $SETUP_PATH)..."
      if ! uv sync; then
        echo "❌ uv sync failed before $SETUP_PATH for $DISPLAY_NAME"
        RESULTS+=("❌ $DISPLAY_NAME (uv sync before setup)")
        ANY_FAILURE=true
        popd >/dev/null
        return
      fi

      echo "📦 Ensuring 'setuptools' is installed in project venv (before $SETUP_PATH)..."
      # We don't hard-fail on setuptools install, but we log it.
      if ! uv run python -m pip install --upgrade setuptools; then
        echo "⚠️ Failed to install setuptools before $SETUP_PATH for $DISPLAY_NAME (setup may still fail)"
      fi
    fi

    echo "▶️  Running $SETUP_PATH ..."
    chmod +x "$SETUP_PATH"
    if ! bash "$SETUP_PATH"; then
      echo "❌ $SETUP_PATH failed for $DISPLAY_NAME"
      RESULTS+=("❌ $DISPLAY_NAME (setup)")
      ANY_FAILURE=true
      popd >/dev/null
      return
    fi
  fi

  echo "▶️  pxl-pipeline test $PIPELINE_NAME"
  if pxl-pipeline test "$PIPELINE_NAME" --run-config-file "$RUN_CONFIG"; then
    echo "✅ test passed for $DISPLAY_NAME"
    RESULTS+=("✅ $DISPLAY_NAME")
  else
    echo "❌ test failed for $DISPLAY_NAME"
    RESULTS+=("❌ $DISPLAY_NAME (test)")
    ANY_FAILURE=true
  fi

  rm -rf "$RENDERED_DIR"
  popd >/dev/null
}

matched=false

# Discover configs
while IFS= read -r -d '' CONFIG; do
  REL_PATH="${CONFIG#$TESTS_DIR/}"             # e.g. yolov8/pre_annotation/run_config.toml
  REL_NO_SUFFIX="${REL_PATH%/run_config.toml}" # e.g. yolov8/pre_annotation

  # Filtering logic:
  if [[ "$PIPE" != "all" ]]; then
    if [[ "$PIPE" == */* ]]; then
      # --pipeline like "yolov8/pre_annotation": match full relative path
      [[ "$REL_NO_SUFFIX" != "$PIPE" ]] && continue
    else
      # --pipeline like "yolov8": match top-level folder
      TOP="${REL_PATH%%/*}"
      [[ "$TOP" != "$PIPE" ]] && continue
    fi
  fi

  matched=true
  PIPELINE_NAME="$(basename "$(dirname "$CONFIG")")" # e.g. pre_annotation or training or grounding_dino
  TOP="${REL_PATH%%/*}"                              # e.g. yolov8 or grounding_dino
  PIPELINE_DIR="$PIPELINES_DIR/$TOP"                 # e.g. pipelines/yolov8 or pipelines/grounding_dino
  DISPLAY_NAME="$REL_NO_SUFFIX"                      # e.g. yolov8/pre_annotation or grounding_dino

  if [[ ! -d "$PIPELINES_DIR" ]]; then
    echo "⚠️  Pipelines directory '$PIPELINES_DIR' not found, skipping $DISPLAY_NAME"
    ANY_FAILURE=true
    RESULTS+=("❌ $DISPLAY_NAME (missing pipelines dir)")
    continue
  fi

  if [[ ! -d "$PIPELINE_DIR" ]]; then
    echo "⚠️  $PIPELINE_DIR not found, skipping $DISPLAY_NAME"
    ANY_FAILURE=true
    RESULTS+=("❌ $DISPLAY_NAME (missing pipeline dir)")
    continue
  fi

  run_pipeline_test "$PIPELINE_NAME" "$CONFIG" "$PIPELINE_DIR" "$DISPLAY_NAME"
done < <(find "$TESTS_DIR" -name "run_config.toml" -print0)

if ! $matched; then
  echo "⚠️  No test found for --pipeline '${PIPE}'. Check tests/<pipeline>/.../run_config.toml"
fi

# Summary
{
  echo
  echo "📊 Final summary:"
  if ((${#RESULTS[@]})); then
    for r in "${RESULTS[@]}"; do echo "$r"; done
  else
    echo "— no results (empty set) —"
  fi
} | { [ "$WRITE_REPORT" = true ] && tee -a "$REPORT_FILE" || cat; }

if [ "$WRITE_REPORT" = true ]; then
  echo -e "\n📝 Full report saved in: $REPORT_FILE"
fi

if $ANY_FAILURE; then
  echo
  echo "❌ At least one pipeline test failed."
  exit 1
else
  echo
  echo "✅ All pipeline tests succeeded."
  exit 0
fi
