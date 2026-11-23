#!/usr/bin/env bash
# Paper experiment by default. Use PRESET=smolvla_smoke explicitly for a self-test.
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
PY="${PY:-python}"
PRESET="${PRESET:-paper_baselines}"
TAG="${TAG:-$PRESET}"
OUT_ROOT="${OUT_ROOT:-runs-smolvla}"
DEVICE="${DEVICE:-cuda:0}"
STAGES="${STAGES:-preflight collect analyze ablate finalize}"
PAPER_DIR="${PAPER_DIR:-$OUT_ROOT/paper/$TAG}"
export PYTHONPATH="$PROJECT:$PROJECT/..${PYTHONPATH:+:$PYTHONPATH}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

COMMON=(--preset "$PRESET" --tag "$TAG" --policies smolvla --out-root "$OUT_ROOT" --device "$DEVICE")
if [[ -n "${SMOLVLA_CKPT:-}" ]]; then COMMON+=(--ckpt "$SMOLVLA_CKPT"); fi
if [[ -n "${CKPT_REVISION:-}" ]]; then COMMON+=(--ckpt-revision "$CKPT_REVISION"); fi
if [[ -n "${SMOLVLA_CONFIG:-}" ]]; then COMMON+=(--smolvla-config "$SMOLVLA_CONFIG"); fi
for stage in $STAGES; do
    case "$stage" in
        plan|preflight)
            "$PY" -m fdlib.paper.cli "$stage" "${COMMON[@]}" "$@" --report "$OUT_ROOT/$TAG-$stage.json" ;;
        collect|analyze|ablate)
            "$PY" -m fdlib.paper.cli "$stage" "${COMMON[@]}" "$@" ;;
        finalize)
            "$PY" -m fdlib.paper.cli finalize "${COMMON[@]}" "$@" --paper-dir "$PAPER_DIR" ;;
        *) echo "Unknown stage: $stage" >&2; exit 2 ;;
    esac
done
