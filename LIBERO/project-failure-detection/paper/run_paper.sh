#!/usr/bin/env bash
# End-to-end reproduction of the five tables of the paper.
#
#   ./paper/run_paper.sh                # local preset, active conda environment, one GPU
#   GPU1=1 ./paper/run_paper.sh         # use a second GPU for collection
#   PRESET=paper ./paper/run_paper.sh   # paper-scale preset (days of rollouts)
#
# This is the *minimal* 5-step variant (train -> collect -> analyze -> ablate -> finalize).
# For the full pipeline (per-stage selection, budget overrides, K sweep for Table 5 row (a),
# SmolVLA, parallel collect by policy, resumable failure handling) use `paper/run_full.sh`,
# which wraps the same CLI commands.

# Every step is resumable: `collect` skips runs whose manifest exists, `analyze`
# skips runs with --skip-existing, and `finalize` only reads `runs/aggregate/`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

PY="${PY:-python}"
PRESET="${PRESET:-local}"
GPU0="${GPU0:-0}"
GPU1="${GPU1:-$GPU0}"

export PYTHONPATH="$HERE:$HERE/..${PYTHONPATH:+:$PYTHONPATH}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="$GPU0"

mkdir -p runs logs

echo "== 1/5 train DP + FM (all tasks of every suite) =="
CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m fdlib.paper.cli train \
    --preset "$PRESET" --policies dp fm --n-tasks 0 --epochs 60 \
    --device cuda:0 2>&1 | tee logs/train.log

echo "== 2/5 collect rollouts (one policy per GPU) =="
CUDA_VISIBLE_DEVICES="$GPU0" MUJOCO_EGL_DEVICE_ID="$GPU0" "$PY" -u -m fdlib.paper.cli collect \
    --preset "$PRESET" --policies dp --device cuda:0 --tune > logs/collect_dp.log 2>&1 &
PID0=$!
if [[ "$GPU0" == "$GPU1" ]]; then wait "$PID0"; fi
CUDA_VISIBLE_DEVICES="$GPU1" MUJOCO_EGL_DEVICE_ID="$GPU1" "$PY" -u -m fdlib.paper.cli collect \
    --preset "$PRESET" --policies fm --device cuda:0 --tune > logs/collect_fm.log 2>&1 &
PID1=$!
wait "$PID0"
wait "$PID1"

echo "== 3/5 analyse (signals, conformal, ensemble, oracle) =="
"$PY" -u -m fdlib.paper.cli analyze --preset "$PRESET" \
    --policies dp fm --device "cuda:$GPU0" 2>&1 | tee logs/analyze.log

echo "== 4/5 ablations (Table 5) =="
"$PY" -u -m fdlib.paper.cli ablate --preset "$PRESET" \
    --policies dp fm --device "cuda:$GPU0" 2>&1 | tee logs/ablate.log

echo "== 5/5 finalize: paper/tab*/table.tex + figures =="
"$PY" -u -m fdlib.paper.cli finalize --preset "$PRESET" --policies dp fm 2>&1 | tee logs/finalize.log

echo
echo "tables:"
for t in tab1_success_rate tab2_auroc tab3_conformal tab4_lead_time tab5_ablation; do
    echo "  paper/$t/table.tex"
done
