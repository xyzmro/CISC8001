#!/usr/bin/env bash
# One-shot, resumable, single-command run of the *whole* paper apparatus.
#
#   bash paper/run_full.sh                              # paper preset, DP + kNN-BC, one GPU
#   GPU1=1 bash paper/run_full.sh                       # use a second GPU for collection
#   PRESET=local bash paper/run_full.sh                 # feasible scale on this machine
#   STAGES="analyze ablate finalize" bash paper/run_full.sh   # only refresh tables/figures
#   ENABLE_K_SWEEP=1 bash paper/run_full.sh             # + Table 5 row (a) "samples K"
#   SMOLVLA_CKPT=/path/ckpt bash paper/run_full.sh      # + the SmolVLA column
#
# Stages (run in this order, each one skippable via STAGES="..."):
#   train    -> runs/ckpt/*.pt            (GPU; only DP/FM need this, kNN-BC does not)
#   collect  -> runs/episodes/<tag>/      (GPU+EGL; competence probe, severity tuning)
#   ksweep   -> runs/episodes/<tag>-K<k>/ (GPU+EGL; only with ENABLE_K_SWEEP=1)
#   analyze  -> runs/analysis/<tag>/      (CPU; five signals, conformal, ensemble, oracle)
#   ablate   -> runs/aggregate/<tag>/ablation.json   (CPU; Table 5 offline factors)
#   sweepk   -> runs/aggregate/<tag>/samples_k.json  (CPU; Table 5 row (a))
#   finalize -> paper/tab*/{table.tex,numbers.json,figures/}   (CPU; from runs/aggregate)
#
# Everything is idempotent: `collect` skips a cell whose manifest already exists
# (NO_SKIP=1 forces a redo) and `finalize` only reads runs/aggregate/, so killing the
# script and re-running it continues where it stopped.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

PY="${PY:-python}"
PRESET="${PRESET:-paper}"
TAG="${TAG:-$PRESET}"
POLICIES="${POLICIES:-dp knn}"
COND_MODE="${COND_MODE:-proprio}"
EPOCHS="${EPOCHS:-120}"
GPU0="${GPU0:-0}"
GPU1="${GPU1:-$GPU0}"
STAGES="${STAGES:-train collect ksweep analyze ablate sweepk finalize}"
LOG_DIR="${LOG_DIR:-logs/full-$TAG}"
KS="${KS:-2 4 8 16}"
ENABLE_K_SWEEP="${ENABLE_K_SWEEP:-0}"
TUNE="${TUNE:-1}"
NO_SKIP="${NO_SKIP:-0}"
# optional budget overrides (empty = whatever the preset says)
N_TASKS="${N_TASKS:-}"
N_CAL="${N_CAL:-}"
N_EVAL="${N_EVAL:-}"
N_PROBE="${N_PROBE:-}"
N_SHIFT_INITS="${N_SHIFT_INITS:-}"
MAX_STEPS="${MAX_STEPS:-}"
N_SAMPLES="${N_SAMPLES:-}"
SEEDS="${SEEDS:-}"
SUITES="${SUITES:-}"
OUT_ROOT="${OUT_ROOT:-}"
PAPER_DIR="${PAPER_DIR:-}"
EXTRA="${EXTRA:-}"

if [[ -n "${SMOLVLA_CKPT:-}" ]]; then
    case " $POLICIES " in *" smolvla "*) ;; *) POLICIES="$POLICIES smolvla" ;; esac
fi

export PYTHONPATH="$HERE:$HERE/..${PYTHONPATH:+:$PYTHONPATH}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
mkdir -p "$LOG_DIR"

have() { [[ " $STAGES " == *" $1 "* ]]; }

on_error() {
    local code=$?
    echo
    echo "!! stage failed (exit $code). logs are in $LOG_DIR/" >&2
    echo "!! re-run the same command to resume; finished cells are skipped." >&2
    exit "$code"
}
trap on_error ERR

# --------------------------------------------------------------------------- flags
COMMON=()
if [[ -n "$OUT_ROOT" ]]; then COMMON+=(--out-root "$OUT_ROOT"); fi
if [[ -n "$N_TASKS" ]]; then COMMON+=(--n-tasks "$N_TASKS"); fi
if [[ -n "$N_CAL" ]]; then COMMON+=(--n-cal "$N_CAL"); fi
if [[ -n "$N_EVAL" ]]; then COMMON+=(--n-eval "$N_EVAL"); fi
if [[ -n "$N_PROBE" ]]; then COMMON+=(--n-probe "$N_PROBE"); fi
if [[ -n "$N_SHIFT_INITS" ]]; then COMMON+=(--n-shift-inits "$N_SHIFT_INITS"); fi
if [[ -n "$MAX_STEPS" ]]; then COMMON+=(--max-steps "$MAX_STEPS"); fi
if [[ -n "$N_SAMPLES" ]]; then COMMON+=(--n-samples "$N_SAMPLES"); fi
if [[ -n "$SEEDS" ]]; then COMMON+=(--seeds $SEEDS); fi
if [[ -n "$SUITES" ]]; then COMMON+=(--suites $SUITES); fi
if [[ -n "$EXTRA" ]]; then COMMON+=($EXTRA); fi

COLLECT_FLAGS=("${COMMON[@]}" --policies $POLICIES)
if [[ "$TUNE" == "1" ]]; then COLLECT_FLAGS+=(--tune); fi
if [[ "$NO_SKIP" == "1" ]]; then COLLECT_FLAGS+=(--no-skip); fi
# appended to every `collect` call; the K sweep sets this to `--n-samples <k>`
COLLECT_EXTRA=()

# --------------------------------------------------------------------------- helpers
step() {  # step <name> <cmd...>
    local name="$1"
    shift
    local t0
    t0=$(date +%s)
    echo "== [$(date +%H:%M:%S)] $name"
    "$@" 2>&1 | tee "$LOG_DIR/$name.log"
    echo "== [$(date +%H:%M:%S)] $name done ($(( $(date +%s) - t0 ))s)"
}

collect_one() {  # collect_one <policy> <gpu> <tag>
    local policy="$1" gpu="$2" tag="$3"
    # NOTE: --policies appears twice (once from COLLECT_FLAGS, once here); argparse keeps
    # the last occurrence, so each worker collects exactly ONE policy on its GPU.
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" \
        "$PY" -u -m fdlib.paper.cli collect --preset "$PRESET" "${COLLECT_FLAGS[@]}" \
        --tag "$tag" --policies "$policy" --device cuda:0 \
        "${COLLECT_EXTRA[@]}" \
        > "$LOG_DIR/collect_${policy}_${tag}.log" 2>&1
}

collect_parallel() {  # collect_parallel <tag> [policies...]
    local tag="$1"
    shift
    local policies=("$@") pids=() failed=0 i=0 gpu
    # A single GPU is the portable default; avoid competing model allocations.
    if [[ "$GPU0" == "$GPU1" ]]; then
        for policy in "${policies[@]}"; do
            echo "   collect $policy on GPU$GPU0 -> tag $tag"
            collect_one "$policy" "$GPU0" "$tag"
        done
        return
    fi
    for policy in "${policies[@]}"; do
        if (( i % 2 == 0 )); then gpu="$GPU0"; else gpu="$GPU1"; fi
        echo "   collect $policy on GPU$gpu -> tag $tag"
        collect_one "$policy" "$gpu" "$tag" &
        pids+=($!)
        i=$(( i + 1 ))
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if (( failed )); then
        echo "!! at least one collect worker failed; see $LOG_DIR/collect_*.log" >&2
        return 1
    fi
}


# --------------------------------------------------------------------------- plan
echo "=========================================================================="
echo " CISC8001 failure-detection paper run"
echo "   repo        $HERE"
echo "   preset      $PRESET      tag $TAG"
echo "   policies    $POLICIES    (cond-mode $COND_MODE)"
echo "   stages      $STAGES"
echo "   GPUs        $GPU0 $GPU1   logs $LOG_DIR"
echo "   K sweep     $ENABLE_K_SWEEP (K = $KS)"
echo "=========================================================================="

# ----------------------------------------------------------------------- 1 train
if have train; then
    TRAINABLE=()
    for policy in $POLICIES; do
        case "$policy" in
            dp | fm) TRAINABLE+=("$policy") ;;
            *) echo "   [train] skip $policy (retrieval baseline or adapter: nothing to train)" ;;
        esac
    done
    if (( ${#TRAINABLE[@]} )); then
        step train env CUDA_VISIBLE_DEVICES="$GPU0" MUJOCO_EGL_DEVICE_ID="$GPU0" \
            "$PY" -u -m fdlib.paper.cli train --preset "$PRESET" "${COMMON[@]}" \
            --policies "${TRAINABLE[@]}" --epochs "$EPOCHS" --cond-mode "$COND_MODE" \
            --device cuda:0
    else
        echo "== [skip] train: none of ($POLICIES) is trainable"
    fi
else
    echo "== [skip] train"
fi

# --------------------------------------------------------------------- 2 collect
if have collect; then
    # shellcheck disable=SC2086
    collect_parallel "$TAG" $POLICIES
    echo "== collect ok -> runs/episodes/$TAG"
else
    echo "== [skip] collect"
fi

# ---------------------------------------------------------------------- 3 ksweep
if have ksweep; then
    if [[ "$ENABLE_K_SWEEP" == "1" ]]; then
        for K in $KS; do
            KTAG="$TAG-K$K"
            echo "== [ksweep] K=$K -> tag $KTAG (policies in parallel on GPU$GPU0/GPU$GPU1)"
            # one full collect per K, but both policies in parallel (K is a collection-time
            # parameter: it changes the executed trajectory, so it cannot be ablated offline)
            COLLECT_EXTRA=(--n-samples "$K")
            collect_parallel "$KTAG" $POLICIES
            COLLECT_EXTRA=()
            CUDA_VISIBLE_DEVICES="$GPU0" \
                "$PY" -u -m fdlib.paper.cli analyze --preset "$PRESET" "${COMMON[@]}" \
                --tag "$KTAG" --policies $POLICIES --device cuda:0 \
                > "$LOG_DIR/ksweep_analyze_K$K.log" 2>&1
        done
        echo "== ksweep ok"
    else
        echo "== [skip] ksweep (set ENABLE_K_SWEEP=1 to fill Table 5 row (a))"
    fi
else
    echo "== [skip] ksweep"
fi

# --------------------------------------------------------------------- 4 analyze
if have analyze; then
    step analyze env CUDA_VISIBLE_DEVICES="$GPU0" \
        "$PY" -u -m fdlib.paper.cli analyze --preset "$PRESET" "${COMMON[@]}" \
        --tag "$TAG" --policies $POLICIES --device cuda:0
else
    echo "== [skip] analyze"
fi

# ---------------------------------------------------------------------- 5 ablate
if have ablate; then
    step ablate env CUDA_VISIBLE_DEVICES="$GPU0" \
        "$PY" -u -m fdlib.paper.cli ablate --preset "$PRESET" "${COMMON[@]}" \
        --tag "$TAG" --policies $POLICIES --device cuda:0
else
    echo "== [skip] ablate"
fi

# ---------------------------------------------------------------------- 6 sweepk
if have sweepk; then
    if [[ "$ENABLE_K_SWEEP" == "1" ]]; then
        step sweepk env CUDA_VISIBLE_DEVICES="$GPU0" \
            "$PY" -u -m fdlib.paper.cli sweep-k --preset "$PRESET" "${COMMON[@]}" \
            --tag "$TAG" --policies $POLICIES --ks $KS
    else
        echo "== [skip] sweepk (needs ENABLE_K_SWEEP=1 and the ksweep stage)"
    fi
else
    echo "== [skip] sweepk"
fi

# -------------------------------------------------------------------- 7 finalize
if have finalize; then
    FIN=()
    if [[ -n "$PAPER_DIR" ]]; then FIN+=(--paper-dir "$PAPER_DIR"); fi
    step finalize env CUDA_VISIBLE_DEVICES="$GPU0" \
        "$PY" -u -m fdlib.paper.cli finalize --preset "$PRESET" "${COMMON[@]}" \
        --tag "$TAG" --policies $POLICIES "${FIN[@]}"
else
    echo "== [skip] finalize"
fi

# ----------------------------------------------------------------------- report
echo
echo "=========================================================================="
echo " artefacts"
echo "   checkpoints  ${OUT_ROOT:-runs}/ckpt/"
echo "   rollouts     ${OUT_ROOT:-runs}/episodes/$TAG/"
echo "   analysis     ${OUT_ROOT:-runs}/analysis/$TAG/"
echo "   aggregates   ${OUT_ROOT:-runs}/aggregate/$TAG/"
echo "   tables       ${PAPER_DIR:-paper}/tab*/table.tex"
echo "   figures      ${PAPER_DIR:-paper}/tab*/figures/*.png"
echo "   logs         $LOG_DIR/"
echo "--------------------------------------------------------------------------"
for t in tab1_success_rate tab2_auroc tab3_conformal tab4_lead_time tab5_ablation; do
    f="${PAPER_DIR:-paper}/$t/table.tex"
    [ -f "$f" ] || continue
    echo " $t"
    grep -E '^\s+(DP|FM|kNN|SmolVLA)' "$f" 2>/dev/null | head -2 | sed 's/^/   /' || true
done
echo "=========================================================================="
