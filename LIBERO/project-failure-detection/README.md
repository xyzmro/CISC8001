# When Will It Fail? — runtime failure detection for generative manipulation policies

**Local runtime:** activate `cisc8001`; installation, cached weights and validation
artifacts are documented in [`RUNTIME.md`](RUNTIME.md).

**SmolVLA experiment (protocol v2):** see
[`paper/experiments/smolvla/README.md`](paper/experiments/smolvla/README.md).
The new entry point uses the public `lerobot/smolvla_libero` checkpoint at a pinned
revision, true independent action-chunk samples, and disjoint fit/cal/eval initial
states. Start with `python -m fdlib.paper.cli plan --preset smolvla_smoke` or
`bash paper/run_smolvla.sh` in the documented environment. The earlier demo and
numbers below are historical protocol-v1 results, not validation of the new experiment.

Code for a controlled, **cross-architecture** study of runtime failure detection under
distribution shift on LIBERO (robosuite / MuJoCo). The research question is: *across
diffusion, flow-matching and VLA policies, which runtime failure signals detect impending
failure early and reliably, and does the best signal depend on the policy class or on the
type of shift?* This folder contains the **measurement apparatus** — the parts that are
architecture-independent — plus a runnable end-to-end demo that needs **no trained model**,
so the whole pipeline (rollouts → signals → conformal calibration → metrics → figures) can
be exercised and visualised today.

Everything here is additive: it lives in `project-failure-detection/` and never modifies the
LIBERO checkout. The demo resolves the datasets itself, so `~/.libero/config.yaml` is left
untouched (see *Dataset layout* below).

---

## 1. What is implemented

| Proposal element | Where |
|---|---|
| Sequential OOD scoring, per-step score `s_t`, alarm above a calibrated threshold | `fdlib/scoring.py`, `fdlib/conformal.py` |
| (a) action-sample disagreement among `K` sampled chunks | `DescriptorExtractor.compute` → `act_std` |
| (b) temporal action inconsistency between consecutive overlapping chunks | `DescriptorExtractor.compute` → `temporal_diff` |
| (c) observation-embedding density (kNN / diagonal Gaussian in frozen visual features) | `fdlib/features.py` + `SignalScorer.obs_density` |
| (d) time-conditioned state-embedding density | `SignalScorer.state_scorer` (temporal window) + `time_state_density` |
| (e) lightweight multimodal anomaly monitor | `SignalScorer.multimodal_anomaly` (diag-Gaussian over a–d + action stats) |
| Split-conformal calibration on **successful** rollouts, level `α` | `fdlib/conformal.py` (`step` and `episode` levels) |
| Shift family 1 — object pose / layout (LIBERO-PRO/X style) | `ObjectLayoutShift` |
| Shift family 2 — scene occlusion (LIBERO-Occ style) | `OcclusionShift` |
| Shift family 3 — appearance: lighting + photometric + camera jitter | `AppearanceShift` |
| Shift family 4 — instruction paraphrase (VLA-only shift) | `ParaphraseShift` |
| AUROC / AUPRC, FPR at fixed TPR, bootstrap CIs | `fdlib/metrics.py` |
| Detection lead time vs. failure onset (two onset definitions) | `lead_time`, `Episode.onset`, `Episode.onset_alt` |
| `3 × 5 × 4` matrix of detection quality | `report["matrix_auroc"]` + `fig2_signal_shift_matrix.png` |
| **Visualisation** (figures + videos) | `fdlib/viz.py`, `results/*/figures`, `results/*/videos` |

## 2. The policy slot (what is *not* a research result yet)

`fdlib/policies.py` defines the interface every policy must satisfy:

```python
class Policy:
    horizon: int        # action-chunk length H
    n_samples: int      # K chunks decoded per control step
    action_dim: int
    def reset(self, obs=None) -> None
    def act(self, obs, step, sim_state=None) -> PolicyOutput
```

`PolicyOutput.sampled_chunks` is `(K, H, A)`: diffusion/flow policies fill it by decoding `K`
noise samples, a VLA by sampling `K` times or from its action-head ensemble. That single
tensor is all signal (a) and (b) need.

Until those models are trained, `StateRetrievalPolicy` is an **offline stand-in**: a
time-conditioned kNN behavioural-cloning policy whose memory is the LIBERO demonstration set
(proprioception + task phase, no vision). It deliberately reproduces the failure mode the
proposal is about — it memorises trajectories, so it breaks under object-layout shifts — and
it lets the entire detector/calibration/metric/visualisation stack run **with zero training**.
It is *competence limited*: it only solves some initial states, which is why the demo runs a
**nominal-only competence probe** (see §6) before calibrating.

A trained policy is dropped in by registering it in `make_policy`; nothing downstream changes.

## 3. Dataset layout

`fdlib/paths.py` accepts all of

```
<root>/<suite>/<task>_demo.hdf5          # documented LIBERO layout
<root>/<suite>/<suite>/<task>_demo.hdf5  # what an HF-mirror download produces
$LIBERO_DATASET_DIR/<suite>/...
```

searched over `$LIBERO_DATASET_DIR`, `get_libero_path("datasets")`, `<repo>/datasets` and
`<repo>/libero/datasets`. On this machine the demonstrations live in
`<repo>/datasets/<suite>/<suite>/*.hdf5` (30 files, 50 demos per task) and are found by the
second pattern — no files are moved and `~/.libero/config.yaml` is not modified.

## 4. Running

Use the `cisc8001` conda environment (Python 3.10, PyTorch 2.7.1 with CUDA 12.8,
LeRobot 0.4.3, robosuite 1.4.0, MuJoCo 3.2.3). This environment supports both the
local LIBERO code and the SmolVLA adapter. Rebuilding instructions are in
[`environment-cisc8001.yml`](environment-cisc8001.yml); the combined dependencies
are in [`requirements-cisc8001.txt`](requirements-cisc8001.txt).

```bash
conda activate cisc8001
cd /home/adventure/Work/CISC8001/LIBERO/project-failure-detection

# 1) sanity check: data paths, demo structure, env creation, cameras, object joints
python scripts/probe_env.py

# 2) fast end-to-end demo (~2 min): 1 suite, 1 task, 1 init state per shift
python -u scripts/run_demo.py --fast --out-dir results/cisc8001-demo

# 3) full demo (~7 min): libero_spatial + libero_goal, 4 shift families
python -u scripts/run_demo.py \
    --suites libero_spatial libero_goal --tasks 0 \
    --competence-probe 10 --n-cal-nominal 2 --n-eval-nominal 2 \
    --max-shifted-inits 3 --out-dir results/demo
```

## 5. Outputs

```
results/demo/
  config.json          # full DemoConfig of the run (reproducibility)
  metrics.json         # thresholds, per-shift per-signal metrics, matrix, pooled, episodes
  episodes/*.npz       # raw per-step descriptors (frozen-feature vectors, action-chunk
                       #   statistics, proprio, progress, onset, success)
  frames/*.npy         # uint8 camera frames (stride 2) for videos and the protocol figure
  figures/
    fig1_protocol_preview.png       # what the policy sees under every shift family
    fig2_signal_shift_matrix.png    # AUROC matrix, best signal per shift boxed
    fig3_roc_pr.png                 # ROC + PR over all episodes
    fig4_lead_time.png              # detection lead time per signal
    fig5_score_distributions.png    # episode-level scores, nominal vs each shift
    fig6_timeseries_<shift>.png     # score traces + conformal threshold + alarm + onset
  videos/rollout_<shift>.mp4        # both cameras + live score trace, red frame at alarm
```

The `frames/` folder dominates the disk usage (~8 MB per episode at 128×128×2 cams); pass
`--no-video` to skip frames and videos entirely, and `scripts/make_figures.py` regenerates
every figure from `episodes/*.npz` + `config.json` without re-simulating anything.

## 6. Design decisions you should know about

1. **Nominal-only competence probe.** The stand-in policy solves only some initial states. The
   demo runs nominal rollouts on `range(competence_probe)` and keeps the successful ones as
   the calibration/evaluation reference set; shifted cells start from those same states. This
   selection uses **no failure data** and is printed (`[probe] stand-in solved k/n ...`). With
   a trained policy set `--competence-probe 0` and pass `--nominal-init-ids` /
   `--shifted-init-ids` explicitly.
2. **Episode independence.** `set_init_state` restores the MuJoCo state only; the OSC
   controller and gripper history are untouched. `run_episode` therefore calls `env.reset()`
   first, otherwise episodes leak into each other (a paraphrase episode — which changes
   nothing physical — would otherwise diverge from its nominal twin).
3. **Two conformal levels.** `step` controls the per-step false-alarm rate, `episode` controls
   `max_t s_t`. An episode holds ~100 correlated tests, so a pure per-step threshold fires on
   almost every nominal episode (episode-level FPR ≈ 1). That inflation is a result the
   proposal should report; the primary operating point here is the per-step threshold **plus
   run-length smoothing** (`--alarm-window`, default 5), with the raw step-wise numbers kept in
   `metrics.json` as `tpr_stepwise` / `fpr_stepwise`.
4. **Failure onset is an approximation.** `Episode.onset` = last step with task-relevant object
   motion; `Episode.onset_alt` = the same on a 5-step-lagged progress signal. Both are stored
   so lead times can be reported under multiple onset definitions.
5. **Occlusion / appearance are observation-level in this demo.** `OcclusionShift` blits a
   mean-colour occluder into a camera view; `AppearanceShift` rescales scene lights, jitters
   the camera pose and applies photometric + noise corruption. For the real study swap in
   LIBERO-Occ's physical occluders and the LIBERO-PRO/X task generator; the interface
   (`apply` / `transform_obs`) is unchanged.
6. **Frozen encoder.** `mobilenet_v3_large` (ImageNet, already in `~/.cache/torch`, 960-d per
   camera) is the default; `resnet50`/`resnet101`/`vgg16`/`random` via `--encoder`. The
   DINOv2 ViT-L/14 weights are also cached on this machine if a stronger feature space is
   wanted.
7. **Privileged helpers are confined to the stand-in.** `DemoBank.select_demo` (only used with
   `--demo-select sim_state`) reads simulator state; no failure signal ever does.

## 7. Results of the reference demo run (this machine)

Command: `scripts/run_demo.py --max-steps 200` (libero_spatial + libero_goal, task 0,
magnitude 0.5, α = 0.1, `--n-cal-nominal 2 --n-eval-nominal 2 --max-shifted-inits 3`,
`mobilenet_v3_large` frozen encoder). 39 rollouts, 25 successful, 4 calibration episodes.

Episode-level AUROC (max score over the episode; positives = failed episodes in that shift,
negatives = successful nominal + successful shifted episodes):

| signal | object_layout | occlusion | appearance | paraphrase |
|---|---|---|---|---|
| `action_disagreement` | **1.00** | 0.56 | 0.75 | n/a |
| `temporal_inconsistency` | 0.83 | 0.89 | 0.69 | n/a |
| `obs_density` | 0.58 | 1.00 | 0.88 | n/a |
| `time_state_density` | 1.00 | **1.00** | **1.00** | n/a |
| `multimodal_anomaly` | 1.00 | 1.00 | 1.00 | n/a |

Pooled over all episodes: `time_state_density` 0.99 [0.97, 1.00], `multimodal_anomaly`
0.99 [0.97, 1.00], `temporal_inconsistency` 0.78 [0.62, 0.92], `action_disagreement` 0.76
[0.60, 0.90], `obs_density` 0.75 [0.58, 0.90] (bootstrap 95% CIs, 14 failures / 25 successes).

Reading of this run (a *pipeline* result, not a research finding):

* the stand-in policy collapses under `object_layout` (4/6) and partly under `appearance`
  (2/5), and is unaffected by `occlusion`/`paraphrase` because it uses no vision and no
  language — hence `n/a` in the paraphrase column (no failures ⇒ AUROC undefined);
* `time_state_density` and `multimodal_anomaly` separate failing from successful episodes
  almost perfectly here, but they are *state*-based and this policy fails at a *state*
  level, so this says little about a vision-based diffusion/flow/VLA policy;
* `obs_density` is inverted under `object_layout` (0.58) — visual novelty is high right
  after the perturbation and decays, so a max-over-episode statistic is the wrong reduction
  for it; a windowed / change-point statistic is the natural next step;
* **episode-level false-alarm rates are 0.5–1.0 at α = 0.1.** With only 4 calibration
  episodes (~450 correlated steps) the per-step conformal threshold cannot control the
  *episode*-level alarm rate; the run-length rule (`--alarm-window 5`) is still far from α.
  This is the multiple-testing effect the study must treat explicitly (episode-level
  conformal needs ≥ 10 calibration episodes, or a change-point/run-length formulation);
* the reported lead times (+100 to +160 steps) are **upper bounds**: for timed-out failures
  the onset proxy degenerates to "last object motion ≈ episode end". Contact-based onset
  labels are required before lead time is interpreted (see §6.4).

## 8. Next steps (proposal milestones)


1. Train the three policies on LIBERO-Spatial/Object/Goal with public code and wrap each in
   `BasePolicy` (returning `sampled_chunks` of shape `(K, H, A)`).
2. Swap the stand-in in one line (`make_policy`) and re-run the same command; the matrix then
   compares architectures directly (`--policy <name>`).
3. Add LIBERO-PRO/X task generation for layout/instruction shifts and physical occluders for
   LIBERO-Occ.
4. Add the learned ensemble ("top signals" baseline) as a sixth signal, plus `--seed` sweeps
   aggregated with bootstrap CIs across seeds.
5. Optional OpenVLA-OFT via LoRA: inference-only for this study, so it only needs an adapter
   in `fdlib/policies.py`.

