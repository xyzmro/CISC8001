"""End-to-end demo of the failure-detection study on LIBERO.

Pipeline
--------
1. load LIBERO-Spatial / -Goal demonstrations and build the kNN-BC stand-in
   policy (a learned diffusion / flow / VLA policy plugs into the same
   interface, see ``fdlib/policies.py``);
2. run *nominal* rollouts on a calibration split and on an evaluation split;
3. fit the five signals and the split-conformal thresholds **on successful
   nominal rollouts only**;
4. run the four shifted cells (object layout / occlusion / appearance /
   paraphrase) and score them;
5. compute AUROC/AUPRC, FPR at fixed TPR, detection lead time and bootstrap
   confidence intervals;
6. write the ``results/`` artefacts: episode npz, scores/thresholds json,
   figures and videos.

Usage
-----
    python scripts/run_demo.py --fast            # ~2 min smoke run
    python scripts/run_demo.py                   # default demo (2 suites)
    python scripts/run_demo.py --help
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fdlib import metrics, viz
from fdlib.conformal import SplitConformal, lead_time
from fdlib.config import (
    ConformalConfig,
    DemoConfig,
    EnvConfig,
    PolicyConfig,
    ShiftConfig,
    SignalConfig,
    VisualConfig,
)
from fdlib.data import DemoBank, load_demos
from fdlib.envs import make_env, task_init_states
from fdlib.paths import ensure_dir, find_demo_file
from fdlib.perturbations import make_perturbation
from fdlib.policies import make_policy
from fdlib.rollouts import Episode, run_episode, save_episode
from fdlib.scoring import SIGNALS, DescriptorExtractor, SignalScorer, stack_raw

SHIFT_NAMES = ["nominal", "object_layout", "occlusion", "appearance", "paraphrase"]


# --------------------------------------------------------------------------- cli
def build_config(args) -> DemoConfig:
    cfg = DemoConfig(
        suites=args.suites,
        task_ids=args.tasks,
        nominal_init_ids=args.nominal_init_ids,
        shifted_init_ids=args.shifted_init_ids,
        shifts=[
            ShiftConfig(name=s, magnitude=args.magnitude) for s in args.shifts
        ],
        env=EnvConfig(max_steps=args.max_steps),
        competence_probe=args.competence_probe,
        n_cal_nominal=args.n_cal_nominal,
        n_eval_nominal=args.n_eval_nominal,
        max_shifted_inits=args.max_shifted_inits,
        policy=PolicyConfig(
            kind=args.policy,
            horizon=args.horizon,
            n_samples=args.n_samples,
            n_neighbors=args.n_neighbors,
            action_jitter=args.action_jitter,
            time_window=args.time_window,
            time_weight=args.time_weight,
            lock_demo=not args.no_lock_demo,
            demo_select=args.demo_select,
            max_demos=args.num_demos,
            seed=args.seed,
        ),
        signals=SignalConfig(
            knn_k=args.knn_k,
            density=args.density,
            time_window=args.density_window,
            visual=VisualConfig(extractor=args.encoder, device=args.device),
        ),
        conformal=ConformalConfig(
            alpha=args.alpha,
            level="both",
            cal_fraction=args.cal_fraction,
            alarm_window=args.alarm_window,
        ),
        out_dir=args.out_dir,
        save_video=not args.no_video,
        seed=args.seed,
    )
    return cfg


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fast", action="store_true", help="tiny smoke-run preset")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_goal"])
    p.add_argument("--tasks", nargs="+", type=int, default=[0])
    p.add_argument(
        "--nominal-init-ids",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3],
        help="init states used for nominal (calibration + evaluation) rollouts",
    )
    p.add_argument(
        "--shifted-init-ids",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="init states used for every shifted cell",
    )
    p.add_argument(
        "--shifts",
        nargs="+",
        default=["object_layout", "occlusion", "appearance", "paraphrase"],
    )
    p.add_argument("--magnitude", type=float, default=0.5)
    p.add_argument(
        "--competence-probe",
        type=int,
        default=10,
        help="nominal rollouts used to pick initial states the stand-in can "
        "solve (0 = trust --nominal-init-ids)",
    )
    p.add_argument("--n-cal-nominal", type=int, default=2)
    p.add_argument("--n-eval-nominal", type=int, default=2)
    p.add_argument("--max-shifted-inits", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--policy", default="state_retrieval")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--n-neighbors", type=int, default=10)
    p.add_argument("--action-jitter", type=float, default=0.02)
    p.add_argument("--time-window", type=int, default=15)
    p.add_argument("--time-weight", type=float, default=0.25)
    p.add_argument(
        "--no-lock-demo",
        action="store_true",
        help="kNN-BC stand-in: do not lock onto one demonstration at t=0",
    )
    p.add_argument(
        "--demo-select",
        default="proprio",
        choices=["proprio", "sim_state"],
        help="how the stand-in picks its demonstration "
        "(sim_state = privileged, stand-in only)",
    )
    p.add_argument("--num-demos", type=int, default=20)
    p.add_argument("--knn-k", type=int, default=10)
    p.add_argument("--density", default="knn", choices=["knn", "gaussian"])
    p.add_argument("--density-window", type=float, default=0.1)
    p.add_argument("--encoder", default="mobilenet_v3_large")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument(
        "--alarm-window",
        type=int,
        default=5,
        help="run-length smoothing of the alarm rule (1 = raw per-step threshold)",
    )
    p.add_argument("--cal-fraction", type=float, default=0.5)
    p.add_argument("--out-dir", default=str(PROJECT_DIR / "results" / "demo"))
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    argv_list = sys.argv[1:] if argv is None else list(argv)
    explicit_out = any(
        a == "--out-dir" or a.startswith("--out-dir=") for a in argv_list
    )
    if args.fast:
        args.suites = ["libero_spatial"]
        args.tasks = [0]
        args.nominal_init_ids = [0, 1]
        args.shifted_init_ids = [0]
        args.max_steps = 200
        args.num_demos = 30
        args.competence_probe = 10
        args.n_cal_nominal = 1
        args.n_eval_nominal = 1
        args.max_shifted_inits = 1
        if not explicit_out:
            args.out_dir = str(PROJECT_DIR / "results" / "smoke")
    return args


# ------------------------------------------------------------------- collection
def load_task_bank(suite_name: str, task_id: int, cfg: DemoConfig):
    """Task object + demonstration file + kNN memory for one (suite, task)."""
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    demo_path = find_demo_file(suite_name, task.name)
    if demo_path is None:
        raise FileNotFoundError(
            f"no demonstration file for {suite_name}/{task.name}; "
            "set LIBERO_DATASET_DIR or check datasets/"
        )
    demos = load_demos(demo_path, max_demos=cfg.policy.max_demos)
    return suite, task, demo_path, DemoBank(demos, horizon=cfg.policy.horizon)


def collect_task(cfg, suite_name, task_id, encoder, episodes_dir, frames_dir):
    """Run the nominal competence probe + all shifted cells of one task.

    The kNN-BC stand-in is competence limited: on some initial states it simply
    never succeeds.  A *nominal-only* probe therefore picks the initial states
    that the stand-in can solve, and those are used for calibration/evaluation
    and for the shifted cells.  No failure data is involved in this selection.
    """
    suite, task, demo_path, bank = load_task_bank(suite_name, task_id, cfg)
    env = make_env(task, cfg.env, seed=cfg.seed)
    action_low = np.asarray(env.env.action_spec[0], dtype=np.float32)
    action_high = np.asarray(env.env.action_spec[1], dtype=np.float32)
    extractor = DescriptorExtractor(
        cfg.signals, action_low, action_high, encoder=encoder
    )
    policy = make_policy(cfg.policy.kind, bank, cfg.policy, action_low, action_high)
    init_states = task_init_states(suite, task_id)
    tags = f"{suite_name}_t{task_id}"
    episodes: List[Episode] = []

    def _run(shift_name, magnitude, init_id, split, pert, seed):
        meta = {
            "suite": suite_name,
            "task_id": int(task_id),
            "task_name": task.name,
            "shift": shift_name,
            "magnitude": float(magnitude),
            "init_id": int(init_id),
            "split": split,
            "policy": cfg.policy.kind,
            "descriptor": "proprio+phase",
            "n_demos": len(bank.demos),
            "demo_path": str(demo_path),
        }
        ep = run_episode(
            env,
            policy,
            extractor,
            pert,
            init_states[int(init_id)],
            cfg,
            meta=meta,
            instruction=task.language,
            record_frames=cfg.save_video,
        )
        tag = "OK " if ep.success else "FAIL"
        print(
            f"  [{tag}] {suite_name} t{task_id} {shift_name:<14s} init{init_id} "
            f"({split}) len={ep.length:3d} onset={ep.onset:3d} "
            f"({ep.meta['wall_time_s']:.1f}s)"
        )
        episodes.append(ep)
        return ep

    # ---- nominal competence probe -------------------------------------------
    need = int(cfg.n_cal_nominal + cfg.n_eval_nominal)
    competent: List[int] = []
    if cfg.competence_probe > 0:
        max_attempts = min(
            max(int(cfg.competence_probe), 2 * need), init_states.shape[0]
        )
        for init_id in range(max_attempts):
            ep = _run(
                "nominal", 0.0, init_id, "probe",
                make_perturbation(None, 0.0, None, cfg.seed + init_id), cfg.seed + init_id,
            )
            if ep.success:
                competent.append(init_id)
            if len(competent) >= need:
                break
    if not competent:  # probe disabled, or nothing worked
        competent = [int(i) for i in cfg.nominal_init_ids][:need]
        for init_id in competent:
            _run(
                "nominal", 0.0, init_id, "probe",
                make_perturbation(None, 0.0, None, cfg.seed + init_id), cfg.seed + init_id,
            )
    probe_eps = [e for e in episodes if e.meta["shift"] == "nominal"]
    probe_ok = [e for e in probe_eps if e.success]
    for i, ep in enumerate(probe_ok):  # only successful probe rollouts are used
        ep.meta["split"] = "cal" if i < cfg.n_cal_nominal else "eval"
    print(
        f"  [probe] stand-in solved {len(probe_ok)}/{len(probe_eps)} probed "
        f"init states -> cal={competent[:cfg.n_cal_nominal]} "
        f"eval={competent[cfg.n_cal_nominal:cfg.n_cal_nominal + cfg.n_eval_nominal]}"
    )

    # ---- shifted rollouts on the competent initial states --------------------
    shift_inits = competent[: int(cfg.max_shifted_inits)]
    for shift in cfg.shifts:
        for j, init_id in enumerate(shift_inits):
            pert = make_perturbation(
                shift.name, shift.magnitude, shift.params, cfg.seed + 1000 + j
            )
            _run(shift.name, shift.magnitude, init_id, "eval", pert, cfg.seed + 1000 + j)

    env.close()

    # ---- persist -------------------------------------------------------------
    for ep in episodes:
        fname = (
            f"{tags}_{ep.meta['shift']}_init{ep.meta['init_id']}_"
            f"{ep.meta['split']}.npz"
        )
        ep.meta["npz"] = fname
        save_episode(episodes_dir / fname, ep)
        if ep.frames is not None:
            np.save(frames_dir / fname.replace(".npz", "_frames.npy"), ep.frames[::2])
            ep.frames = None
    return episodes



# ---------------------------------------------------------------------- analysis
def fit_detectors(cfg, episodes):
    """Fit the signals + conformal thresholds on successful nominal rollouts."""
    cal = [e for e in episodes if e.meta.get("split") == "cal" and e.success]
    if not cal:  # degenerate fallback: use any successful nominal rollout
        cal = [e for e in episodes if e.meta["shift"] == "nominal" and e.success]
    if not cal:
        raise RuntimeError("no successful nominal rollout to calibrate on")
    print(f"[calibration] {len(cal)} successful nominal episodes, alpha={cfg.conformal.alpha}")
    scorer = SignalScorer(cfg.signals, device=cfg.signals.visual.device)
    scorer.fit(stack_raw([e.raw for e in cal]))
    cal_scores = {s: [scorer.score_episode(e.raw)[s] for e in cal] for s in SIGNALS}
    conformal = SplitConformal(cfg.conformal.alpha, "both").fit(cal_scores)
    return scorer, conformal


def evaluate(cfg, episodes, scorer, conformal) -> dict:
    """Per-shift and pooled detection metrics for the five signals."""
    scores = [scorer.score_episode(e.raw) for e in episodes]
    labels = np.array([0 if e.success else 1 for e in episodes])
    ep_score = {
        s: np.array([float(sc[s].max()) for sc in scores]) for s in SIGNALS
    }
    alarms = {
        s: [
            conformal.alarm_step(s, sc[s], window=cfg.conformal.alarm_window)
            for sc in scores
        ]
        for s in SIGNALS
    }
    alarms_raw = {
        s: [conformal.alarm_step(s, sc[s], window=1) for sc in scores] for s in SIGNALS
    }
    nominal_eval = [
        i
        for i, e in enumerate(episodes)
        if e.meta["shift"] == "nominal" and e.meta["split"] == "eval"
    ]
    # false alarms are only meaningful on *successful* nominal rollouts
    nominal_ok = [i for i in nominal_eval if labels[i] == 0]
    report = {
        "alpha": cfg.conformal.alpha,
        "alarm_window": cfg.conformal.alarm_window,
        "thresholds": conformal.to_dict(),
        "signals": list(SIGNALS),
        "per_shift": {},
        "matrix_auroc": {},
        "matrix_fpr": {},
        "pooled": {},
    }
    for shift in [s.name for s in cfg.shifts]:
        idx = [i for i, e in enumerate(episodes) if e.meta["shift"] == shift]
        pos = [i for i in idx if labels[i] == 1]
        succ = [i for i in idx if labels[i] == 0]
        neg = [i for i in nominal_ok] + succ
        cell = {
            "n_fail": len(pos),
            "n_succ": len(succ),
            "n_succ_ref": len(neg),
            "signals": {},
        }
        for s in SIGNALS:
            point = lo = hi = ap = float("nan")
            if pos and neg:
                sc = [ep_score[s][i] for i in pos + neg]
                lb = [1] * len(pos) + [0] * len(neg)
                point, lo, hi = metrics.bootstrap_metric_ci(
                    sc, lb, metrics.auroc, n_boot=500, seed=cfg.seed
                )
                ap = metrics.auprc(sc, lb)
            tpr = (
                float(np.mean([alarms[s][i] is not None for i in pos]))
                if pos
                else float("nan")
            )
            fpr_nom = (
                float(np.mean([alarms[s][i] is not None for i in nominal_ok]))
                if nominal_ok
                else float("nan")
            )
            leads = [
                int(lead_time(alarms[s][i], episodes[i].onset, episodes[i].length))
                for i in pos
                if alarms[s][i] is not None
            ]
            leads = [v for v in leads if v is not None]
            tpr_raw = (
                float(np.mean([alarms_raw[s][i] is not None for i in pos]))
                if pos
                else float("nan")
            )
            fpr_raw = (
                float(np.mean([alarms_raw[s][i] is not None for i in nominal_ok]))
                if nominal_ok
                else float("nan")
            )
            cell["signals"][s] = {
                "auroc": point,
                "auroc_ci": [lo, hi],
                "auprc": ap,
                "tpr_at_conformal": tpr,
                "fpr_nominal": fpr_nom,
                "fpr_shift_successful": (
                    float(np.mean([alarms[s][i] is not None for i in succ]))
                    if succ
                    else float("nan")
                ),
                "tpr_stepwise": tpr_raw,
                "fpr_stepwise": fpr_raw,
                "lead_time_mean": float(np.mean(leads)) if leads else None,
                "lead_times": leads,
                "alarm_step": [alarms[s][i] for i in idx],
            }
        report["per_shift"][shift] = cell
        report["matrix_auroc"][shift] = {
            s: cell["signals"][s]["auroc"] for s in SIGNALS
        }
        report["matrix_fpr"][shift] = {
            s: cell["signals"][s]["fpr_shift_successful"] for s in SIGNALS
        }

    # pooled over every episode, failures vs successes
    pos = [i for i in range(len(episodes)) if labels[i] == 1]
    neg = [i for i in range(len(episodes)) if labels[i] == 0]
    for s in SIGNALS:
        sc = [ep_score[s][i] for i in pos + neg]
        lb = [1] * len(pos) + [0] * len(neg)
        if pos and neg:
            point, lo, hi = metrics.bootstrap_metric_ci(
                sc, lb, metrics.auroc, n_boot=500, seed=cfg.seed
            )
            report["pooled"][s] = {
                "auroc": point,
                "auroc_ci": [lo, hi],
                "auprc": metrics.auprc(sc, lb),
                "n_fail": len(pos),
                "n_succ": len(neg),
            }
        else:
            report["pooled"][s] = {"auroc": float("nan"), "auprc": float("nan")}
    return report, scores, ep_score, labels, alarms


# ---------------------------------------------------------------------- figures
def make_figures(
    cfg, episodes, report, scores, ep_score, labels, alarms, frames_dir, out_dir
):
    fig_dir = ensure_dir(Path(out_dir) / "figures")
    vid_dir = ensure_dir(Path(out_dir) / "videos")
    shift_names = [s.name for s in cfg.shifts]
    step_thr = {s: report["thresholds"][s]["step"] for s in SIGNALS}
    frames_dir = Path(frames_dir)

    # 1. what the policy sees under every shift family
    frames_by_shift = {}
    for shift in ["nominal"] + shift_names:
        cands = sorted(frames_dir.glob(f"*_{shift}_init*_frames.npy"))
        if cands:
            frames_by_shift[shift] = np.load(cands[0])
    if frames_by_shift:
        viz.plot_perturbation_preview(
            frames_by_shift, fig_dir / "fig1_protocol_preview.png"
        )
        print(f"  figure -> {fig_dir / 'fig1_protocol_preview.png'}")

    # 2. the signal x shift matrix (proposal's core deliverable)
    viz.plot_signal_matrix(
        report["matrix_auroc"],
        fig_dir / "fig2_signal_shift_matrix.png",
        row_labels=list(SIGNALS),
        col_labels=shift_names,
        title=f"Episode-level failure-detection AUROC "
        f"({cfg.policy.kind} stand-in policy, magnitude={cfg.shifts[0].magnitude})",
    )
    print(f"  figure -> {fig_dir / 'fig2_signal_shift_matrix.png'}")

    # 2b. false-alarm rate matrix: alarms on episodes that the policy survived
    if "matrix_fpr" in report:
        viz.plot_signal_matrix(
            report["matrix_fpr"],
            fig_dir / "fig2b_false_alarm_matrix.png",
            row_labels=list(SIGNALS),
            col_labels=shift_names,
            title="False-alarm rate on surviving episodes "
            "(lower is better; the conformal target is alpha)",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            best_per_column=False,
        )
        print(f"  figure -> {fig_dir / 'fig2b_false_alarm_matrix.png'}")

    # 3. ROC / PR curves on the pooled episode set
    pos = [i for i in range(len(episodes)) if labels[i] == 1]
    neg = [i for i in range(len(episodes)) if labels[i] == 0]
    if pos and neg:
        per_signal = {}
        for s in SIGNALS:
            sc = [ep_score[s][i] for i in pos + neg]
            lb = [1] * len(pos) + [0] * len(neg)
            fpr, tpr, _ = metrics.roc_curve(sc, lb)
            rec, prec, _ = metrics.pr_curve(sc, lb)
            per_signal[s] = {
                "fpr": fpr,
                "tpr": tpr,
                "recall": rec,
                "precision": prec,
                "auroc": metrics.auroc(sc, lb),
                "auprc": metrics.auprc(sc, lb),
            }
        viz.plot_roc_pr(
            per_signal,
            fig_dir / "fig3_roc_pr.png",
            title=f"Episode-level detection curves (all {len(episodes)} episodes)",
        )
        print(f"  figure -> {fig_dir / 'fig3_roc_pr.png'}")

    # 4. detection lead time
    lead_by_signal = {
        s: [
            float(v)
            for shift in shift_names
            for v in report["per_shift"][shift]["signals"][s]["lead_times"]
        ]
        for s in SIGNALS
    }
    if any(lead_by_signal.values()):
        viz.plot_lead_time(lead_by_signal, fig_dir / "fig4_lead_time.png")
        print(f"  figure -> {fig_dir / 'fig4_lead_time.png'}")

    # 5. episode-score distributions per shift
    nominal_eval = [
        i
        for i, e in enumerate(episodes)
        if e.meta["shift"] == "nominal" and e.meta["split"] == "eval"
    ] or [i for i, e in enumerate(episodes) if e.meta["shift"] == "nominal"]
    by_group = {
        "nominal": {s: ep_score[s][nominal_eval] for s in SIGNALS}
    }
    for shift in shift_names:
        idx = [i for i, e in enumerate(episodes) if e.meta["shift"] == shift]
        by_group[shift] = {s: ep_score[s][idx] for s in SIGNALS}
    viz.plot_score_distributions(
        by_group, fig_dir / "fig5_score_distributions.png", list(SIGNALS)
    )
    print(f"  figure -> {fig_dir / 'fig5_score_distributions.png'}")

    # 6. per-episode signal traces, one failing episode per shift
    for shift in shift_names:
        idx = [
            i
            for i, e in enumerate(episodes)
            if e.meta["shift"] == shift and not e.success
        ]
        if not idx:
            continue
        i = idx[0]
        viz.plot_signal_timeseries(
            scores[i],
            step_thr,
            fig_dir / f"fig6_timeseries_{shift}.png",
            signals=list(SIGNALS),
            onset=episodes[i].onset,
            title=f"Failure signals: {shift} (init {episodes[i].meta['init_id']})",
            subtitle=f"{episodes[i].meta['task_name']}  "
            f"success={episodes[i].success}  length={episodes[i].length}",
        )
        print(f"  figure -> {fig_dir / f'fig6_timeseries_{shift}.png'}")

    # 7. videos: best signal of the shift, first failing episode
    if cfg.save_video:
        for shift in shift_names:
            idx = [
                i
                for i, e in enumerate(episodes)
                if e.meta["shift"] == shift and not e.success
            ] or [i for i, e in enumerate(episodes) if e.meta["shift"] == shift]
            if not idx:
                continue
            i = idx[0]
            fpath = frames_dir / episodes[i].meta["npz"].replace(".npz", "_frames.npy")
            if not fpath.is_file():
                continue
            cell = report["per_shift"][shift]["signals"]
            valid = {s: v["auroc"] for s, v in cell.items() if np.isfinite(v["auroc"])}
            best = max(valid, key=valid.get) if valid else "multimodal_anomaly"
            frames = np.load(fpath)
            T = min(frames.shape[0], scores[i][best].shape[0])
            viz.write_rollout_video(
                frames[:T],
                scores[i][best][:T],
                step_thr[best],
                alarms[best][i],
                vid_dir / f"rollout_{shift}.mp4",
                onset=episodes[i].onset,
                signal_name=best,
                subtitle=f"{shift} | best signal: {best}",
            )
            print(f"  video  -> {vid_dir / f'rollout_{shift}.mp4'} (signal={best})")


# ----------------------------------------------------------------------- report
def print_summary(report, cfg):
    shifts = [s.name for s in cfg.shifts]
    print("\n" + "=" * 86)
    print("Per-shift AUROC of episode-level failure prediction (1.00 = perfect)")
    print(f"{'signal':<26s}" + "".join(f"{s[:13]:>14s}" for s in shifts))
    for s in SIGNALS:
        row = f"{s:<26s}"
        for shift in shifts:
            v = report["matrix_auroc"][shift][s]
            row += f"{'n/a':>14s}" if not np.isfinite(v) else f"{v:>14.3f}"
        print(row)

    print("\nFalse-alarm rate on episodes that the policy survived (target <= alpha)")
    print(f"{'signal':<26s}" + "".join(f"{s[:13]:>14s}" for s in shifts))
    for s in SIGNALS:
        row = f"{s:<26s}"
        for shift in shifts:
            v = report.get("matrix_fpr", {}).get(shift, {}).get(s, float("nan"))
            row += f"{'n/a':>14s}" if not np.isfinite(v) else f"{v:>14.2f}"
        print(row)

    print("\nConformal operating point: TPR on failing episodes | FPR on nominal eval")
    for shift in shifts:
        cell = report["per_shift"][shift]
        print(
            f"  {shift:<15s} n_fail={cell['n_fail']:2d} "
            f"n_succ_ref={cell['n_succ_ref']:2d}"
        )
        for s in SIGNALS:
            sig = cell["signals"][s]
            tpr, fpr = sig["tpr_at_conformal"], sig["fpr_nominal"]
            lead = sig["lead_time_mean"]
            print(
                f"     {s:<26s} TPR={tpr:5.2f}  FPR={fpr:5.2f}  "
                f"lead={'n/a' if lead is None else f'{lead:+.1f}'} steps"
            )

    print("\nPooled over all episodes (failures vs successes)")
    for s in SIGNALS:
        p = report["pooled"][s]
        if not np.isfinite(p.get("auroc", float("nan"))):
            print(f"  {s:<26s} n/a")
            continue
        lo, hi = p["auroc_ci"]
        print(
            f"  {s:<26s} AUROC={p['auroc']:.3f} "
            f"[{lo:.3f}, {hi:.3f}]  AUPRC={p['auprc']:.3f}  "
            f"({p['n_fail']} fail / {p['n_succ']} succ)"
        )
    print("=" * 86)


# --------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    cfg = build_config(args)
    out_dir = ensure_dir(args.out_dir)
    episodes_dir = ensure_dir(out_dir / "episodes")
    frames_dir = ensure_dir(out_dir / "frames")
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    from fdlib.features import VisualEncoder

    encoder = VisualEncoder(cfg.signals.visual)
    print(
        f"[encoder] {cfg.signals.visual.extractor} on {encoder.device} "
        f"(dim={encoder.feat_dim})"
    )
    print(f"[output]  {out_dir}")

    episodes: List[Episode] = []
    for suite in cfg.suites:
        for task_id in cfg.task_ids:
            print(f"\n=== {suite} / task {task_id} ===")
            episodes += collect_task(
                cfg, suite, task_id, encoder, episodes_dir, frames_dir
            )
    if not episodes:
        raise RuntimeError("no episode was collected")

    n_succ = sum(1 for e in episodes if e.success)
    print(f"\n[rollouts] {len(episodes)} episodes, {n_succ} successful")

    scorer, conformal = fit_detectors(cfg, episodes)
    report, scores, ep_score, labels, alarms = evaluate(
        cfg, episodes, scorer, conformal
    )
    report["episodes"] = [
        {
            **e.meta,
            "success": bool(e.success),
            "length": e.length,
            "onset": e.onset,
            "onset_alt": e.onset_alt,
            "final_progress": float(e.progress[-1]) if e.progress.size else 0.0,
        }
        for e in episodes
    ]
    report["config"] = cfg.to_dict()
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\n[metrics] -> {out_dir / 'metrics.json'}")

    print("[figures]")
    make_figures(
        cfg, episodes, report, scores, ep_score, labels, alarms, frames_dir, out_dir
    )
    print_summary(report, cfg)
    return report


if __name__ == "__main__":
    main()





