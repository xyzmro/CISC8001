"""Rollout collection for the paper protocol.

For every ``(policy, suite, seed)`` this driver

1. assigns disjoint initial-state groups before observing outcomes, shared by policies;
2. optionally tunes severity on a separate group;
3. runs nominal fit/calibration/evaluation episodes and shifted evaluation cells;
4. writes one ``.npz`` per episode plus a ``manifest.json`` with the severity curves,
   the selected initial states and the run configuration.

No signal is fitted here: everything downstream (scoring, conformal, ensemble,
ablations, tables) reads the raw descriptors back, so thresholds and table entries can
be recomputed without re-simulating anything.

Usage::

    python -m fdlib.paper.collect --preset local --policies dp fm --tag main
"""

import json
import hashlib
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fdlib.config import DemoConfig, EnvConfig, PolicyConfig, SignalConfig, VisualConfig
from fdlib.paper.protocol import (
    SEVERITY_GRID,
    Protocol,
    allocate_initial_states,
    severity_for,
    tune_from_curve,
)
from fdlib.paths import ensure_dir, find_demo_file
from fdlib.perturbations import make_perturbation
from fdlib.rollouts import run_episode, save_episode, load_episode
from fdlib.scoring import DescriptorExtractor


def build_cfg(proto: Protocol, n_samples: Optional[int] = None) -> DemoConfig:
    """The ``DemoConfig`` subset that :func:`fdlib.rollouts.run_episode` needs."""
    return DemoConfig(
        env=EnvConfig(max_steps=proto.max_steps, camera_height=proto.camera_size,
                      camera_width=proto.camera_size, settle_steps=proto.settle_steps),
        policy=PolicyConfig(
            horizon=proto.horizon,
            n_samples=int(n_samples or proto.n_samples),
            monitor_samples=proto.monitor_samples,
            max_demos=proto.demos_per_task,
            kind="paper",
            execution_horizon=proto.execution_horizon,
        ),
        signals=SignalConfig(
            knn_k=proto.knn_k,
            density=proto.density,
            time_bins=proto.time_bins,
            visual=VisualConfig(extractor=proto.encoder),
        ),
    )


def setup_task(policy_name: str, suite: str, task_id: int, proto: Protocol, cfg: DemoConfig, encoder, device: str, ckpt=None, smolvla_config=None, ckpt_revision=None):
    """Environment, demonstration bank, policy and descriptor extractor for one task."""
    from libero.libero import benchmark

    from fdlib.data import DemoBank, load_demos
    from fdlib.envs import make_env, task_init_states
    from fdlib.paper.learned import make_paper_policy

    suite_obj = benchmark.get_benchmark_dict()[suite]()
    task = suite_obj.get_task(int(task_id))
    env = make_env(task, cfg.env, seed=0)
    try:
        action_low = np.asarray(env.env.action_spec[0], dtype=np.float32)
        action_high = np.asarray(env.env.action_spec[1], dtype=np.float32)

        bank = None
        if policy_name in ("knn", "state_retrieval", "standin"):
            demo_path = find_demo_file(suite, task.name)
            if demo_path is None:
                raise FileNotFoundError(f"no demonstrations for {suite}/{task.name}")
            bank = DemoBank(load_demos(demo_path, max_demos=cfg.policy.max_demos), horizon=proto.horizon)

        policy = make_paper_policy(
            policy_name,
            cfg=cfg.policy,
            action_low=action_low,
            action_high=action_high,
            bank=bank,
            encoder=encoder,
            device=device,
            root=proto.root,
            suite=suite,
            ckpt=ckpt,
            max_steps=proto.max_steps,
            smolvla_config=smolvla_config,
            ckpt_revision=ckpt_revision,
        )
        if hasattr(policy, "task_index"):  # per-task learned policies index by task id
            policy.set_task(str(task_id))
        elif hasattr(policy, "set_task"):  # SmolVLA conditions on the instruction text
            policy.set_task(task.language)
        extractor = DescriptorExtractor(cfg.signals, action_low, action_high, encoder=encoder)
        init_states = task_init_states(suite_obj, int(task_id))
    except Exception:
        env.close()
        raise
    return env, task, policy, extractor, init_states



def collect_task(
    proto: Protocol,
    policy_name: str,
    suite: str,
    task_id: int,
    seed: int,
    run_dir: Path,
    cfg: DemoConfig,
    encoder,
    device: str = "cuda:0",
    tune: bool = False,
    tune_inits: int = 2,
    ckpt=None,
    verbose: bool = True,
    smolvla_config=None,
    ckpt_revision=None,
) -> Dict:
    """Collect every episode of one ``(policy, suite, task, seed)`` cell."""
    cfg = replace(cfg, policy=replace(cfg.policy, seed=int(seed)))
    env, task, policy, extractor, init_states = setup_task(
        policy_name, suite, task_id, proto, cfg, encoder, device, ckpt=ckpt,
        smolvla_config=smolvla_config, ckpt_revision=ckpt_revision,
    )
    # Commit each finished episode, not only the final task. A paper-sized run can
    # be interrupted without discarding hours of simulator work.
    episodes = []
    entries: List[Dict] = []
    severity_curve: Dict[str, Dict[str, List[float]]] = {}
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = {"protocol": proto.to_dict(), "policy": policy_name, "suite": suite,
                "task_id": task_id, "seed": seed, "cfg": cfg.to_dict(),
                "checkpoint": str(ckpt), "revision": ckpt_revision,
                "smolvla_config": (Path(smolvla_config).read_text() if smolvla_config else None),
                "tune": tune, "tune_inits": tune_inits}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def _run(shift: str, magnitude: float, init_id: int, split: str, pert_seed: int):
        meta = {
            "suite": suite,
            "task_id": int(task_id),
            "task_name": task.name,
            "shift": shift,
            "condition": "nominal" if shift == "nominal" else shift,
            "magnitude": float(magnitude),
            "init_id": int(init_id),
            "split": split,
            "policy": policy_name,
            "seed": int(seed),
            "protocol": proto.name,
            "tag": proto.tag,
            "n_samples": int(cfg.policy.n_samples),
            "episode_seed": int(seed * 100000 + task_id * 1000 + init_id),
            "protocol_version": proto.protocol_version,
            "collection_fingerprint": fingerprint,
        }
        fname = (f"{suite}_t{task_id}_{shift}_init{init_id}_{split}"
                 + (f"_m{int(round(100 * magnitude)):03d}" if split == "tune" else "") + ".npz")
        target = run_dir / fname
        if target.exists():
            ep = load_episode(target)
            if ep.meta.get("collection_fingerprint") != fingerprint:
                raise ValueError(f"incompatible cached episode {target}; use a new tag")
            episodes.append(ep)
            return ep
        pert = make_perturbation(
            None if shift == "nominal" else shift, float(magnitude), None, int(pert_seed)
        )
        env.seed(meta["episode_seed"])
        ep = run_episode(
            env, policy, extractor, pert, init_states[int(init_id)], cfg,
            meta=meta, instruction=task.language,
        )
        ep.meta["npz"] = fname
        temporary = target.with_suffix(".tmp.npz")
        save_episode(temporary, ep)
        temporary.replace(target)
        if verbose:
            print(f"    [episode] {policy_name}/{suite}/s{seed}/t{task_id} "
                  f"{split}/{shift}/i{init_id}: success={int(ep.success)} "
                  f"steps={ep.length} seconds={ep.meta['wall_time_s']}", flush=True)
        episodes.append(ep)
        return ep

    try:
        # Initial-state groups are assigned before seeing ANY policy outcome. This also
        # gives every architecture the same nominal/shifted evaluation initial states.
        groups = allocate_initial_states(len(init_states), proto, seed * 1009 + task_id,
                                         n_tune=tune_inits if tune else 0)
        nominal_eps = []
        for split, init_ids in groups.items():
            for init_id in init_ids:
                nominal_eps.append(_run("nominal", 0.0, init_id, split, seed * 100 + init_id))
        competent = [e.meta["init_id"] for e in nominal_eps if e.success]
        counts = {role: sum(e.success and e.meta["split"] == role for e in nominal_eps)
                  for role in groups}
        competence = "ok" if counts["fit"] and counts["cal"] else "insufficient_successes"
        if verbose:
            print(f"  [nominal] {suite} t{task_id} {policy_name} s{seed}: "
                  f"{len(competent)}/{len(nominal_eps)} successful; successful splits={counts}")

        shift_inits = groups["eval"][:int(proto.n_shift_inits)]
        used_severities = {}
        for shift in proto.applicable_shifts(policy_name):
            magnitude = severity_for(proto, shift)
            if tune and groups.get("tune"):
                curve = {"magnitudes": [], "success": []}
                tune_ids = groups["tune"]
                for m in SEVERITY_GRID:
                    ok = 0
                    for j, init_id in enumerate(tune_ids):
                        ep = _run(shift, m, init_id, "tune", seed * 1000 + int(m * 100) + j)
                        ok += int(ep.success)
                        ep.meta["split"] = "tune"  # never used for calibration/metrics
                    curve["magnitudes"].append(float(m))
                    curve["success"].append(ok / max(len(tune_ids), 1))
                severity_curve[shift] = curve
                picked = tune_from_curve(curve["magnitudes"], curve["success"])
                magnitude = float(picked if picked is not None else magnitude)
                if verbose:
                    print(
                        f"  [tune] {shift}: "
                        + " ".join(
                            f"{m:.2f}->{s:.2f}"
                            for m, s in zip(curve["magnitudes"], curve["success"])
                        )
                        + f" => {magnitude:.2f}"
                    )
            used_severities[shift] = float(magnitude)
            for j, init_id in enumerate(shift_inits):
                _run(shift, magnitude, init_id, "eval", seed * 1000 + 500 + j)
    finally:
        env.close()

    # ---- 3. persist ---------------------------------------------------------
    for ep in episodes:
        fname = (
            f"{suite}_t{task_id}_{ep.meta['shift']}_"
            f"init{ep.meta['init_id']}_{ep.meta['split']}"
            + (f"_m{int(round(100 * ep.meta['magnitude'])):03d}" if ep.meta["split"] == "tune" else "")
            + ".npz"
        )
        ep.meta["npz"] = fname
        # _run already persisted this episode atomically.
        entries.append(
            {
                **ep.meta,
                "success": bool(ep.success),
                "length": int(ep.length),
                "onset": int(ep.onset),
                "onset_contact": int(ep.onset_contact),
                "onset_stall": int(ep.onset_stall),
                "onset_fixed": int(ep.onset_fixed),
                "final_progress": float(ep.progress[-1]) if ep.progress.size else 0.0,
            }
        )
    return {
        "suite": suite,
        "task_id": int(task_id),
        "seed": int(seed),
        "policy": policy_name,
        "competence": competence,
        "n_solvable": len(competent),
        "solvable_inits": competent,
        "severity": used_severities,
        "initial_state_groups": groups,
        "successful_split_counts": counts,
        "severity_curve": severity_curve,
        "episodes": entries,
    }


def collect_all(
    proto: Protocol,
    policies: Optional[Sequence[str]] = None,
    suites: Optional[Sequence[str]] = None,
    tasks: Optional[Sequence[int]] = None,
    seeds: Optional[Sequence[int]] = None,
    device: str = "cuda:0",
    tune: bool = False,
    tune_inits: int = 2,
    n_samples: Optional[int] = None,
    skip_existing: bool = True,
    ckpt=None,
    smolvla_config=None,
    ckpt_revision=None,
) -> List[Dict]:
    """Collect every cell of the protocol; returns the manifests that were written."""
    from fdlib.features import VisualEncoder

    policies = list(policies or proto.policies)
    suites = list(suites or proto.suites)
    seeds = list(seeds or proto.seeds)
    cfg = build_cfg(proto, n_samples)
    cfg.signals.visual.device = device
    encoder = VisualEncoder(cfg.signals.visual)
    print(
        f"[collect] preset={proto.name} tag={proto.tag} policies={policies} "
        f"suites={suites} seeds={seeds} K={cfg.policy.n_samples} "
        f"n_cal={proto.n_cal} n_eval={proto.n_eval} n_shift={proto.n_shift_inits}"
    )
    manifests = []
    for policy in policies:
        policy_ckpt, policy_revision = ckpt, ckpt_revision
        input_settings = None
        if policy == "smolvla":
            from fdlib.paper.smolvla import DEFAULT_CHECKPOINT, DEFAULT_REVISION, SmolVLAInputConfig
            policy_ckpt = ckpt or os.environ.get("SMOLVLA_CKPT") or DEFAULT_CHECKPOINT
            policy_revision = ckpt_revision or (DEFAULT_REVISION if policy_ckpt == DEFAULT_CHECKPOINT else None)
            input_settings = vars(SmolVLAInputConfig.load(smolvla_config))
        request = {"checkpoint": policy_ckpt, "revision": policy_revision,
                   "smolvla_inputs": input_settings, "tune": bool(tune),
                   "tune_inits": tune_inits, "device": device}
        for suite in suites:
            task_ids = list(tasks) if tasks is not None else proto.task_ids(suite)
            for seed in seeds:
                run_dir = ensure_dir(proto.run_dir(policy, suite, seed))
                manifest_path = run_dir / "manifest.json"
                if manifest_path.exists() and skip_existing:
                    existing = json.loads(manifest_path.read_text())
                    if existing.get("status") == "complete":
                        if (existing.get("protocol") != proto.to_dict()
                                or existing.get("task_ids") != task_ids
                                or existing.get("n_samples") != cfg.policy.n_samples
                                or existing.get("collection_request") != request):
                            raise ValueError("existing run uses different settings; use a new --tag or --no-skip")
                        print(f"[skip] {policy}/{suite}/seed{seed} (matching completed manifest)")
                        manifests.append(existing)
                        continue
                t0 = time.time()
                print(f"\n=== collect {policy} / {suite} / seed{seed} ===")
                cells, rows = [], []
                for task_id in task_ids:
                    try:
                        cell = collect_task(
                            proto, policy, suite, task_id, seed, run_dir, cfg,
                            encoder, device=device, tune=tune, tune_inits=tune_inits,
                            ckpt=policy_ckpt,
                            smolvla_config=smolvla_config, ckpt_revision=policy_revision,
                        )
                    except Exception as exc:  # a broken cell must not kill the run
                        print(f"  [error] {suite} t{task_id}: {type(exc).__name__}: {exc}")
                        cells.append(
                            {"suite": suite, "task_id": task_id, "error": str(exc),
                             "episodes": [], "competence": "error"}
                        )
                        continue
                    cells.append(cell)
                    rows.extend(cell["episodes"])
                manifest = {
                    "policy": policy,
                    "suite": suite,
                    "seed": int(seed),
                    "protocol": proto.to_dict(),
                    "n_samples": int(cfg.policy.n_samples),
                    "cells": cells,
                    "episodes": rows,
                    "wall_time_s": round(time.time() - t0, 1),
                    "task_ids": task_ids,
                    "collection_request": request,
                    "status": "error" if any("error" in c for c in cells) else "complete",
                }
                manifest_path.write_text(json.dumps(manifest, indent=1))
                n_ok = sum(1 for r in rows if r.get("success"))
                print(
                    f"[done] {policy}/{suite}/seed{seed}: {len(rows)} episodes, "
                    f"{n_ok} successful ({manifest['wall_time_s']}s) -> {manifest_path}"
                )
                manifests.append(manifest)
    return manifests


# ------------------------------------------------------------------------ cli
def main(argv=None):
    from fdlib.paper.cli import main as cli_main
    return cli_main(["collect"] + list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
