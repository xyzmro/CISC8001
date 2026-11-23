"""Rollout collection: one episode = one (policy, task, shift, init-state) cell.

Per step we store raw descriptors (see :mod:`fdlib.scoring`) plus task-level
bookkeeping (success, object-displacement progress, failure-onset labels).
Scoring, calibration and metrics are computed afterwards so that thresholds can
be re-derived without re-simulating anything.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from fdlib.config import DemoConfig
from fdlib.envs import (
    get_sim_state,
    make_env,
    object_displacement,
    object_positions,
    object_velocity_norm,
    obs_images,
    set_init_state,
)
from fdlib.perturbations import BasePerturbation
from fdlib.policies import BasePolicy
from fdlib.scoring import DescriptorExtractor


@dataclass
class Episode:
    """One collected rollout."""

    meta: Dict = field(default_factory=dict)
    success: bool = False
    length: int = 0
    actions: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    progress: np.ndarray = field(default_factory=lambda: np.zeros(0))
    raw: Dict[str, np.ndarray] = field(default_factory=dict)
    frames: Optional[np.ndarray] = None  # (T, n_cam, H, W, 3) uint8
    #: failure-onset labels.  ``onset`` is the progress-based one used by the demo;
    #: the three below are the definitions compared in Table 5 of the paper.
    onset: int = 0  # last step of task-relevant object motion (progress, lag 1)
    onset_alt: int = 0  # same, computed on a lag-smoothed progress signal
    onset_contact: int = 0  # last step at which any object was still moving
    onset_stall: int = 0  # last step at which task progress increased (lag 5)
    onset_fixed: int = 0  # T - 50 heuristic reference


#: number of trailing steps of the "fixed" onset reference
FIXED_ONSET_LAG = 50


def _last_contact_step(speeds: np.ndarray, eps: float = 1e-2) -> int:
    """Last step at which any object was still moving (labelling only, no signal)."""
    speeds = np.asarray(speeds, dtype=np.float64).ravel()
    if speeds.size == 0:
        return 0
    moving = np.nonzero(speeds > eps)[0]
    return int(moving[-1]) if moving.size else 0


def _last_motion_step(progress: np.ndarray, eps: float = 2e-3, lag: int = 1) -> int:
    """Last step at which task progress still increased (failure-onset proxy)."""
    progress = np.asarray(progress, dtype=np.float64)
    if progress.size <= lag:
        return 0
    delta = progress[lag:] - progress[:-lag]
    moved = np.nonzero(delta > eps)[0]
    return int(moved[-1] + lag) if moved.size else 0


def run_episode(
    env,
    policy: BasePolicy,
    extractor: DescriptorExtractor,
    perturbation: BasePerturbation,
    init_state: np.ndarray,
    cfg: DemoConfig,
    meta: Optional[Dict] = None,
    instruction: str = "",
    record_frames: bool = False,
) -> Episode:
    """Run a single episode and return everything needed downstream."""
    # A fresh `reset()` is required for episode independence: `set_init_state`
    # only restores the MuJoCo state and leaves the OSC controller / gripper
    # action history untouched, which would leak state between episodes.
    env.reset()
    obs = set_init_state(env, init_state)
    for _ in range(int(cfg.env.settle_steps)):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
    obs, pert_info = perturbation.apply(env, obs)
    instruction = perturbation.transform_instruction(instruction)

    if meta and "episode_seed" in meta:
        policy.set_seed(int(meta["episode_seed"]))
    policy.reset(obs)
    policy.set_instruction(instruction)
    extractor.reset()
    initial_objects = object_positions(obs)

    steps: List[Dict[str, np.ndarray]] = []
    actions: List[np.ndarray] = []
    progress: List[float] = []
    speeds: List[float] = []
    frames: List[np.ndarray] = []
    policy_times, descriptor_times = [], []
    success = False
    max_steps = int(cfg.env.max_steps)
    t0 = time.time()

    for step in range(max_steps):
        obs_shifted = perturbation.transform_obs(obs)
        tic = time.perf_counter()
        out = policy.act(obs_shifted, step, sim_state=get_sim_state(env))
        policy_times.append(time.perf_counter() - tic)
        tic = time.perf_counter()
        desc = extractor.compute(obs_shifted, step, out, max_steps)
        descriptor_times.append(time.perf_counter() - tic)
        # privileged object speed: used *only* for the onset labels of Table 4/5,
        # never as a detection signal
        desc["obj_speed"] = np.float32(object_velocity_norm(env))
        steps.append(desc)
        action = np.asarray(out.action_chunk[0], dtype=np.float32)
        actions.append(action)
        if record_frames:
            frames.append(obs_images(obs_shifted))
        obs, _reward, _done, _info = env.step(action)
        progress.append(object_displacement(obs, initial_objects))
        speeds.append(object_velocity_norm(env))
        if env.check_success():
            success = True
            break

    progress_arr = np.asarray(progress, dtype=np.float32)
    raw = {
        k: np.stack([s[k] for s in steps]).astype(np.float32) for k in steps[0].keys()
    }
    episode = Episode(
        meta={
            **(meta or {}),
            "instruction": instruction,
            "perturbation": pert_info,
            "wall_time_s": round(time.time() - t0, 2),
            "success": bool(success),
            "policy_info": getattr(policy, "metadata", {"kind": policy.kind if hasattr(policy, "kind") else type(policy).__name__}),
            "timing_ms": {
                "policy_mean": float(np.mean(policy_times) * 1000),
                "policy_p95": float(np.percentile(policy_times, 95) * 1000),
                "descriptor_mean": float(np.mean(descriptor_times) * 1000),
                "descriptor_p95": float(np.percentile(descriptor_times, 95) * 1000),
                "scope": "policy inference + online descriptors; excludes offline density scoring",
            },
        },
        success=bool(success),
        length=len(actions),
        actions=np.stack(actions),
        progress=progress_arr,
        raw=raw,
        frames=np.stack(frames) if frames else None,
        onset=_last_motion_step(progress_arr, lag=1),
        onset_alt=_last_motion_step(progress_arr, lag=5),
        onset_contact=_last_contact_step(np.asarray(speeds, dtype=np.float64)),
        onset_stall=_last_motion_step(progress_arr, lag=5),
        onset_fixed=max(len(actions) - FIXED_ONSET_LAG, 0),
    )
    return episode


def save_episode(path, episode: Episode, save_frames: bool = False) -> None:
    """Write an episode to ``.npz`` (raw descriptors + bookkeeping)."""
    payload = dict(episode.raw)
    payload.update(
        {
            "meta_json": np.array(json.dumps(episode.meta)),
            "actions": episode.actions,
            "progress": episode.progress,
            "success": np.array(episode.success),
            "onset": np.array(episode.onset),
            "onset_alt": np.array(episode.onset_alt),
            "onset_contact": np.array(episode.onset_contact),
            "onset_stall": np.array(episode.onset_stall),
            "onset_fixed": np.array(episode.onset_fixed),
        }
    )
    if save_frames and episode.frames is not None:
        payload["frames"] = episode.frames
    np.savez_compressed(path, **payload)


def load_episode(path) -> Episode:
    with np.load(path, allow_pickle=False) as data:
        raw = {
            k: data[k]
            for k in data.files
            if k
            not in (
                "meta_json",
                "actions",
                "progress",
                "success",
                "onset",
                "onset_alt",
                "onset_contact",
                "onset_stall",
                "onset_fixed",
                "frames",
            )
        }
        frames = data["frames"] if "frames" in data.files else None
        return Episode(
            meta=json.loads(str(data["meta_json"])),
            success=bool(data["success"]),
            length=int(data["actions"].shape[0]),
            actions=data["actions"],
            progress=data["progress"],
            raw=raw,
            frames=frames,
            onset=int(data["onset"]),
            onset_alt=int(data["onset_alt"]),
            onset_contact=int(data["onset_contact"]) if "onset_contact" in data.files else int(data["onset"]),
            onset_stall=int(data["onset_stall"]) if "onset_stall" in data.files else int(data["onset_alt"]),
            onset_fixed=int(data["onset_fixed"]) if "onset_fixed" in data.files else max(int(data["actions"].shape[0]) - 50, 0),
        )
