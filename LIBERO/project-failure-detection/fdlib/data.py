"""Demonstration loading and a normalised nearest-neighbour memory.

Only proprioceptive fields are loaded by default (``actions`` + a compact
proprio descriptor) which keeps the demo fast; images are optional and used by
the visualisation code.

The proprio descriptor must be computed identically for demonstrations and for
live environment observations — see :func:`fdlib.envs.obs_proprio`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import h5py
import numpy as np

#: proprioceptive fields as recorded in the LIBERO demonstration files
DEMO_PROPRIO_KEYS = ("ee_pos", "ee_ori", "gripper_states", "joint_states")


@dataclass
class Demo:
    """One demonstration."""

    actions: np.ndarray  # (T, 7)
    states: np.ndarray  # (T, 92) flattened MuJoCo state
    proprio: np.ndarray  # (T, 15) descriptor shared with the policy
    images: Optional[np.ndarray] = None  # (T, 2, H, W, 3) uint8, optional

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


def _proprio_from_h5(demo: h5py.Group) -> np.ndarray:
    obs = demo["obs"]
    parts = [np.asarray(obs[k], dtype=np.float32) for k in DEMO_PROPRIO_KEYS]
    return np.concatenate(parts, axis=1)


def load_demos(
    path,
    max_demos: Optional[int] = None,
    with_images: bool = False,
    image_cameras: Sequence[str] = ("agentview_rgb", "eye_in_hand_rgb"),
) -> List[Demo]:
    """Load demonstrations from a LIBERO ``*_demo.hdf5`` file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"demonstration file not found: {path}")
    demos: List[Demo] = []
    with h5py.File(path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
        if max_demos is not None:
            keys = keys[: max_demos]
        for key in keys:
            grp = f["data"][key]
            proprio = _proprio_from_h5(grp)
            images = None
            if with_images:
                images = np.stack(
                    [
                        np.stack([grp["obs"][cam][()] for cam in image_cameras], axis=1)
                    ],
                    axis=0,
                )[0]  # (T, n_cam, H, W, 3)
            demos.append(
                Demo(
                    actions=np.asarray(grp["actions"], dtype=np.float32),
                    states=np.asarray(grp["states"], dtype=np.float32),
                    proprio=proprio,
                    images=images,
                )
            )
    return demos


class DemoBank:
    """Flattened step-wise memory over demonstrations for kNN behavioural cloning.

    All steps of all demonstrations are concatenated; a query returns the
    ``k`` nearest (demonstration, step) pairs under the normalised proprio
    metric, optionally restricted to a temporal window around the current
    control step (``time_window``), which is what makes the stand-in policy a
    *time-conditioned* policy rather than a purely reactive one.
    """

    def __init__(self, demos: Sequence[Demo], horizon: int = 10):
        if not demos:
            raise ValueError("DemoBank needs at least one demonstration")
        self.demos = list(demos)
        self.horizon = int(horizon)
        self.flat = np.concatenate([d.proprio for d in self.demos], axis=0).astype(
            np.float32
        )
        self.owner = np.concatenate(
            [np.full(d.length, i, dtype=np.int32) for i, d in enumerate(self.demos)]
        )
        self.step = np.concatenate(
            [np.arange(d.length, dtype=np.int32) for d in self.demos]
        )
        self.mean = self.flat.mean(axis=0)
        self.std = self.flat.std(axis=0) + 1e-6
        self.norm = (self.flat - self.mean) / self.std
        #: typical demonstration length, used to keep the phase prior meaningful
        #: when a rollout runs longer than every demonstration
        self.max_step = int(np.percentile(self.step, 95))
        #: first MuJoCo state of every demonstration — used by the *stand-in*
        #: policy to pick which demonstration an episode starts from (LIBERO's
        #: initial states are pruned first states of demonstrations)
        self.first_states = np.stack([d.states[0] for d in self.demos])
        self.all_states = np.concatenate([d.states for d in self.demos], axis=0)
        # normalise with the statistics of *all* states: at t=0 every velocity is
        # exactly zero, so per-first-state statistics would explode
        self.state_mean = self.all_states.mean(axis=0)
        self.state_std = self.all_states.std(axis=0) + 1e-3

    # ------------------------------------------------------------------ utils
    def normalize(self, proprio: np.ndarray) -> np.ndarray:
        return (np.asarray(proprio, dtype=np.float32) - self.mean) / self.std

    @property
    def action_dim(self) -> int:
        return int(self.demos[0].actions.shape[1])

    @property
    def n_steps(self) -> int:
        return int(self.flat.shape[0])

    # ------------------------------------------------------------------ query
    def query(
        self,
        proprio: np.ndarray,
        step: int,
        k: int,
        time_window: int = 0,
        time_weight: float = 0.0,
        demo_filter: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(owners, steps, distances)`` of the ``k`` nearest memories.

        The temporal window is a *soft* constraint: if it holds fewer than ``k``
        candidates (e.g. late in an episode that outlives every demonstration)
        the remaining slots are filled from the finite candidates only, so the
        returned distances are always finite.
        """
        q = self.normalize(proprio)[None, :]
        base = np.linalg.norm(self.norm - q, axis=1)
        base = np.where(np.isfinite(base), base, np.inf)
        if not np.isfinite(base).any():  # degenerate query (e.g. NaNs)
            base = np.linalg.norm(self.norm, axis=1)
        # soft temporal prior: prefer memories at a similar phase of the task
        if time_weight and time_weight > 0:
            span = max(self.max_step, 1)
            base = base + float(time_weight) * np.abs(self.step - int(step)) / span
        # the demonstration lock and the temporal window are both soft: fall back
        # in stages so that a query always returns at least one neighbour
        for df, tw in (
            (demo_filter, int(time_window)),
            (demo_filter, 0),
            (None, int(time_window)),
            (None, 0),
        ):
            dist = base.copy()
            if df is not None:
                dist = np.where(self.owner == int(df), dist, np.inf)
            if tw > 0:
                dist = np.where(np.abs(self.step - int(step)) <= tw, dist, np.inf)
            finite = np.isfinite(dist)
            if finite.any():
                break
        k = int(max(1, min(k, int(finite.sum()), self.n_steps)))
        idx = np.argpartition(dist[finite], k - 1)[:k]
        idx = np.nonzero(finite)[0][idx]
        idx = idx[np.argsort(dist[idx])]
        return self.owner[idx], self.step[idx], dist[idx]


    def action_chunk(self, demo_idx: int, step: int) -> np.ndarray:
        """Action chunk of length ``horizon`` starting at ``step`` (edge padded)."""
        actions = self.demos[int(demo_idx)].actions
        end = min(int(step) + self.horizon, actions.shape[0])
        chunk = actions[int(step) : end]
        if chunk.shape[0] < self.horizon:  # pad with the last action
            pad = np.repeat(chunk[-1:], self.horizon - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        return chunk.astype(np.float32)

    def demo_lengths(self) -> List[int]:
        return [d.length for d in self.demos]

    def select_demo(self, sim_state: np.ndarray) -> int:
        """Index of the demonstration whose *initial* state matches ``sim_state``.

        Privileged helper for the offline stand-in policy only; learned policies
        and all failure signals never use simulator state.  Only dims that
        actually vary across demonstrations are used (constant dims such as
        object velocities would otherwise dominate the metric).
        """
        s = np.asarray(sim_state, dtype=np.float32)
        std = self.state_std
        informative = std > max(1e-2, 0.05 * float(np.median(std)))
        if not informative.any():
            informative = np.ones_like(std, dtype=bool)
        first = self.first_states[:, informative]
        query = s[informative]
        scale = std[informative]
        return int(np.argmin(np.linalg.norm((first - query[None, :]) / scale, axis=1)))
