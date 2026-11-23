"""Policy interface and offline stand-in policies.

The study needs a *common* interface so that Diffusion Policy, a flow-matching
policy and a VLA can all be dropped in without touching the detection code::

    class Policy:
        horizon: int            # action-chunk length H
        n_samples: int          # K chunks sampled per control step
        action_dim: int
        def reset(self, obs=None) -> None
        def act(self, obs, step, sim_state=None) -> PolicyOutput

``PolicyOutput.sampled_chunks`` (K, H, A) is what the action-sample-disagreement
signal needs — diffusion/flow models get it by decoding K noise samples, VLAs by
sampling K times or by using an action-head ensemble.

``StateRetrievalPolicy`` is an *offline stand-in* that makes the whole pipeline
runnable before any model is trained: a time-conditioned kNN behavioural-cloning
policy whose memory is the demonstration set.  It reproduces the failure mode
the proposal is about (memorisation, not generalisation): it only sees
proprioception, so under object-layout shifts it keeps executing the memorised
actions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, TYPE_CHECKING

import numpy as np

from fdlib.config import PolicyConfig
if TYPE_CHECKING:
    from fdlib.data import DemoBank
from fdlib.envs import obs_proprio


@dataclass
class PolicyOutput:
    """What a policy returns at one control step."""

    action_chunk: np.ndarray  # (H, A) aggregated chunk actually executed from
    sampled_chunks: np.ndarray  # (K, H, A) individual samples
    extras: Dict[str, float] = field(default_factory=dict)


class BasePolicy:
    """Minimal policy protocol."""

    horizon: int = 1
    n_samples: int = 1
    action_dim: int = 7

    def set_instruction(self, instruction: str) -> None:
        """Language-free policies deliberately ignore instructions."""
        pass

    def set_seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))

    def reset(self, obs: Optional[Dict[str, np.ndarray]] = None) -> None:
        pass

    def act(
        self,
        obs: Dict[str, np.ndarray],
        step: int,
        sim_state: Optional[np.ndarray] = None,
    ) -> PolicyOutput:  # pragma: no cover - interface
        raise NotImplementedError


class StateRetrievalPolicy(BasePolicy):
    """Time-conditioned kNN behaviour cloning over demonstrations (offline)."""

    def __init__(
        self,
        bank: DemoBank,
        cfg: PolicyConfig,
        action_low: np.ndarray,
        action_high: np.ndarray,
    ):
        self.bank = bank
        self.cfg = cfg
        self.horizon = int(cfg.horizon)
        self.n_samples = int(cfg.n_samples)
        self.monitor_samples = max(self.n_samples, int(cfg.monitor_samples))
        self.action_dim = int(bank.action_dim)
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        self.rng = np.random.default_rng(cfg.seed)
        self._locked_demo: Optional[int] = None

    def reset(self, obs=None) -> None:
        self._locked_demo = None

    def act(self, obs, step, sim_state=None) -> PolicyOutput:
        desc = obs_proprio(obs)
        # keep the phase prior meaningful even when the rollout outlives the demos
        phase = min(int(step), int(self.bank.max_step))
        if self.cfg.lock_demo:
            if self._locked_demo is None:
                if self.cfg.demo_select == "sim_state" and sim_state is not None:
                    self._locked_demo = self.bank.select_demo(sim_state)
                else:
                    owners, _, _ = self.bank.query(
                        desc,
                        phase,
                        1,
                        int(self.cfg.time_window),
                        float(self.cfg.time_weight),
                    )
                    self._locked_demo = int(owners[0])
            demo_filter: Optional[int] = self._locked_demo
        else:
            demo_filter = None
        owners, steps, dists = self.bank.query(
            desc,
            phase,
            int(self.cfg.n_neighbors),
            int(self.cfg.time_window),
            float(self.cfg.time_weight),
            demo_filter,
        )
        # sample K chunks from the neighbour set, weighted by proximity
        weights = np.exp(-(dists - dists.min()) / (dists.std() + 1e-6))
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.isfinite(weights).all() or weights.sum() <= 0:
            weights = np.ones_like(dists)
        weights = weights / weights.sum()
        picks = self.rng.choice(len(owners), size=self.monitor_samples, p=weights)
        chunks = np.stack(
            [self.bank.action_chunk(owners[i], steps[i]) for i in picks], axis=0
        ).astype(np.float32)
        chunks += self.rng.normal(
            0.0, float(self.cfg.action_jitter), size=chunks.shape
        ).astype(np.float32)
        chunks = np.clip(chunks, self.action_low, self.action_high)
        # the executed chunk is the nearest neighbour's (most competent) chunk;
        # the K samples are what the disagreement signal is computed from
        best = self.bank.action_chunk(owners[0], steps[0])
        return PolicyOutput(
            action_chunk=np.clip(best, self.action_low, self.action_high),
            sampled_chunks=chunks,
            extras={
                "nn_dist_mean": float(np.mean(dists)),
                "nn_dist_min": float(np.min(dists)),
                "n_candidates": float(len(owners)),
                "n_samples": float(self.n_samples),
            },
        )


class DemoReplayPolicy(BasePolicy):
    """Replay the demonstration whose first state matches the reset (debug/viz)."""

    def __init__(self, bank: DemoBank):
        self.bank = bank
        self.horizon = 1
        self.n_samples = 1
        self.action_dim = int(bank.action_dim)
        self._demo = None
        self._t = 0

    def reset(self, obs=None) -> None:
        self._demo = None
        self._t = 0

    def act(self, obs, step, sim_state=None) -> PolicyOutput:
        if self._demo is None:
            _, steps, _ = self.bank.query(
                obs_proprio(obs), step=0, k=1, time_window=0
            )
            self._demo = int(steps[0])
            self._t = int(step)
        demo = self.bank.demos[self._demo]
        idx = min(self._t, demo.length - 1)
        action = demo.actions[idx][None, :].repeat(self.horizon, axis=0)
        self._t += 1
        return PolicyOutput(action_chunk=action, sampled_chunks=action[None])


def make_policy(
    kind: str,
    bank: DemoBank,
    cfg: PolicyConfig,
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> BasePolicy:
    """Factory used by the rollout code.

    Extend this registry with ``diffusion_policy`` / ``flow_policy`` / ``vla``
    adapters; they only need to implement :meth:`BasePolicy.act`.
    """
    if kind == "state_retrieval":
        return StateRetrievalPolicy(bank, cfg, action_low, action_high)
    if kind == "demo_replay":
        return DemoReplayPolicy(bank)
    raise ValueError(f"unknown policy kind: {kind}")

