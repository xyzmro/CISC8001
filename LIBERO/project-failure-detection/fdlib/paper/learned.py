"""Reduced-scale generative policies: Diffusion Policy, Flow Matching, SmolVLA adapter.

The failure-detection study needs policies whose actions come from a *multi-modal
generative* model, because two of the five signals (sample disagreement, temporal
inconsistency) only exist for such policies.  Training the official implementations
(1D-UNet diffusion policy at 100 Hz, SmolVLA-450M) is out of scope for one machine;
what is implemented here is a faithful **reduced-scale** version of the same mechanism:

* the visual backbone is a frozen ImageNet MobileNetV3/ResNet (same frozen encoder the
  signals use), so training only touches a small head — minutes on one A6000;
* the head is a FiLM-free MLP denoiser over the flattened action chunk ``(H * A)``,
  conditioned on ``[visual feature, proprio, phase, task one-hot]``;
* ``DiffusionPolicy`` trains a DDPM (epsilon prediction, cosine schedule) and decodes
  ``K`` chunks by running the reverse process on ``K`` noise samples;
* ``FlowMatchingPolicy`` trains a rectified-flow velocity field and decodes with a
  short Euler integration from ``K`` noise samples;
* both execute the sample nearest the mean of the ``K`` samples,
  which is what makes the ``K`` ablation of Table 5 a real behavioural ablation.

The READMEs in ``paper/`` state this scale reduction explicitly; the mechanism (multi-
modal chunk sampling, K-dependent disagreement) is identical to the full-size models.
"""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

try:  # torch is optional: the kNN stand-in and the analysis code do not need it
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False

from fdlib.config import PolicyConfig
from fdlib.envs import obs_images, obs_proprio
from fdlib.policies import BasePolicy, PolicyOutput


def _require_torch():
    if not _HAS_TORCH:
        raise RuntimeError("the learned policies need torch")
    return torch


# --------------------------------------------------------------------- modules
if _HAS_TORCH:

    def timestep_embedding(t: "torch.Tensor", dim: int) -> "torch.Tensor":
        """Sinusoidal embedding of a (B,) continuous time in ``[0, 1]``."""
        half = dim // 2
        freqs = torch.exp(
            -np.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float()[:, None] * 1000.0 * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    class ChunkNet(nn.Module):
        """MLP denoiser / velocity field over a flattened action chunk."""

        def __init__(self, cond_dim: int, chunk_dim: int, hidden: int = 512, n_blocks: int = 3):
            super().__init__()
            self.cond = nn.Sequential(
                nn.Linear(cond_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(),
            )
            self.temb = nn.Sequential(
                nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
            )
            self.inp = nn.Linear(chunk_dim, hidden)
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
                    )
                    for _ in range(n_blocks)
                ]
            )
            self.out = nn.Linear(hidden, chunk_dim)
            self.cond_dim = cond_dim
            self.chunk_dim = chunk_dim
            self.hidden = hidden

        def forward(self, x, t, cond):
            h = self.inp(x) + self.cond(cond) + self.temb(timestep_embedding(t, self.hidden))
            for blk in self.blocks:
                h = h + F.silu(blk(h))
            return self.out(F.silu(h))

    def cosine_betas(n_steps: int, s: float = 0.008) -> np.ndarray:
        """Cosine noise schedule of Nichol & Dhariwal."""
        steps = np.arange(n_steps + 1, dtype=np.float64) / n_steps
        alpha_bar = np.cos((steps + s) / (1 + s) * np.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
        return np.clip(betas, 1e-5, 0.999).astype(np.float32)


# ------------------------------------------------------------------- policies
class _GenerativeChunkPolicy(BasePolicy):
    """Shared plumbing of the learned chunk-generating policies."""

    kind = "generative"

    def __init__(
        self,
        ckpt_path,
        cfg: PolicyConfig,
        action_low: np.ndarray,
        action_high: np.ndarray,
        encoder=None,
        device: str = "cuda:0",
        max_steps: int = 300,
    ):
        torch = _require_torch()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        blob = torch.load(str(ckpt_path), map_location=self.device)
        self.sc = dict(blob["config"])
        self.horizon = int(self.sc["horizon"])
        self.action_dim = int(self.sc["action_dim"])
        self.chunk_dim = self.horizon * self.action_dim
        self.n_samples = int(cfg.n_samples)
        self.monitor_samples = max(self.n_samples, int(cfg.monitor_samples))
        self.execution_horizon = int(cfg.execution_horizon or self.horizon)
        if not 1 <= self.execution_horizon <= self.horizon:
            raise ValueError("execution_horizon must be in [1, horizon]")
        self.net = ChunkNet(
            self.sc["cond_dim"], self.chunk_dim, self.sc["hidden"], self.sc["n_blocks"]
        ).to(self.device)
        self.net.load_state_dict(blob["state_dict"])
        self.net.eval()
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in blob["stats"].items()}
        self.task_index: Dict[str, int] = dict(self.sc.get("task_index", {}))
        self.n_tasks = int(self.sc.get("n_tasks", max(len(self.task_index), 1)))
        self.max_steps = int(self.sc.get("max_steps", max_steps))
        self.task_id = 0
        self.rng = np.random.default_rng(int(cfg.seed))
        if encoder is None:  # same frozen encoder the signals use
            from fdlib.config import VisualConfig
            from fdlib.features import VisualEncoder

            encoder = VisualEncoder(VisualConfig(extractor=self.sc["encoder"], device=device))
        self.encoder = encoder
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        self._plan: Optional[np.ndarray] = None
        self._cursor = 0
        self._samples: Optional[np.ndarray] = None
        self._spread = 0.0
        self.metadata = {
            "kind": self.kind, "checkpoint": str(Path(ckpt_path).resolve()),
            "cond_mode": self.sc.get("cond_mode", "vision"),
            "native_horizon": self.horizon, "execution_horizon": self.execution_horizon,
            "implementation": "reduced_scale_mlp",
        }

    def reset(self, obs=None) -> None:
        self._plan = None
        self._cursor = 0

    def set_seed(self, seed):
        super().set_seed(seed)
        _require_torch().manual_seed(int(seed))

    # ------------------------------------------------------------- conditioning
    def set_task(self, task) -> None:
        """Select the task one-hot: accepts a task id/name of the training suite."""
        key = str(task)
        if key in self.task_index:
            self.task_id = int(self.task_index[key])
        elif Path(key).name in self.task_index:
            self.task_id = int(self.task_index[Path(key).name])
        else:
            self.task_id = 0  # unseen task -> first slot (documented limitation)

    def _condition(self, obs, step: int):
        torch = _require_torch()
        prop = obs_proprio(obs)
        prop = (prop - self.stats["prop_mean"]) / self.stats["prop_std"]
        phase = np.array([min(step / max(self.max_steps, 1), 1.0)], dtype=np.float32)
        onehot = np.zeros(self.n_tasks, dtype=np.float32)
        onehot[self.task_id % max(self.n_tasks, 1)] = 1.0
        parts = [prop, phase, onehot]
        if self.sc.get("cond_mode", "vision") != "proprio":
            feat = self.encoder.encode(obs_images(obs)[None])[0]
            feat = (feat - self.stats["feat_mean"]) / self.stats["feat_std"]
            parts.insert(0, feat)
        cond = np.concatenate(parts).astype(np.float32)
        return torch.from_numpy(cond).to(self.device)

    def _denormalise(self, samples: np.ndarray) -> np.ndarray:
        """``(K, H*A)`` normalised -> ``(K, H, A)`` in actuator units."""
        x = samples.reshape(samples.shape[0], self.horizon, self.action_dim)
        x = x * self.stats["act_std"][None, None, :] + self.stats["act_mean"][None, None, :]
        return np.clip(x, self.action_low, self.action_high).astype(np.float32)

    def act(self, obs, step, sim_state=None) -> PolicyOutput:
        # Action-chunked deployment (as in Diffusion Policy): decode a plan of H actions,
        # execute the configured number of actions before replanning. Protocol v2 uses
        # the same execution horizon across learned policies and records it explicitly.
        replan = self._plan is None or self._cursor >= self.execution_horizon
        if replan:
            cond = self._condition(obs, step)
            raw = self._decode(cond, self.monitor_samples)
            chunks = self._denormalise(raw)
            # Decode rule: execute the *medoid* sample (closest to the sample mean).  The
            # sample mean itself smears multi-modal action distributions into an invalid
            # action; the medoid keeps a mode while still depending on K (Table 5's K).
            candidates = chunks[:self.n_samples]
            mean = candidates.mean(axis=0, keepdims=True)
            medoid = int(
                np.argmin(((candidates - mean) ** 2).reshape(candidates.shape[0], -1).sum(axis=1))
            )
            self._plan = chunks[medoid]
            self._samples = chunks
            self._spread = float(np.abs(chunks - mean).mean())
            self._cursor = 0
        remaining = self._plan[self._cursor :]
        sampled_remaining = self._samples[:, self._cursor:]
        if remaining.shape[0] < self.horizon:  # pad the tail so shapes never change
            pad = np.repeat(remaining[-1:], self.horizon - remaining.shape[0], axis=0)
            remaining = np.concatenate([remaining, pad], axis=0)
            sampled_remaining = np.concatenate([
                sampled_remaining,
                np.repeat(sampled_remaining[:, -1:], self._cursor, axis=1),
            ], axis=1)
        self._cursor += 1
        return PolicyOutput(
            action_chunk=remaining.astype(np.float32),
            sampled_chunks=sampled_remaining,
            extras={
                "n_samples": float(self.n_samples),
                "chunk_std": float(self._samples.std(axis=0).mean()),
                "sample_spread": self._spread,
                "plan_cursor": float(self._cursor),
                "replan": float(replan),
            },
        )

    def _decode(self, cond, k: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class DiffusionPolicy(_GenerativeChunkPolicy):
    """DDPM over action chunks; ``K`` samples are ``K`` independent reverse processes."""

    kind = "dp"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        torch = _require_torch()
        betas = cosine_betas(int(self.sc.get("diffusion_steps", 100)))
        self.betas = torch.from_numpy(betas).to(self.device)
        self.alphas = (1.0 - self.betas).to(self.device)
        self.alpha_bar = torch.cumprod(self.alphas, dim=0).to(self.device)

    def _decode(self, cond, k: int) -> np.ndarray:
        """DDIM-style strided reverse process (``infer_steps`` << ``diffusion_steps``)."""
        torch = _require_torch()
        n = self.betas.shape[0]
        steps = int(self.sc.get("infer_steps", 20) or 20)
        idx = np.unique(np.linspace(n - 1, 0, min(max(steps, 1), n)).round().astype(int))[::-1]
        with torch.no_grad():
            x = torch.randn(k, self.chunk_dim, device=self.device)
            c = cond[None, :].expand(k, -1)
            for pos, i in enumerate(idx):
                t = torch.full((k,), i / float(n), device=self.device)
                eps = self.net(x, t, c)
                a_bar = self.alpha_bar[i]
                x0 = (x - torch.sqrt(1.0 - a_bar) * eps) / torch.sqrt(a_bar)
                # the schedule ends at a_bar ~ 2e-4, so an imperfect eps estimate would
                # otherwise explode through the division; clip the denoised action chunk
                clip = float(self.sc.get("x0_clip", 3.0))
                x0 = torch.clamp(x0, -clip, clip)
                a_prev = self.alpha_bar[idx[pos + 1]] if pos + 1 < len(idx) else torch.ones_like(a_bar)
                x = torch.sqrt(a_prev) * x0 + torch.sqrt(1.0 - a_prev) * eps
        return x.cpu().numpy().astype(np.float32)


class FlowMatchingPolicy(_GenerativeChunkPolicy):
    """Rectified flow: learn ``v(x_t, t) = eps - x0`` and integrate ``K`` trajectories."""

    kind = "fm"

    def _decode(self, cond, k: int) -> np.ndarray:
        torch = _require_torch()
        n = int(self.sc.get("ode_steps", 10))
        with torch.no_grad():
            x = torch.randn(k, self.chunk_dim, device=self.device)
            c = cond[None, :].expand(k, -1)
            for i in range(n):
                t = torch.full((k,), i / float(n), device=self.device)
                x = x + self.net(x, t, c) / float(n)
        return x.cpu().numpy().astype(np.float32)


# Kept here as a public import for existing callers.
from fdlib.paper.smolvla import SmolVLAPolicy


# -------------------------------------------------------------------- factory
def ckpt_path_for(root, kind: str, suite: str, cond_mode: str = "") -> Path:
    """Where :mod:`fdlib.paper.train` writes the checkpoint of ``(kind, suite)``."""
    suffix = "__proprio" if cond_mode == "proprio" else ""
    return Path(root) / "ckpt" / f"{kind}__{suite}{suffix}.pt"


def make_paper_policy(
    kind: str,
    *,
    cfg: PolicyConfig,
    action_low,
    action_high,
    bank=None,
    ckpt=None,
    encoder=None,
    device: str = "cuda:0",
    root="runs",
    suite: Optional[str] = None,
    max_steps: int = 300,
    smolvla_config=None,
    ckpt_revision=None,
) -> BasePolicy:
    """Build any policy of the zoo behind the common :class:`BasePolicy` interface."""
    kind = (kind or "").lower()
    if kind in ("knn", "state_retrieval", "standin"):
        from fdlib.policies import make_policy

        return make_policy("state_retrieval", bank, cfg, action_low, action_high)
    if kind in ("dp", "fm"):
        candidates = []
        if ckpt:
            candidates.append(Path(str(ckpt)))
        if suite:
            default_root = Path(__file__).resolve().parents[2] / "runs"
            for root_ in (Path(root), default_root):
                # a proprio-only checkpoint takes precedence over the vision one
                candidates.append(ckpt_path_for(root_, kind, suite, "proprio"))
                candidates.append(ckpt_path_for(root_, kind, suite))
        seen, found = set(), []
        for cand in candidates:
            if not cand.exists():
                continue
            key = cand.resolve()  # relative `runs/...` and the absolute default root can
            if key in seen:       # point at the same file; count it once
                continue
            seen.add(key)
            found.append(cand)
        path = found[0] if found else None
        if path is None:
            raise FileNotFoundError(
                f"no checkpoint for {kind!r} (looked at "
                + ", ".join(str(c) for c in candidates)
                + f"); run `python -m fdlib.paper.cli train --policies {kind}`"
            )
        if len(found) > 1:
            # e.g. dp__<suite>.pt (vision) and dp__<suite>__proprio.pt both on disk: the
            # proprio one wins, which silently defeats a re-train with --cond-mode vision.
            print(
                f"[ckpt] {kind}/{suite}: using {path.name}; also on disk: "
                + ", ".join(p.name for p in found[1:])
                + " (precedence: --ckpt > *__proprio.pt > *.pt). Rename/move the "
                "unwanted one (or pass --ckpt) to switch conditioning."
            )
        cls = DiffusionPolicy if kind == "dp" else FlowMatchingPolicy
        return cls(
            path,
            cfg,
            action_low,
            action_high,
            encoder=encoder,
            device=device,
            max_steps=max_steps,
        )
    if kind in ("smolvla", "vla"):
        return SmolVLAPolicy(ckpt, cfg, device=device, action_low=action_low,
                             action_high=action_high, input_config=smolvla_config,
                             revision=ckpt_revision)
    raise ValueError(f"unknown policy kind: {kind!r}")

