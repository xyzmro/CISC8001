"""The five failure signals.

Two stages, mirroring how the study should be run:

1. :class:`DescriptorExtractor` runs online during a rollout and stores *raw*
   per-step quantities (action-sample statistics, temporal chunk statistics,
   frozen visual features, proprioceptive features).  Nothing here is fitted.
2. :class:`SignalScorer` is fitted **only on successful (nominal) rollouts** and
   turns raw descriptors into the five scores:

   ``action_disagreement``      std across the K sampled action chunks
   ``temporal_inconsistency``   disagreement of consecutive overlapping chunks
   ``obs_density``              kNN novelty in the frozen visual feature space
   ``time_state_density``       time-conditioned kNN novelty of the state
   ``multimodal_anomaly``       diagonal-Gaussian novelty over all of the above
"""

from typing import Dict, List, Optional

import numpy as np

from fdlib.config import SignalConfig
from fdlib.envs import obs_images, obs_proprio
from fdlib.features import DensityScorer, VisualEncoder
from fdlib.policies import PolicyOutput

RAW_KEYS = (
    "act_std",
    "act_std_max",
    "temporal_diff",
    "act_norm",
    "nn_dist_mean",
    "nn_dist_min",
    "t_frac",
)

SIGNALS = (
    "action_disagreement",
    "temporal_inconsistency",
    "obs_density",
    "time_state_density",
    "multimodal_anomaly",
)


class DescriptorExtractor:
    """Online, training-free per-step descriptor computation."""

    def __init__(self, cfg: SignalConfig, action_low, action_high, encoder=None):
        self.cfg = cfg
        self.encoder = encoder if encoder is not None else VisualEncoder(cfg.visual)
        self.action_range = np.maximum(
            np.asarray(action_high, dtype=np.float32)
            - np.asarray(action_low, dtype=np.float32),
            1e-3,
        )
        self.prev_chunk: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.prev_chunk = None

    def compute(
        self,
        obs: Dict[str, np.ndarray],
        step: int,
        out: PolicyOutput,
        max_steps: int,
    ) -> Dict[str, np.ndarray]:
        all_chunks = np.asarray(out.sampled_chunks, dtype=np.float32)  # (K_max, H, A)
        active_k = int(out.extras.get("n_samples", len(all_chunks)))
        chunks = all_chunks[:active_k]
        scale = self.action_range[None, None, :]
        # (a) action-sample disagreement, normalised by the action range
        if chunks.shape[0] > 1:
            std = chunks.std(axis=0) / scale  # (H, A)
            act_std = float(std.mean())
            act_std_max = float(std.max())
        else:
            act_std = act_std_max = 0.0
        # (b) temporal inconsistency between consecutive overlapping chunks
        cur = np.asarray(out.action_chunk, dtype=np.float32)
        if self.prev_chunk is not None and cur.shape[0] > 1:
            overlap = min(self.prev_chunk.shape[0], cur.shape[0])
            a = self.prev_chunk[1:overlap]
            b = cur[: overlap - 1]
            temporal = (
                float(np.abs(a - b).mean() / self.action_range.mean())
                if a.size
                else 0.0
            )
        else:
            temporal = 0.0
        self.prev_chunk = cur.copy()

        images = obs_images(obs)
        vis_feat = self.encoder.encode(images[None])[0]
        proprio = obs_proprio(obs)
        t_frac = float(step) / max(int(max_steps) - 1, 1)
        state_feat = np.concatenate([proprio, [t_frac]]).astype(np.float32)
        result = {
            "act_std": np.float32(act_std),
            "act_std_max": np.float32(act_std_max),
            "temporal_diff": np.float32(temporal),
            "act_norm": np.float32(np.abs(cur).mean() / self.action_range.mean()),
            "nn_dist_mean": np.float32(out.extras.get("nn_dist_mean", 0.0)),
            "nn_dist_min": np.float32(out.extras.get("nn_dist_min", 0.0)),
            "t_frac": np.float32(t_frac),
            "vis_feat": vis_feat,
            "state_feat": state_feat,
        }
        # Nested independent draws on the SAME executed trajectories isolate the
        # monitor's sampling budget from policy competence. Never fabricate K=16
        # by duplicating K=8 samples.
        for k in (2, 4, 8, 16):
            if k <= len(all_chunks):
                std_k = all_chunks[:k].std(axis=0) / scale
                result[f"act_std_k{k}"] = np.float32(std_k.mean())
                result[f"act_std_max_k{k}"] = np.float32(std_k.max())
        return result


def stack_raw(list_of_raw: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Concatenate per-step raw descriptors of several episodes."""
    keys = list_of_raw[0].keys()
    return {
        k: np.concatenate([np.asarray(r[k]) for r in list_of_raw], axis=0)
        for k in keys
    }


class SignalScorer:
    """Fit on nominal descriptors, score any episode with the five signals."""

    def __init__(self, cfg: SignalConfig, device: str = "cuda:0"):
        self.cfg = cfg
        self.device = device
        self.vis_scorer: Optional[DensityScorer] = None
        self.state_scorer: Optional[DensityScorer] = None
        self.mm_mean: Optional[np.ndarray] = None
        self.mm_std: Optional[np.ndarray] = None
        self.time_bins: int = int(getattr(cfg, "time_bins", 0) or 0)

    # ------------------------------------------------------------------- fit
    def fit(self, nominal_raw: Dict[str, np.ndarray]) -> "SignalScorer":
        k = int(self.cfg.knn_k)
        self.time_bins = int(getattr(self.cfg, "time_bins", 0) or 0)
        self.vis_scorer = DensityScorer(self.cfg.density, k, self.device)
        self.vis_scorer.fit(nominal_raw["vis_feat"])
        self.state_scorer = DensityScorer(self.cfg.density, k, self.device)
        self.state_scorer.fit(nominal_raw["state_feat"], nominal_raw["t_frac"])
        # J phase bins -> the bank is restricted to +-half a bin around the query phase
        self.state_scorer.time_window = (
            max(0.5 / self.time_bins, 1e-3)
            if self.time_bins > 0
            else float(self.cfg.time_window)
        )
        # the multimodal monitor sees the two density scores as extra evidence,
        # so they must be computed before its mean/std are fitted
        density = self._density_scores(nominal_raw)
        feats = self._mm_features(nominal_raw, density)
        self.mm_mean = feats.mean(axis=0)
        self.mm_std = feats.std(axis=0) + 1e-4
        return self

    def _density_scores(self, raw: Dict[str, np.ndarray]):
        vis = self.vis_scorer.score_many(raw["vis_feat"])
        t_frac = np.asarray(raw["t_frac"], np.float32)
        if self.time_bins > 0:  # quantise the phase to the centre of its bin
            bins = np.minimum(np.floor(t_frac * self.time_bins), self.time_bins - 1)
            t_frac = (bins + 0.5) / float(self.time_bins)
        st = self.state_scorer.score_many(raw["state_feat"], t_frac)
        return vis.astype(np.float32), st.astype(np.float32)

    def _mm_features(self, raw: Dict[str, np.ndarray], density=None) -> np.ndarray:
        """Per-step feature vector of the multimodal anomaly monitor."""
        cols = [
            np.asarray(raw["act_std"], dtype=np.float32),
            np.asarray(raw["temporal_diff"], dtype=np.float32),
            np.asarray(raw["act_norm"], dtype=np.float32),
            np.asarray(raw["nn_dist_mean"], dtype=np.float32),
        ]
        feats = np.stack(cols, axis=1)
        if density is not None:  # append the two density signals as evidence
            vis, st = density
            feats = np.concatenate([feats, vis[:, None], st[:, None]], axis=1)
        return feats.astype(np.float32)

    # ----------------------------------------------------------------- score
    def score_episode(self, raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if self.mm_mean is None:
            raise RuntimeError("SignalScorer.fit must be called first")
        vis, st = self._density_scores(raw)
        feats = self._mm_features(raw, (vis, st))
        z = (feats - self.mm_mean) / self.mm_std
        mm = (z * z).mean(axis=1)
        return {
            "action_disagreement": np.asarray(raw["act_std"], dtype=np.float32),
            "temporal_inconsistency": np.asarray(
                raw["temporal_diff"], dtype=np.float32
            ),
            "obs_density": vis,
            "time_state_density": st,
            "multimodal_anomaly": mm.astype(np.float32),
        }


def save_raw(path, raw: Dict[str, np.ndarray], meta: Optional[dict] = None) -> None:
    """Persist an episode's raw descriptors (npz, one array per key)."""
    import json

    payload = {k: np.asarray(v) for k, v in raw.items()}
    payload["meta_json"] = np.array(json.dumps(meta or {}))
    np.savez_compressed(path, **payload)


def load_raw(path) -> Dict[str, np.ndarray]:
    import json

    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files if k != "meta_json"}
        if "meta_json" in data.files:
            out["meta"] = json.loads(str(data["meta_json"]))
    return out

