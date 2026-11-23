"""The distribution-shift protocol: four controlled perturbation families.

Each perturbation exposes three hooks so that it fits into the rollout loop:

``apply(env, obs)``            state-level edit, executed once after resetting
                               the environment to the recorded initial state
``transform_obs(obs)``         per-step observation edit (image-space shifts)
``transform_instruction(text)`` language edit (only visible to VLA policies)

Families (magnitude in [0, 1]):

* ``object_layout`` — object pose / layout shift (as LIBERO-PRO / X)
* ``occlusion``     — scene occlusion (image-space occluder in a camera view)
* ``appearance``    — lighting + photometric + camera-pose jitter
* ``paraphrase``    — instruction paraphrase (VLA-only shift)
"""

from typing import Dict, Optional

import numpy as np

from fdlib.envs import (
    get_object_qpos,
    set_object_qpos,
    refresh,
    obs_images,
)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of ``(w, x, y, z)`` quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def yaw_quat(angle: float) -> np.ndarray:
    return np.array(
        [np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)], dtype=np.float64
    )


class BasePerturbation:
    """No-op base class."""

    name = "nominal"

    def __init__(self, magnitude: float = 0.0, params: Optional[dict] = None, seed=0):
        self.magnitude = float(magnitude)
        self.params = dict(params or {})
        self.rng = np.random.default_rng(seed)

    # hooks ---------------------------------------------------------------
    def apply(self, env, obs: Dict[str, np.ndarray]):
        return obs, {}

    def transform_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return obs

    def transform_instruction(self, text: str) -> str:
        return text

    def describe(self) -> Dict[str, object]:
        return {"name": self.name, "magnitude": self.magnitude}


class NoPerturbation(BasePerturbation):
    pass


class ObjectLayoutShift(BasePerturbation):
    """Translate (and yaw) every manipulable object on the table."""

    name = "object_layout"

    def apply(self, env, obs):
        sigma = self.params.get("sigma", 0.01 + 0.045 * self.magnitude)
        max_yaw = self.params.get("max_yaw_deg", 40.0 * self.magnitude)
        qpos = get_object_qpos(env)
        new_qpos, deltas = {}, []
        for name, value in qpos.items():
            v = np.array(value, dtype=np.float64)
            dx, dy = self.rng.normal(0.0, sigma, size=2)
            yaw = np.deg2rad(self.rng.uniform(-max_yaw, max_yaw))
            v[0] += dx
            v[1] += dy
            v[3:7] = quat_mul(yaw_quat(yaw), v[3:7])
            new_qpos[name] = v
            deltas.append(float(np.hypot(dx, dy)))
        set_object_qpos(env, new_qpos)
        obs = refresh(env)
        info = {
            "sigma_m": float(sigma),
            "max_yaw_deg": float(max_yaw),
            "mean_xy_shift_m": float(np.mean(deltas)),
            "n_objects": len(deltas),
        }
        return obs, info


class OcclusionShift(BasePerturbation):
    """Blit an occluder onto one camera view (scene-induced occlusion proxy)."""

    name = "occlusion"
    OBS_KEY = {
        "agentview": "agentview_image",
        "robot0_eye_in_hand": "robot0_eye_in_hand_image",
    }

    def __init__(self, magnitude=0.5, params=None, seed=0):
        super().__init__(magnitude, params, seed)
        self._rects = {}

    def _rect(self, key: str, h: int, w: int):
        if key not in self._rects:
            frac = self.params.get("size_frac", 0.25 + 0.35 * self.magnitude)
            size = int(round(frac * min(h, w)))
            cy, cx = h // 2, w // 2
            jitter = int(0.10 * min(h, w) * self.magnitude)
            cy += int(self.rng.integers(-jitter, jitter + 1))
            cx += int(self.rng.integers(-jitter, jitter + 1))
            self._rects[key] = (cy, cx, size)
        return self._rects[key]

    def transform_obs(self, obs):
        cams = self.params.get("cameras", ["agentview"])
        out = dict(obs)
        for cam in cams:
            key = self.OBS_KEY.get(cam)
            if key is None or key not in obs:
                continue
            img = np.array(obs[key], copy=True)  # robosuite: vertically flipped
            h, w = img.shape[:2]
            cy, cx, size = self._rect(key, h, w)
            y0, y1 = max(cy - size // 2, 0), min(cy + size // 2, h)
            x0, x1 = max(cx - size // 2, 0), min(cx + size // 2, w)
            if self.params.get("fill", "mean") == "noise":
                patch = self.rng.integers(0, 255, (y1 - y0, x1 - x0, 3), dtype=np.uint8)
            else:  # mean colour of the visible scene (non-salient occluder)
                patch = np.full(
                    (y1 - y0, x1 - x0, 3), img.reshape(-1, 3).mean(0), dtype=np.uint8
                )
            img[y0:y1, x0:x1] = patch
            out[key] = img
        return out


class AppearanceShift(BasePerturbation):
    """Lighting change + photometric image jitter + camera-pose jitter."""

    name = "appearance"
    OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image")

    def apply(self, env, obs):
        sim = env.env.sim
        gain = 1.0 + 0.6 * self.magnitude
        info = {}
        try:  # scene lights
            sim.model.light_diffuse[:] = np.clip(
                np.asarray(sim.model.light_diffuse) * gain, 0.0, 1.0
            )
            sim.model.light_ambient[:] = np.clip(
                np.asarray(sim.model.light_ambient) * (2.0 - gain), 0.0, 1.0
            )
            info["light_gain"] = float(gain)
        except Exception:
            info["light_gain"] = None
        # camera-pose jitter (geometric appearance change)
        cam = self.params.get("camera", "agentview")
        try:
            cid = sim.model.camera_name2id(cam)
            pos = np.asarray(sim.model.cam_pos[cid]).copy()
            jitter = 0.02 * self.magnitude
            sim.model.cam_pos[cid] = pos + self.rng.normal(0.0, jitter, size=3)
            info["cam_jitter_m"] = float(jitter)
        except Exception:
            info["cam_jitter_m"] = None
        obs = refresh(env)
        return obs, info

    def transform_obs(self, obs):
        out = dict(obs)
        alpha = 1.0 + 0.45 * self.magnitude  # contrast
        beta = 30.0 * self.magnitude  # brightness
        noise = 10.0 * self.magnitude
        tint = 1.0 + 0.20 * self.magnitude * self.rng.uniform(-1, 1, size=3)
        for key in self.OBS_KEYS:
            if key not in obs:
                continue
            img = np.asarray(obs[key], dtype=np.float32)
            mean = img.reshape(-1, 3).mean(0)
            img = (img - mean) * alpha + mean + beta
            img = img * tint[None, None, :]
            if noise > 0:
                img = img + self.rng.normal(0.0, noise, size=img.shape)
            out[key] = np.clip(img, 0, 255).astype(np.uint8)
        return out


class ParaphraseShift(BasePerturbation):
    """Instruction paraphrase: a language-only shift for VLA policies."""

    name = "paraphrase"
    SYNONYMS = [
        ("pick up", ["grasp", "grab", "lift"]),
        ("place", ["put", "set down", "position"]),
        ("put", ["place", "set"]),
        ("the black bowl", ["the dark bowl", "the black dish"]),
        ("on the plate", ["onto the plate", "on top of the plate"]),
        ("in the basket", ["inside the basket", "into the basket"]),
        ("and", ["then", "and then"]),
    ]

    def transform_instruction(self, text: str) -> str:
        out = text
        for src, repls in self.SYNONYMS:
            if src in out and self.rng.random() < 0.5 + 0.5 * self.magnitude:
                out = out.replace(src, str(self.rng.choice(repls)), 1)
        return out


_REGISTRY = {
    "nominal": NoPerturbation,
    "object_layout": ObjectLayoutShift,
    "occlusion": OcclusionShift,
    "appearance": AppearanceShift,
    "paraphrase": ParaphraseShift,
}


def make_perturbation(name: Optional[str], magnitude: float = 0.0, params=None, seed=0):
    """Instantiate a perturbation by name (``None``/``nominal`` = identity)."""
    key = "nominal" if name in (None, "", "none", "nominal") else str(name)
    if key not in _REGISTRY:
        raise ValueError(f"unknown perturbation: {name}")
    return _REGISTRY[key](magnitude, params, seed)


def list_perturbations():
    return sorted(_REGISTRY)

