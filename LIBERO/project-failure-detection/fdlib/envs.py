"""LIBERO environment construction and observation helpers.

Notes on the LIBERO API (verified on this machine):

* ``libero.libero.envs.OffScreenRenderEnv`` is a thin wrapper whose attributes
  are **not** forwarded; the underlying ``BDDLBaseDomain`` is ``env.env`` and
  the mujoco binding is ``env.sim`` (a property).
* ``env.set_init_state(flat_state)`` restores a full MuJoCo state, so replaying
  the first state of a demonstration makes rollouts deterministic.
* object poses are directly observable (``<obj>_pos`` / ``<obj>_quat``), which
  we use for progress-based failure-onset labels.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from fdlib.config import EnvConfig

#: observation keys used to build the policy proprio descriptor
OBS_PROPRIO_KEYS = (
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "robot0_joint_pos",
)


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert a (x, y, z, w) quaternion to an axis-angle vector.

    Uses robosuite's implementation when available (identical convention to the
    demonstrations' ``ee_ori`` field) and falls back to a local implementation.
    """
    quat = np.asarray(quat, dtype=np.float64)
    try:
        from robosuite.utils.transform_utils import quat2axisangle as _q2a

        return np.asarray(_q2a(quat), dtype=np.float32)
    except Exception:  # pragma: no cover - fallback
        w = float(np.clip(quat[3], -1.0, 1.0))
        den = np.sqrt(max(1.0 - w * w, 0.0))
        if den < 1e-8:
            return np.zeros(3, dtype=np.float32)
        angle = 2.0 * np.arccos(w)
        axis = quat[:3] / den
        return (axis * angle).astype(np.float32)


def make_env(task, cfg: EnvConfig, seed: int = 0):
    """Create an ``OffScreenRenderEnv`` for a ``benchmark.Task``."""
    from libero.libero.envs import OffScreenRenderEnv

    from fdlib.paths import bddl_file_path

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file_path(task)),
        camera_heights=cfg.camera_height,
        camera_widths=cfg.camera_width,
        camera_names=list(cfg.camera_names),
        control_freq=cfg.control_freq,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        use_object_obs=True,
        ignore_done=True,
        hard_reset=False,
    )
    env.seed(seed)
    env.reset()
    return env


def set_init_state(env, flat_state: np.ndarray) -> Dict[str, np.ndarray]:
    """Restore a MuJoCo state and return the resulting observation."""
    state = np.asarray(flat_state, dtype=np.float64).ravel()
    return env.set_init_state(state)


def task_init_states(suite, task_id):
    """Load bundled LIBERO initial states with both old and new PyTorch defaults."""
    import os
    import torch
    from libero.libero import get_libero_path

    task = suite.get_task(task_id)
    path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    # These are the trusted initial-state assets shipped with this checkout, not
    # downloaded model weights. New torch defaults reject their numpy payloads.
    try:
        return np.asarray(torch.load(path, weights_only=False))
    except TypeError:  # torch 1.x has no weights_only keyword
        return np.asarray(torch.load(path))


def get_sim_state(env) -> np.ndarray:
    """Current flattened MuJoCo state (matches the demos' ``states``)."""
    return np.asarray(env.get_sim_state(), dtype=np.float32)


def refresh(env) -> Dict[str, np.ndarray]:
    """Re-run forward kinematics and refresh observations after a state edit."""
    env.env.sim.forward()
    env.env._post_process()
    env.env._update_observables(force=True)
    return env.env._get_observations()


def obs_proprio(obs: Dict[str, np.ndarray]) -> np.ndarray:
    """Compact proprio descriptor (15-d): ee pos, ee axis-angle, gripper, joints."""
    ee_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).ravel()
    ee_ori = quat2axisangle(obs["robot0_eef_quat"])
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).ravel()
    joints = np.asarray(obs["robot0_joint_pos"], dtype=np.float32).ravel()
    return np.concatenate([ee_pos, ee_ori, grip, joints]).astype(np.float32)


def obs_images(
    obs: Dict[str, np.ndarray], keys=("agentview_image", "robot0_eye_in_hand_image")
) -> np.ndarray:
    """Stack camera images to ``(n_cam, H, W, 3)`` uint8 in upright orientation."""
    imgs = [np.asarray(obs[k])[::-1] for k in keys if k in obs]
    if not imgs:
        raise KeyError(f"none of {keys} present in observation")
    return np.stack(imgs, axis=0).astype(np.uint8)


def object_positions(obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """All ``<obj>_pos`` entries of an observation (excluding the robot)."""
    return {
        k: np.asarray(obs[k], dtype=np.float32).ravel()
        for k in obs
        if k.endswith("_pos") and not k.startswith("robot0")
    }


def object_displacement(
    obs: Dict[str, np.ndarray], initial: Dict[str, np.ndarray]
) -> float:
    """Sum of object displacements (m) w.r.t. ``initial`` — a task-progress proxy."""
    total = 0.0
    for key, pos in object_positions(obs).items():
        if key in initial:
            total += float(np.linalg.norm(pos - initial[key]))
    return total


def free_joint_qpos_addresses(env) -> List[Tuple[str, object]]:
    """``(joint_name, qpos_address)`` for every free joint (objects, not robot)."""
    sim = env.env.sim
    return [
        (name, sim.model.get_joint_qpos_addr(name))
        for name in sim.model.joint_names
        if name.endswith("_joint0")
    ]


def get_object_qpos(env) -> Dict[str, np.ndarray]:
    """Current ``(x, y, z, qw, qx, qy, qz)`` of every free-joint object."""
    sim = env.env.sim
    qpos = np.asarray(sim.data.qpos)
    out = {}
    for name, addr in free_joint_qpos_addresses(env):
        lo = addr[0] if isinstance(addr, (tuple, list)) else addr
        out[name] = np.asarray(qpos[lo : lo + 7], dtype=np.float32)
    return out


def set_object_qpos(env, qpos_by_name: Dict[str, np.ndarray]) -> None:
    """Write back object poses (used by the layout-shift perturbation)."""
    sim = env.env.sim
    for name, value in qpos_by_name.items():
        addr = sim.model.get_joint_qpos_addr(name)
        lo = addr[0] if isinstance(addr, (tuple, list)) else addr
        sim.data.qpos[lo : lo + 7] = np.asarray(value, dtype=np.float64)
    sim.forward()


def object_velocity_norm(env) -> float:
    """Mean object linear speed — a motion proxy used by onset labelling."""
    sim = env.env.sim
    qvel = np.asarray(sim.data.qvel)
    speeds = []
    for name, _ in free_joint_qpos_addresses(env):
        addr = sim.model.get_joint_qvel_addr(name)
        lo = addr[0] if isinstance(addr, (tuple, list)) else addr
        speeds.append(float(np.linalg.norm(qvel[lo : lo + 3])))
    return float(np.mean(speeds)) if speeds else 0.0
