"""Probe script: verify in this machine

1. where the LIBERO demonstration datasets actually live,
2. what a demo hdf5 contains (keys / shapes),
3. whether OffScreenRenderEnv can be created, reset, seeded from a demo state,
   stepped and rendered,
4. which cameras / object joints exist (needed by the perturbation protocol),
5. whether any pretrained weights are available offline (informational).

This script only reads and writes inside
<repo>/project-failure-detection/results/probe.
Usage:
    python scripts/probe_env.py
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
OUT_DIR = PROJECT_DIR / "results" / "probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]


def find_dataset_dirs():
    """Return candidate directories that may contain <suite>/<task>_demo.hdf5."""
    candidates = []
    env_dir = os.environ.get("LIBERO_DATASET_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    try:
        from libero.libero import get_libero_path

        candidates.append(Path(get_libero_path("datasets")))
    except Exception as exc:  # pragma: no cover - informational
        print(f"[warn] get_libero_path failed: {exc}")
    candidates += [REPO_DIR / "datasets", REPO_DIR / "libero" / "datasets"]
    seen, uniq = set(), []
    for c in candidates:
        c = Path(os.path.abspath(c))
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def report_datasets():
    print("\n=== dataset locations ===")
    report = {}
    for cand in find_dataset_dirs():
        files = sorted(cand.glob("*/*_demo.hdf5"))
        nested = sorted(cand.glob("*/*/*_demo.hdf5"))
        report[str(cand)] = {
            "exists": cand.exists(),
            "flat_demos": len(files),
            "nested_demos": len(nested),
        }
        print(
            f"{cand}\n    exists={cand.exists()} flat={len(files)} nested={len(nested)}"
        )
        if files:
            print(f"    e.g. {files[0].name}")
    (OUT_DIR / "dataset_locations.json").write_text(json.dumps(report, indent=2))
    return report


def probe_demo_hdf5():
    print("\n=== demo hdf5 structure ===")
    import h5py

    demo_path = None
    for cand in find_dataset_dirs():
        matches = sorted(cand.glob("libero_spatial/*_demo.hdf5")) + sorted(
            cand.glob("libero_spatial/*/*_demo.hdf5")
        )
        if matches:
            demo_path = matches[0]
            break
    if demo_path is None:
        print("[error] no libero_spatial demo found")
        return None

    info = {"path": str(demo_path)}
    with h5py.File(demo_path, "r") as f:
        info["attrs"] = {
            k: (str(v)[:120] if not isinstance(v, np.ndarray) else list(v.shape))
            for k, v in f.attrs.items()
        }
        info["data_keys"] = list(f["data"].keys())
        info["n_demos"] = len(f["data"].keys())
        demo0 = f["data"]["demo_0"]
        info["demo0_keys"] = list(demo0.keys())
        info["shapes"] = {}
        for key in ["actions", "states", "rewards", "dones"]:
            if key in demo0:
                info["shapes"][key] = list(demo0[key].shape)
        if "obs" in demo0:
            info["shapes"]["obs"] = {
                k: list(demo0["obs"][k].shape) for k in demo0["obs"].keys()
            }
        info["problem_info"] = (
            json.loads(demo0.attrs["problem_info"])
            if "problem_info" in demo0.attrs
            else None
        )
    print(json.dumps(info["shapes"], indent=2)[:2000])
    print(f"n_demos={info['n_demos']} keys={info['demo0_keys']}")
    (OUT_DIR / "demo_structure.json").write_text(json.dumps(info, indent=2, default=str))
    return demo_path


def probe_env(demo_path):
    print("\n=== OffScreenRenderEnv ===")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=128,
        camera_widths=128,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        control_freq=20,
        ignore_done=True,
    )
    env.seed(0)
    obs = env.reset()

    info = {
        "bddl_file": bddl_file,
        "task_name": task.name,
        "task_language": task.language,
        "obs_keys": sorted(obs.keys()),
        "obs_shapes": {
            k: list(np.asarray(v).shape)
            for k, v in obs.items()
            if isinstance(v, np.ndarray)
        },
        "cameras": [env.sim.model.camera_id2name(i) for i in range(env.sim.model.ncam)],
        "joint_names": list(env.sim.model.joint_names),
        "obj_of_interest": list(getattr(env, "obj_of_interest", []) or []),
        # NOTE: ControlEnv does not forward attributes, the raw robosuite env is
        # reachable via `env.env`.
        "action_dim": int(env.env.action_dim),
        "action_low": np.asarray(env.env.action_spec[0]).tolist(),
        "action_high": np.asarray(env.env.action_spec[1]).tolist(),
        "control_timestep": float(env.env.control_timestep),
    }
    print(f"cameras: {info['cameras']}")
    print(f"action_dim: {info['action_dim']}  n_joints: {len(info['joint_names'])}")
    print(f"obs keys: {info['obs_keys']}")

    # seed the simulator from the first state of the demonstration, then replay a
    # few recorded actions so we know replay-style rollouts are possible.
    import h5py
    from PIL import Image

    with h5py.File(demo_path, "r") as f:
        states = f["data"]["demo_0"]["states"][()]
        actions = f["data"]["demo_0"]["actions"][()]
    env.set_init_state(states[0])
    info["state_dim"] = int(states.shape[1])
    info["demo_len"] = int(actions.shape[0])

    rewards = []
    for t in range(min(5, len(actions))):
        obs, reward, done, _ = env.step(actions[t])
        rewards.append(float(reward))
        if t == 0:
            Image.fromarray(obs["agentview_image"][::-1]).save(
                OUT_DIR / "agentview_t0.png"
            )
    Image.fromarray(obs["agentview_image"][::-1]).save(OUT_DIR / "agentview_t4.png")
    Image.fromarray(obs["robot0_eye_in_hand_image"][::-1]).save(
        OUT_DIR / "eye_in_hand_t4.png"
    )
    info["replay_rewards"] = rewards
    info["check_success"] = bool(env.check_success())
    print(f"replay rewards: {rewards}  success_now={info['check_success']}")

    # object pose read-out / write-back (needed by the layout-shift protocol)
    obj_qpos = {}
    for name in env.sim.model.joint_names:
        addr = env.sim.model.get_joint_qpos_addr(name)
        if isinstance(addr, tuple):
            continue
        obj_qpos[name] = np.asarray(env.sim.data.qpos[addr : addr + 7]).tolist()
    info["joint_qpos_sample"] = dict(list(obj_qpos.items())[:6])
    env.close()
    (OUT_DIR / "env_probe.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"[ok] wrote probe artifacts to {OUT_DIR}")


def probe_offline_weights():
    print("\n=== offline weights (informational) ===")
    torch_hub = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")) / "hub/checkpoints"
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hf_hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    for p in [torch_hub, hf_hub, REPO_DIR / "bert", REPO_DIR / "clip"]:
        if p.exists():
            entries = sorted(x.name for x in p.glob("*"))[:12]
            print(f"{p}: {entries}")
        else:
            print(f"{p}: (missing)")


def main():
    print(f"python={sys.version.split()[0]}")
    import torch

    print(
        f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"n={torch.cuda.device_count()}"
    )
    report_datasets()
    demo_path = probe_demo_hdf5()
    if demo_path is not None:
        probe_env(demo_path)
    probe_offline_weights()


if __name__ == "__main__":
    main()
