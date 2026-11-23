"""Audit the physical outcome of the two visually distinct presentation failures."""
import json
from pathlib import Path

import numpy as np

from paper.render_presentation_demos import FPS, WORKSPACE, load_recording
from fdlib.paper.experiment import prepare_libero_paths


def audit(shift, out):
    from libero.libero import benchmark
    from fdlib.config import EnvConfig
    from fdlib.envs import (make_env, task_init_states, set_init_state, obs_proprio,
                           object_positions, object_displacement)
    from fdlib.perturbations import make_perturbation

    record = load_recording(WORKSPACE / "result/paper_baselines_20261116",
                            "libero_spatial", 6, 9, shift)
    meta = record["meta"]
    suite = benchmark.get_benchmark_dict()[meta["suite"]]()
    task = suite.get_task(meta["task_id"])
    states = task_init_states(suite, meta["task_id"])
    cfg = EnvConfig(camera_height=256, camera_width=256, control_freq=FPS,
                    max_steps=record["protocol"]["max_steps"],
                    settle_steps=record["protocol"]["settle_steps"])
    env = make_env(task, cfg, seed=0)
    try:
        assert not record["appearance_history"]
        env.seed(meta["episode_seed"])
        env.reset()
        obs = set_init_state(env, states[meta["init_id"]])
        gripper = env.env.robots[0].gripper
        substeps = int(env.env.control_timestep / env.env.model_timestep)
        if record["previous_actions"] is not None:
            for _ in range(cfg.settle_steps * substeps):
                gripper.format_action(np.array([-1.0]))
            for previous in record["previous_actions"]:
                for _ in range(substeps):
                    gripper.format_action(previous[-1:])
        for _ in range(cfg.settle_steps):
            obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        pert = make_perturbation(shift, meta["magnitude"], None, record["pert_seed"])
        obs, _ = pert.apply(env, obs)
        initial_objects = object_positions(obs)
        bowl = env.env.object_states_dict["akita_black_bowl_1"]
        plate = env.env.object_states_dict["plate_1"]
        initial_bowl = bowl.get_geom_state()["pos"].copy()
        rows = []
        max_state_error = max_progress_error = 0.0
        for step, action in enumerate(record["actions"]):
            shifted = pert.transform_obs(obs)
            error = float(np.max(np.abs(obs_proprio(shifted) - record["state_feat"][step, :-1])))
            max_state_error = max(max_state_error, error)
            assert error < 1e-5, (step, "state mismatch", error)
            obs, _, _, _ = env.step(action)
            error = abs(object_displacement(obs, initial_objects) - float(record["progress"][step]))
            max_progress_error = max(max_progress_error, error)
            assert error < 1e-5, (step, "object motion mismatch", error)
            b = bowl.get_geom_state()["pos"].copy()
            p = plate.get_geom_state()["pos"].copy()
            rows.append({
                "step": step, "time_s": (step + 1) / FPS,
                "bowl_xyz": b.tolist(), "plate_xyz": p.tolist(),
                "horizontal_distance_m": float(np.linalg.norm(b[:2] - p[:2])),
                "bowl_above_plate": bool(b[2] >= p[2]),
                "bowl_plate_contact": bool(plate.check_contact(bowl)),
                "grasped": bool(env.env._check_grasp(gripper, env.env.get_object("akita_black_bowl_1"))),
                "bowl_height_above_initial_m": float(b[2] - initial_bowl[2]),
                "success": bool(env.check_success()),
            })
        assert not any(r["success"] for r in rows)
        result = {
            "shift": shift, "source_episode": str(record["source"]),
            "initial_bowl_xyz": initial_bowl.tolist(),
            "max_state_error": max_state_error, "max_progress_error": max_progress_error,
            "success_steps": [r["step"] for r in rows if r["success"]],
            "contact_steps_count": sum(r["bowl_plate_contact"] for r in rows),
            "grasped_steps_count": sum(r["grasped"] for r in rows),
            "max_bowl_height_above_initial_m": max(r["bowl_height_above_initial_m"] for r in rows),
            "minimum_horizontal_distance_m": min(r["horizontal_distance_m"] for r in rows),
            "final": rows[-1], "steps": rows,
        }
        (out / f"{shift}_success_audit.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "steps"}, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    output = WORKSPACE / "result/presentation_demos/four_shift_failures/diagnostics"
    prepare_libero_paths(output)
    for condition in ("object_layout", "occlusion"):
        audit(condition, output)
