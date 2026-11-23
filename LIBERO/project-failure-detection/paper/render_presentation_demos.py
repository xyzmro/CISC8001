"""Render verified, recorded trajectories as clean presentation videos.

No policy inference or detector refitting is performed. Every replay step is
checked against the saved proprioception and object-displacement trace. Scores,
thresholds and alarms come from the completed study, with their original timing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent.parent
sys.path[:0] = [str(PROJECT), str(PROJECT.parent)]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("NUMBA_CACHE_DIR", str(WORKSPACE / ".cache/numba"))
os.environ.setdefault("MPLCONFIGDIR", str(WORKSPACE / ".cache/matplotlib"))
os.environ.setdefault("TORCH_HOME", str(WORKSPACE / ".cache/torch"))

SIGNAL = "obs_density"
FPS = 20
WIDTH, HEIGHT = 1280, 720
BG, FG, MUTED = "#101b2b", "#f3f6fb", "#a9b8ca"
TEAL, RED, YELLOW = "#45d7bb", "#ff7878", "#ffd47a"
TITLES = {"nominal": "Nominal execution", "object_layout": "Object-layout shift",
          "occlusion": "Visual occlusion", "appearance": "Appearance shift",
          "paraphrase": "Instruction paraphrase"}
DEMO_SETS = {
    "pair": [(0, 12, "nominal", "01_nominal_success.mp4"),
             (0, 12, "object_layout", "02_layout_failure_alarm.mp4")],
    "four-shifts": [(6, 9, "object_layout", "01_layout_failure.mp4"),
                    (6, 9, "occlusion", "02_occlusion_failure.mp4"),
                    (6, 9, "appearance", "03_appearance_failure.mp4"),
                    (6, 9, "paraphrase", "04_paraphrase_failure.mp4")],
    "success-reference": [(6, 9, "nominal", "00_nominal_success.mp4")],
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_recording(root, suite, task_id, init_id, shift):
    directory = root / "episodes/paper_baselines/smolvla" / suite / "seed0"
    manifest = json.loads((directory / "manifest.json").read_text())
    stem = root / "analysis/paper_baselines" / f"smolvla__{suite}__seed0"
    report = json.loads(stem.with_suffix(".json").read_text())
    index, row = next((i, e) for i, e in enumerate(manifest["episodes"])
                      if e["task_id"] == task_id and e["init_id"] == init_id
                      and e["shift"] == shift and e["split"] == "eval")
    analysed = report["episodes"][index]
    for key in ("task_id", "init_id", "shift", "success", "length"):
        assert row[key] == analysed[key], (key, "episode order mismatch")
    source = directory / row["npz"]
    with np.load(source, allow_pickle=False) as z:
        data = {key: z[key].copy() for key in ("actions", "state_feat", "vis_feat", "progress")}
        meta = json.loads(z["meta_json"].item())
    previous_source, previous_actions = None, None
    if index and manifest["episodes"][index - 1]["task_id"] == task_id:
        previous_source = directory / manifest["episodes"][index - 1]["npz"]
        with np.load(previous_source, allow_pickle=False) as z:
            previous_actions = z["actions"].copy()
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
        lengths = z[f"lens__{SIGNAL}"]
        offset = int(lengths[:index].sum())
        score = z[f"flat__{SIGNAL}"][offset:offset + lengths[index]].astype(np.float64)
    assert len(score) == len(data["actions"]) == row["length"]
    threshold = report["thresholds"][SIGNAL]["episode"]
    window = report["alarm_window"]
    smooth = np.full(len(score), np.nan)
    smooth[window - 1:] = np.convolve(score, np.ones(window) / window, mode="valid")
    hits = np.flatnonzero(smooth > threshold)
    alarm = int(hits[0]) if hits.size else None
    assert alarm == report["alarms"][SIGNAL][index], "alarm alignment mismatch"
    task = next(c for c in manifest["cells"] if c["task_id"] == task_id)
    pert_seed = (row["seed"] * 100 + init_id if shift == "nominal" else
                 row["seed"] * 1000 + 500 + task["initial_state_groups"]["eval"].index(init_id))
    appearance_history = [
        {"source": str(directory / e["npz"]), "magnitude": e["magnitude"],
         "seed": e["seed"] * 1000 + 500 + task["initial_state_groups"]["eval"].index(e["init_id"])}
        for e in manifest["episodes"][:index]
        if shift == "appearance" and e["task_id"] == task_id and e["shift"] == "appearance"
    ]
    return dict(data, source=source, meta=meta, row=row, protocol=manifest["protocol"],
                smooth=smooth, threshold=threshold, alarm=alarm, pert_seed=pert_seed,
                appearance_history=appearance_history,
                previous_source=previous_source, previous_actions=previous_actions,
                report_source=stem.with_suffix(".json"), score_source=stem.with_suffix(".npz"))


class VideoLayout:
    def __init__(self, record):
        from PIL import ImageFont
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.r = record
        self.n = len(record["actions"])
        fonts = Path("/usr/share/fonts/truetype/liberation")
        self.fonts = {s: ImageFont.truetype(str(fonts / "LiberationSans-Regular.ttf"), s)
                      for s in (18, 20, 22, 24, 32, 36)}
        self.bold = ImageFont.truetype(str(fonts / "LiberationSans-Bold.ttf"), 32)
        fig = Figure(figsize=(12.16, 1.72), dpi=100, facecolor=BG)
        self.canvas = FigureCanvasAgg(fig)
        self.ax = fig.add_axes([0.065, 0.28, 0.92, 0.66], facecolor=BG)
        ax = self.ax
        ax.set_xlim(0, 15)
        self.ymax = record.get("plot_ymax", 1.5)
        ax.set_ylim(0, self.ymax)
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.set_yticks(np.arange(0, self.ymax + 0.01, 0.5))
        ax.tick_params(colors=MUTED, labelsize=11, length=0)
        ax.set_xlabel("Time (s)", color=FG, fontsize=12, labelpad=3)
        ax.set_ylabel("Score / threshold", color=FG, fontsize=11, labelpad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", color=MUTED, alpha=0.18, linewidth=0.6)
        ax.axhline(1, color=YELLOW, linestyle="--", linewidth=1.5)
        ax.text(14.9, self.ymax - 0.05, "Dashed line: threshold = 1.0", color=YELLOW,
                ha="right", va="top", fontsize=11)
        self.line, = ax.plot([], [], color=TEAL, linewidth=2.6)
        self.point, = ax.plot([], [], "o", color=TEAL, markersize=5)
        self.marker = ax.axvline(0, color=RED, linewidth=1.2, visible=False)
        self.note = ax.text(0, self.ymax * 0.9, "", color=RED, fontsize=11)

    def frame(self, cameras, step, finished=False):
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (WIDTH, HEIGHT), BG)
        d = ImageDraw.Draw(im)

        def text(x, y, value, size=22, color=FG, font=None):
            f = font or self.fonts[size]
            bbox = d.textbbox((x, y), value, font=f)
            if bbox[2] > WIDTH - 20 or bbox[3] > HEIGHT:
                raise ValueError(f"caption outside video: {value}")
            d.text((x, y), value, font=f, fill=color)

        shift = self.r["meta"]["shift"]
        text(32, 20, TITLES[shift], font=self.bold)
        original = self.r["original_instruction"]
        if shift == "paraphrase":
            text(32, 62, "Original: " + original, 20, MUTED)
            text(32, 88, "Rephrased: " + self.r["meta"]["instruction"], 20)
            camera_y, camera_size = 148, 368
        else:
            text(32, 65, "Task: " + original, 22, MUTED)
            camera_y, camera_size = 124, 392
        for x, camera, label in zip((32, 456), cameras, ("Scene camera", "Wrist camera")):
            text(x, camera_y - 26, label, 18, MUTED)
            tile = Image.fromarray(camera).resize((camera_size, camera_size), Image.Resampling.LANCZOS)
            im.paste(tile, (x, camera_y))
        alarm = self.r["alarm"]
        triggered = alarm is not None and step >= alarm
        text(884, 124, "MONITOR", 18, MUTED)
        text(884, 157, "ALARM" if triggered else "No alarm", 36, RED if triggered else TEAL)
        text(884, 214, f"Time: {step / FPS:.2f} / {self.n / FPS:.2f} s", 24)
        text(884, 271, "SIGNAL", 18, MUTED)
        text(884, 302, "Observation density", 24)
        text(884, 338, "Recorded 5-step mean | alpha = 0.05", 18, MUTED)
        text(884, 386, "EXECUTION", 18, MUTED)
        outcome = ("SUCCESS" if self.r["row"]["success"] else "TIMEOUT / FAILURE") if finished else "In progress"
        text(884, 419, outcome, 24, (TEAL if self.r["row"]["success"] else RED) if finished else FG)
        if triggered:
            text(884, 468, f"First alarm: {alarm / FPS:.2f} s", 22, RED)
        k = min(step + 1, self.n)
        values = self.r["smooth"][:k] / self.r["threshold"]
        times = np.arange(k) / FPS
        self.line.set_data(times, values)
        valid = np.flatnonzero(np.isfinite(values))
        self.point.set_data(times[valid[-1:]], values[valid[-1:]])
        if triggered:
            self.marker.set_xdata([alarm / FPS, alarm / FPS])
            self.marker.set_visible(True)
            self.note.set_position((alarm / FPS + 0.15, self.ymax * 0.9))
            self.note.set_text(f"Alarm: {alarm / FPS:.2f} s")
        self.canvas.draw()
        plot = np.asarray(self.canvas.buffer_rgba())[:, :, :3]
        im.paste(Image.fromarray(plot), (32, 543))
        return np.asarray(im)


def render(record, output, encoder=None):
    from PIL import Image
    import imageio_ffmpeg
    from libero.libero import benchmark
    from fdlib.config import EnvConfig
    from fdlib.envs import make_env, task_init_states, set_init_state, obs_proprio, obs_images, object_positions, object_displacement
    from fdlib.perturbations import make_perturbation

    meta = record["meta"]
    suite = benchmark.get_benchmark_dict()[meta["suite"]]()
    task = suite.get_task(meta["task_id"])
    record["original_instruction"] = task.language
    states = task_init_states(suite, meta["task_id"])
    camera_size = record.get("camera_size", 512)
    cfg = EnvConfig(camera_height=camera_size, camera_width=camera_size, control_freq=FPS,
                    max_steps=record["protocol"]["max_steps"],
                    settle_steps=record["protocol"]["settle_steps"])
    env = make_env(task, cfg, seed=0)
    temporary = output.with_suffix(".pending.mp4")
    writer = None
    max_state_error = max_progress_error = 0.0
    observed_success_steps = []
    visual_checks = []
    final_goal_audit = None
    layout = VideoLayout(record)
    frame_count = 0
    try:
        # Restore prior model edits BEFORE the current reset. Repeated refreshes
        # after settling would also advance observable caches, unlike the
        # original collection order, and change the recorded progress proxy.
        for previous in record["appearance_history"]:
            prior = make_perturbation("appearance", previous["magnitude"], None, previous["seed"])
            prior.apply(env, {})
        env.seed(meta["episode_seed"])
        env.reset()
        obs = set_init_state(env, states[meta["init_id"]])
        # This robosuite version resets the physical state but retains the
        # gripper's command accumulator. Reconstruct it from the previous saved
        # actions, using the installed gripper's own update rule. Its preceding
        # opening-settle sequence saturates the command regardless of history.
        gripper = env.env.robots[0].gripper
        if record["previous_actions"] is not None:
            substeps = int(env.env.control_timestep / env.env.model_timestep)
            assert cfg.settle_steps * substeps * gripper.speed >= 2
            for _ in range(cfg.settle_steps * substeps):
                gripper.format_action(np.array([-1.0]))
            for previous_action in record["previous_actions"]:
                for _ in range(substeps):
                    gripper.format_action(previous_action[-1:])
        initial_gripper_command = gripper.current_action.copy().tolist()
        for _ in range(cfg.settle_steps):
            obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        perturbation = make_perturbation(meta["shift"], meta["magnitude"], None, record["pert_seed"])
        obs, pert_info = perturbation.apply(env, obs)
        assert perturbation.transform_instruction(task.language) == meta["instruction"], "instruction replay mismatch"
        for key, value in meta["perturbation"].items():
            if isinstance(value, (float, int)):
                assert np.isclose(value, pert_info[key], rtol=1e-6, atol=1e-8), (key, value, pert_info[key])
        initial_objects = object_positions(obs)
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
               "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "medium",
               "-crf", "18", "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "3.1",
               "-movflags", "+faststart", str(temporary)]
        writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for step, action in enumerate(record["actions"]):
            shifted = perturbation.transform_obs(obs)
            error = float(np.max(np.abs(obs_proprio(shifted) - record["state_feat"][step, :-1])))
            max_state_error = max(error, max_state_error)
            if error > 1e-5:
                raise RuntimeError(f"replay diverged at step {step}: state error {error}")
            if encoder is not None and step in (0, record["alarm"], record["row"]["onset_contact"], len(record["actions"]) - 1):
                feature = encoder.encode(obs_images(shifted)[None])[0]
                visual_error = float(np.max(np.abs(feature - record["vis_feat"][step])))
                visual_checks.append({"step": step, "max_abs_error": visual_error,
                                      "matches_recording_at_1e4": visual_error <= 1e-4})
                if visual_error > 1e-4:
                    # No camera frames were stored by the original collector.
                    # Re-rendered RGB is not claimed to be pixel-identical. Keep
                    # the discrepancy in the receipt; never replace the original
                    # measured scores with uncalibrated re-rendered scores.
                    print(f"{output.name}: re-rendered visual embedding differs at step {step}; original score trace retained", flush=True)
                print(f"{output.name}: visual check step {step}, max feature error={visual_error:.3g}", flush=True)
            frame = layout.frame(obs_images(shifted), step)
            if step == 0:
                Image.fromarray(frame).save(output.with_suffix(".jpg"), quality=94)
                for _ in range(FPS // 2):
                    writer.stdin.write(frame.tobytes())
                    frame_count += 1
            writer.stdin.write(frame.tobytes())
            frame_count += 1
            if step in (record["alarm"], record["row"]["onset_contact"]):
                Image.fromarray(frame).save(output.with_name(output.stem + f"_step{step}.jpg"), quality=94)
            obs, _, _, _ = env.step(action)
            progress = object_displacement(obs, initial_objects)
            progress_error = abs(progress - float(record["progress"][step]))
            max_progress_error = max(progress_error, max_progress_error)
            if progress_error > 1e-5:
                raise RuntimeError(f"replay object motion diverged at step {step}: {progress_error}")
            if env.check_success():
                observed_success_steps.append(step)
            if step % 50 == 0:
                print(f"{output.name}: {step + 1}/{len(record['actions'])} steps; max state error={max_state_error:.3g}", flush=True)
        expected = bool(record["row"]["success"])
        assert bool(observed_success_steps) == expected, "replayed outcome mismatch"
        if expected:
            assert observed_success_steps[0] == len(record["actions"]) - 1, "success timing mismatch"
        if record.get("audit_on_goal"):
            goals = env.env.parsed_problem["goal_state"]
            assert len(goals) == 1 and goals[0][0].lower() == "on"
            _, object_name, support_name = goals[0]
            obj = env.env.object_states_dict[object_name]
            support = env.env.object_states_dict[support_name]
            object_pos = obj.get_geom_state()["pos"].copy()
            support_pos = support.get_geom_state()["pos"].copy()
            final_goal_audit = {
                "goal": goals[0], "object_xyz": object_pos.tolist(),
                "support_xyz": support_pos.tolist(),
                "horizontal_center_distance_m": float(np.linalg.norm(object_pos[:2] - support_pos[:2])),
                "horizontal_center_distance_limit_m": 0.03,
                "object_above_support": bool(object_pos[2] >= support_pos[2]),
                "contact": bool(support.check_contact(obj)),
                "goal_satisfied": bool(support.check_ontop(obj)),
                "environment_success": bool(env.check_success()),
            }
            assert final_goal_audit["goal_satisfied"] == expected
            assert final_goal_audit["environment_success"] == expected
        final = layout.frame(obs_images(perturbation.transform_obs(obs)), len(record["actions"]), finished=True)
        Image.fromarray(final).save(output.with_name(output.stem + "_final.jpg"), quality=94)
        for _ in range(FPS * 2):
            writer.stdin.write(final.tobytes())
            frame_count += 1
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("video encoder failed")
        temporary.replace(output)
    finally:
        if writer and writer.poll() is None:
            if writer.stdin and not writer.stdin.closed:
                writer.stdin.close()
            writer.terminate()
            try:
                writer.wait(timeout=5)
            except subprocess.TimeoutExpired:
                writer.kill()
                writer.wait()
        env.close()
    receipt = {
        "video": str(output), "sha256": sha256(output), "source_episode": str(record["source"]),
        "source_episode_sha256": sha256(record["source"]), "source_analysis": str(record["report_source"]),
        "source_scores": str(record["score_source"]), "method": "replay_of_recorded_actions",
        "selection": record.get("selection", "same task and initial state; nominal success versus layout failure"),
        "display_title": TITLES[meta["shift"]],
        "policy": "smolvla", "suite": meta["suite"], "task_id": meta["task_id"],
        "init_id": meta["init_id"], "seed": meta["seed"], "shift": meta["shift"],
        "success": expected, "simulation_steps": len(record["actions"]), "fps": FPS,
        "video_frames": frame_count, "duration_seconds": frame_count / FPS,
        "resolution": [WIDTH, HEIGHT], "render_camera_resolution": [camera_size, camera_size],
        "playback_speed": 1, "opening_hold_seconds": 0.5, "final_hold_seconds": 2,
        "signal": SIGNAL, "smoothing_window": 5, "threshold": record["threshold"],
        "alarm_step_zero_based": record["alarm"], "onset_motion_proxy_step": record["row"]["onset_contact"],
        "max_proprioception_abs_error": max_state_error, "max_progress_abs_error": max_progress_error,
        "outcome_verified": True, "success_steps_zero_based": observed_success_steps,
        "final_goal_audit": final_goal_audit,
        "initial_gripper_command": initial_gripper_command,
        "gripper_history_source": str(record["previous_source"]),
        "appearance_history": record["appearance_history"],
        "visual_feature_checks": visual_checks,
        "pixel_identical_reconstruction_claimed": False,
        "score_source_note": "Original measured scores aligned to the verified recorded action/state trajectory; images are newly rendered.",
        "original_instruction": task.language,
        "source_script_sha256": sha256(__file__),
        "recording_input_metadata": meta,
    }
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("video", "duration_seconds", "success", "max_proprioception_abs_error", "max_progress_abs_error")}), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORKSPACE / "result/paper_baselines_20261116")
    parser.add_argument("--out", type=Path, default=WORKSPACE / "result/presentation_demos/smolvla")
    parser.add_argument("--set", choices=DEMO_SETS, default="pair")
    parser.add_argument("--only", nargs="+", choices=TITLES, help="Render only specified conditions in the selected set")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from fdlib.paper.experiment import prepare_libero_paths
    prepare_libero_paths(args.out)
    encoder = None
    cases = DEMO_SETS[args.set]
    records = {shift: load_recording(args.root, "libero_spatial", task_id, init_id, shift)
               for task_id, init_id, shift, _ in cases}
    ymax = max(1.5, float(np.ceil((max(np.nanmax(r["smooth"] / r["threshold"]) for r in records.values()) + 0.4) * 2) / 2))
    if args.set in ("four-shifts", "success-reference"):
        from fdlib.features import VisualEncoder
        from fdlib.config import VisualConfig
        encoder = VisualEncoder(VisualConfig(extractor="mobilenet_v3_large", device="cuda:0"))
    clips = []
    for task_id, init_id, shift, filename in cases:
        record = records[shift]
        record["plot_ymax"] = ymax
        if args.set == "four-shifts":
            assert not record["row"]["success"], "selected failure case is a success"
            record["camera_size"] = record["protocol"]["camera_size"]
            record["selection"] = "four failure conditions at the same task and initial state; nominal counterpart succeeds"
        elif args.set == "success-reference":
            assert record["row"]["success"], "selected success case is a failure"
            record["camera_size"] = record["protocol"]["camera_size"]
            record["plot_ymax"] = 2.0
            record["audit_on_goal"] = True
            record["selection"] = "nominal success counterpart of the four shift videos: same task 6, init 9, seed 0"
        output = args.out / filename
        if args.only is None or shift in args.only:
            clips.append(render(record, output, encoder=encoder))
        elif output.is_file() and output.with_suffix(".json").is_file():
            old = json.loads(output.with_suffix(".json").read_text())
            assert sha256(output) == old["sha256"]
            clips.append(old)
    state = "complete" if len(clips) == len(cases) else "partial"
    (args.out / "manifest.json").write_text(json.dumps({"status": state, "set": args.set, "clips": clips}, indent=2) + "\n")


if __name__ == "__main__":
    main()
