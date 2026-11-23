"""Inspectable experiment plans and prerequisite checks; never downloads a model."""

import importlib.util
import json
import os
import sys
from importlib import metadata
from pathlib import Path

from fdlib.paper.smolvla import DEFAULT_CHECKPOINT, DEFAULT_REVISION, SmolVLAInputConfig

REPO = Path(__file__).resolve().parents[3]


def build_plan(proto, tasks=None, checkpoint=None, revision=None, input_config=None):
    task_ids = {}
    for suite in proto.suites:
        available = sorted((REPO / "libero/libero/bddl_files" / suite).glob("*.bddl"))
        ids = list(tasks) if tasks is not None else list(range(
            min(proto.n_tasks, len(available)) if proto.n_tasks > 0 else len(available)))
        if not ids or any(i < 0 or i >= len(available) for i in ids):
            raise ValueError(f"invalid tasks for {suite}: {ids}")
        task_ids[suite] = ids
    checkpoint = checkpoint or os.environ.get("SMOLVLA_CKPT") or DEFAULT_CHECKPOINT
    return {
        "status": "planned_not_executed",
        "protocol": proto.to_dict(),
        "tasks": task_ids,
        "policy_shift_matrix": {p: proto.applicable_shifts(p) for p in proto.policies},
        "smolvla": {
            "checkpoint": checkpoint,
            "revision": revision or (DEFAULT_REVISION if checkpoint == DEFAULT_CHECKPOINT else "main_or_local"),
            "inputs": vars(SmolVLAInputConfig.load(input_config)),
            "reference_api": "lerobot==0.4.3",
            "model_url": "https://huggingface.co/lerobot/smolvla_libero",
        },
        "detectors": {"fit": "successful nominal fit split",
                      "calibrate": "successful nominal cal split",
                      "test": "held-out initial states, nominal and shifted",
                      "supervised_ensemble": proto.include_supervised_baselines},
        "notes": [
            "SmolVLA uses a flow-matching action expert; VLA and FM are not disjoint categories.",
            "Budgets count attempts per task; report actual successful calibration counts.",
            "At alpha=0.05 fewer than 19 calibration episodes gives an infinite threshold.",
            "Motion-based failure onset is a proxy; episode AUROC alone does not establish early warning.",
            "Published SmolVLA and reduced-scale DP/FM differ in pretraining and capacity.",
        ],
    }


def check_prerequisites(plan, device="cuda:0"):
    errors, versions = [], {}
    needs_vla = "smolvla" in plan["protocol"]["policies"]
    if needs_vla and not (3, 10) <= sys.version_info[:2] < (3, 13):
        errors.append("Use a separate Python 3.10-3.12 environment for the pinned LeRobot stack")
    packages = {"numpy": "numpy", "torch": "torch", "torchvision": "torchvision",
                "mujoco": "mujoco", "robosuite": "robosuite", "h5py": "h5py",
                "bddl": "bddl", "gym": "gym", "easydict": "easydict",
                "yaml": "PyYAML", "matplotlib": "matplotlib"}
    if needs_vla:
        packages.update({"lerobot": "lerobot", "transformers": "transformers",
                         "huggingface_hub": "huggingface-hub", "safetensors": "safetensors"})
    for module, distribution in packages.items():
        if importlib.util.find_spec(module) is None:
            errors.append(f"missing dependency: {distribution}")
            continue
        try:
            versions[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            versions[distribution] = "unknown"
    if needs_vla and versions.get("lerobot") not in (None, "0.4.3"):
        errors.append("This adapter targets lerobot==0.4.3; use the documented environment")
    if importlib.util.find_spec("torch"):
        try:
            import torch
            if device.startswith("cuda") and not torch.cuda.is_available():
                errors.append("CUDA is unavailable (use --device cpu only if CPU inference is intended)")
        except Exception as exc:
            errors.append(f"torch import failed: {exc}")
    checkpoint = plan["smolvla"]["checkpoint"]
    path = Path(checkpoint).expanduser()
    if needs_vla and (path.is_dir() or path.is_absolute() or checkpoint.startswith(".")):
        for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
            if not (path / name).is_file():
                errors.append(f"missing checkpoint file: {path / name}")
    return {"status": "blocked" if errors else "prerequisites_present_not_runtime_validated",
            "python": sys.executable, "device": device, "versions": versions,
            "errors": errors, "plan": plan}


def prepare_libero_paths(out_root):
    """Use a run-local LIBERO path file, avoiding the upstream interactive prompt."""
    if os.environ.get("LIBERO_CONFIG_PATH"):
        path = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"LIBERO_CONFIG_PATH has no config.yaml: {path}")
        return path
    root = REPO / "libero/libero"
    folder = Path(out_root).resolve() / "libero_config"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    # JSON is valid YAML; no dependency or import of LIBERO is needed here.
    path.write_text(json.dumps({
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"), "assets": str(root / "assets"),
        "datasets": os.environ.get("LIBERO_DATASET_DIR", str(REPO / "datasets")),
    }, indent=2) + "\n")
    os.environ["LIBERO_CONFIG_PATH"] = str(folder)
    return path
