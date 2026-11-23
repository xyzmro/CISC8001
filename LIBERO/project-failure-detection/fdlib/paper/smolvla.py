"""SmolVLA experiment adapter for the LeRobot 0.4.3 processor/chunk API.

The official LIBERO checkpoint is pinned. Its processors (including normalization
statistics and tokenizer) are loaded from the same snapshot as the model. No call to
select_action is used: each observation is decoded with K independent noise samples.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from fdlib.config import PolicyConfig
from fdlib.envs import obs_proprio, quat2axisangle
from fdlib.policies import BasePolicy, PolicyOutput

DEFAULT_CHECKPOINT = "lerobot/smolvla_libero"
DEFAULT_REVISION = "a24f1f380461b665158d52acd140152c79e8b36d"


@dataclass
class SmolVLAInputConfig:
    camera_map: Dict[str, str] = field(default_factory=lambda: {
        "observation.images.camera1": "agentview_image",
        "observation.images.camera2": "robot0_eye_in_hand_image",
    })
    state_mode: str = "eef_axis_angle"  # xyz (3), axis-angle (3), fingers (2)
    image_transform: str = "rotate180"  # official LeRobot LIBERO convention

    @classmethod
    def load(cls, path=None):
        return cls(**json.loads(Path(path).read_text())) if path else cls()


def prepare_observation(obs, instruction: str, config: SmolVLAInputConfig) -> Dict:
    """Unbatched numpy input; checkpoint processors do normalization/tokenization."""
    if not instruction.strip():
        raise ValueError("SmolVLA requires a nonempty task instruction")
    batch = {"task": instruction}
    for target, source in config.camera_map.items():
        image = np.asarray(obs[source])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{source} must be an H x W x 3 uint8 RGB image")
        if config.image_transform == "rotate180":
            image = image[::-1, ::-1]
        elif config.image_transform == "flip_vertical":
            image = image[::-1]
        elif config.image_transform != "none":
            raise ValueError(f"unknown image transform: {config.image_transform}")
        batch[target] = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32) / 255.0
    if config.state_mode == "eef_axis_angle":
        state = np.concatenate([
            np.asarray(obs["robot0_eef_pos"]).ravel(),
            quat2axisangle(obs["robot0_eef_quat"]),
            np.asarray(obs["robot0_gripper_qpos"]).ravel(),
        ])
    elif config.state_mode == "proprio":
        state = obs_proprio(obs)
    else:
        raise ValueError(f"unknown state_mode: {config.state_mode}")
    if not np.isfinite(state).all():
        raise ValueError("non-finite robot state")
    batch["observation.state"] = np.asarray(state, dtype=np.float32)
    return batch


def resolve_checkpoint(checkpoint=None, revision=None):
    """Resolve once, so model and processor files cannot come from different commits."""
    checkpoint = str(checkpoint or os.environ.get("SMOLVLA_CKPT") or DEFAULT_CHECKPOINT)
    local = Path(checkpoint).expanduser()
    if local.is_dir():
        return str(local.resolve()), {"checkpoint": str(local.resolve()), "revision": "local"}
    if local.is_absolute() or checkpoint.startswith("."):
        raise FileNotFoundError(f"SmolVLA checkpoint directory does not exist: {local}")
    from huggingface_hub import snapshot_download

    revision = revision or (DEFAULT_REVISION if checkpoint == DEFAULT_CHECKPOINT else "main")
    snapshot = snapshot_download(
        repo_id=checkpoint, revision=revision,
        allow_patterns=["*.json", "*.safetensors"],
    )
    return snapshot, {"checkpoint": checkpoint, "revision": Path(snapshot).name}



class SmolVLAPolicy(BasePolicy):
    kind = "smolvla"

    def __init__(self, ckpt_path=None, cfg: Optional[PolicyConfig] = None,
                 device="cuda:0", action_low=None, action_high=None,
                 input_config=None, revision=None):
        try:
            import torch
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Inner
            from lerobot.policies.factory import make_pre_post_processors
        except ImportError as exc:
            raise RuntimeError(
                "SmolVLA requires the separate Python >=3.10 environment described in "
                "paper/experiments/smolvla/README.md (lerobot[smolvla]==0.4.3)."
            ) from exc
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select --device cpu explicitly for CPU inference")
        snapshot, identity = resolve_checkpoint(ckpt_path, revision)
        model_config = PreTrainedConfig.from_pretrained(snapshot)
        model_config.device = str(self.device)
        self.inner = Inner.from_pretrained(snapshot, config=model_config, strict=True).to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.inner.config, pretrained_path=snapshot,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self._configure(cfg or PolicyConfig(), action_low, action_high,
                        SmolVLAInputConfig.load(input_config))
        self._chunk_replay = None
        if self.device.type == "cuda" and os.environ.get("SMOLVLA_CUDA_REPLAY") == "1":
            from fdlib.paper.smolvla_fast import CudaChunkReplay
            self._chunk_replay = CudaChunkReplay(self.inner)
        self.metadata = {**identity, "input_config": asdict(self.input_config),
                         "native_horizon": self.native_horizon,
                         "monitor_horizon": self.horizon,
                         "execution_horizon": self.execution_horizon,
                         "execution_samples": self.n_samples,
                         "monitor_samples": self.monitor_samples,
                         "sampling": "independent_noise_full_chunks",
                         "architecture": "VLM + flow_matching_action_expert"}
        if self._chunk_replay is not None:
            self.metadata["inference_backend"] = "cuda_graph_exact_operation_replay"

    def _configure(self, cfg, action_low, action_high, input_config):
        """Validate the checkpoint contract before starting any rollout."""
        import torch

        self.cfg = cfg
        self.input_config = input_config
        self.horizon, self.n_samples = int(cfg.horizon), int(cfg.n_samples)
        self.monitor_samples = max(self.n_samples, int(cfg.monitor_samples))
        self.native_horizon = int(self.inner.config.chunk_size)
        self.execution_horizon = int(cfg.execution_horizon or self.horizon)
        if not 1 <= self.execution_horizon <= self.horizon <= self.native_horizon:
            raise ValueError("require 1 <= execution_horizon <= horizon <= checkpoint chunk_size")
        if self.n_samples < 1:
            raise ValueError("n_samples must be positive")
        self.action_dim = int(self.inner.config.action_feature.shape[0])
        if self.action_dim != 7:
            raise ValueError(f"LIBERO needs 7 actions; checkpoint has {self.action_dim}")
        inputs = self.inner.config.input_features
        cameras = set(self.inner.config.image_features)
        if cameras != set(input_config.camera_map):
            raise ValueError(f"camera mapping {set(input_config.camera_map)} != checkpoint {cameras}")
        expected_state = 8 if input_config.state_mode == "eef_axis_angle" else 15
        if tuple(inputs["observation.state"].shape) != (expected_state,):
            raise ValueError("state representation does not match checkpoint; set --smolvla-config")
        if getattr(self.inner.config, "rtc_config", None) is not None:
            raise ValueError("this controlled experiment requires synchronous inference (rtc_config=null)")
        self.action_low = np.full(7, -1.0, np.float32) if action_low is None else np.asarray(action_low)
        self.action_high = np.full(7, 1.0, np.float32) if action_high is None else np.asarray(action_high)
        self.generator = torch.Generator(device=self.device)
        self.set_seed(cfg.seed)
        self.instruction = ""
        self.reset()

    def set_seed(self, seed):
        super().set_seed(seed)
        self.generator.manual_seed(int(seed))

    def set_instruction(self, instruction):
        self.instruction = str(instruction)

    def set_task(self, task):
        self.set_instruction(task)

    def reset(self, obs=None):
        self._plan = self._samples = None
        self._cursor = 0
        self.inner.reset()
        for processor in (self.preprocess, self.postprocess):
            if hasattr(processor, "reset"):
                processor.reset()

    def act(self, obs, step, sim_state=None):
        import torch

        replan = self._plan is None or self._cursor >= self.execution_horizon
        if replan:
            raw = prepare_observation(obs, self.instruction, self.input_config)
            raw = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in raw.items()}
            batch = self.preprocess(raw)
            # Tokenize and normalize once, then give every decode the SAME observation.
            noise = torch.randn(
                (self.monitor_samples, self.native_horizon, int(self.inner.config.max_action_dim)),
                generator=self.generator, device=self.device, dtype=torch.float32,
            )
            with torch.no_grad():
                batch = {k: (v.repeat((self.monitor_samples,) + (1,) * (v.ndim - 1))
                             if torch.is_tensor(v) and v.ndim and v.shape[0] == 1 else v)
                         for k, v in batch.items()}
                replay = getattr(self, "_chunk_replay", None)
                decoded = (replay(batch, noise) if replay is not None
                           else self.inner.predict_action_chunk(batch, noise=noise))
                decoded = self.postprocess(decoded)
            chunks = decoded.detach().cpu().float().numpy()
            if chunks.shape != (self.monitor_samples, self.native_horizon, 7):
                raise ValueError(f"invalid SmolVLA chunk shape {chunks.shape}")
            if not np.isfinite(chunks).all():
                raise ValueError("SmolVLA produced non-finite actions")
            chunks = np.clip(chunks[:, :self.horizon], self.action_low, self.action_high)
            candidates = chunks[:self.n_samples]
            centre = candidates.mean(axis=0)
            medoid = int(np.argmin(((candidates - centre) ** 2).sum(axis=(1, 2))))
            self._plan, self._samples, self._cursor = chunks[medoid], chunks, 0
        cursor = self._cursor
        remaining = self._plan[cursor:]
        samples = self._samples[:, cursor:]
        if cursor:
            remaining = np.concatenate([remaining, np.repeat(remaining[-1:], cursor, axis=0)])
            samples = np.concatenate([samples, np.repeat(samples[:, -1:], cursor, axis=1)], axis=1)
        self._cursor += 1
        return PolicyOutput(remaining.astype(np.float32), samples.astype(np.float32),
                            {"n_samples": float(self.n_samples), "replan": float(replan)})
