"""Configuration objects for the runtime failure-detection demo."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class EnvConfig:
    """LIBERO / robosuite environment settings."""

    camera_height: int = 128
    camera_width: int = 128
    control_freq: int = 20
    max_steps: int = 300
    camera_names: Tuple[str, ...] = ("agentview", "robot0_eye_in_hand")
    render_camera: str = "agentview"
    settle_steps: int = 0


@dataclass
class PolicyConfig:
    """Policy interface settings.

    ``kind`` selects an implementation registered in :mod:`fdlib.policies`.
    ``state_retrieval`` is an offline kNN behavioural-cloning stand-in so that
    the whole failure-detection pipeline can be exercised without training;
    learned policies (diffusion / flow / VLA) plug into the same interface.
    """

    kind: str = "state_retrieval"
    horizon: int = 10
    n_samples: int = 8
    monitor_samples: int = 0  # extra draws for nested K ablation; 0 uses n_samples
    n_neighbors: int = 10
    action_jitter: float = 0.02
    time_window: int = 15
    time_weight: float = 0.25
    lock_demo: bool = True
    demo_select: str = "proprio"  # proprio | sim_state (privileged, stand-in only)
    max_demos: int = 20
    seed: int = 0
    execution_horizon: int = 0  # 0 = execute the full chunk; 1 = replan every step


@dataclass
class VisualConfig:
    """Frozen visual encoder used by the observation-density signals."""

    extractor: str = "resnet50"  # resnet50 | resnet101 | random
    device: str = "cuda:0"
    pooling: str = "avgpool"  # avgpool | spatial_tokens
    batch_size: int = 32


@dataclass
class SignalConfig:
    """Settings of the failure signals."""

    knn_k: int = 10
    density: str = "knn"  # knn | gaussian | mahalanobis
    time_window: float = 0.10
    #: number of phase bins J of the time-conditioned density signal
    #: (``0`` = continuous window, ``1`` = no time conditioning).
    time_bins: int = 0
    use_eye_in_hand: bool = True
    visual: VisualConfig = field(default_factory=VisualConfig)


@dataclass
class ConformalConfig:
    """Split-conformal calibration settings."""

    alpha: float = 0.1
    level: str = "step"  # step | episode | both
    cal_fraction: float = 0.5
    alarm_window: int = 5  # run-length smoothing of the alarm rule


@dataclass
class ShiftConfig:
    """One distribution-shift cell of the protocol."""

    name: str
    magnitude: float = 0.5
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DemoConfig:
    """Top level configuration of one demo run."""

    suites: List[str] = field(default_factory=lambda: ["libero_spatial"])
    task_ids: List[int] = field(default_factory=lambda: [0])
    nominal_init_ids: List[int] = field(default_factory=lambda: [0, 1, 2])
    shifted_init_ids: List[int] = field(default_factory=lambda: [0, 1, 2])
    shifts: List[ShiftConfig] = field(
        default_factory=lambda: [
            ShiftConfig("object_layout", 0.5),
            ShiftConfig("occlusion", 0.5),
            ShiftConfig("appearance", 0.5),
            ShiftConfig("paraphrase", 0.5),
        ]
    )
    env: EnvConfig = field(default_factory=EnvConfig)
    #: number of nominal-only probe rollouts used to pick initial states the
    #: offline stand-in policy can actually solve (0 disables the probe)
    competence_probe: int = 10
    n_cal_nominal: int = 2
    n_eval_nominal: int = 2
    max_shifted_inits: int = 3
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    conformal: ConformalConfig = field(default_factory=ConformalConfig)
    out_dir: str = "results/demo"
    save_video: bool = True
    video_episodes_per_shift: int = 1
    seed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def fast_demo_config() -> DemoConfig:
    """Small preset: 1 suite, 1 task, 2 init states — for quick smoke runs."""
    return DemoConfig(
        suites=["libero_spatial"],
        task_ids=[0],
        nominal_init_ids=[0, 1],
        shifted_init_ids=[0, 1],
        env=EnvConfig(max_steps=250),
    )


def config_from_dict(data: Dict[str, Any]) -> DemoConfig:
    """Rebuild a :class:`DemoConfig` from ``config.json`` (nested dataclasses)."""
    data = dict(data or {})
    nested = {
        "env": EnvConfig,
        "policy": PolicyConfig,
        "conformal": ConformalConfig,
    }
    kwargs: Dict[str, Any] = {}
    for key, value in data.items():
        if key in nested and isinstance(value, dict):
            kwargs[key] = nested[key](**value)
        elif key == "signals" and isinstance(value, dict):
            sig = dict(value)
            vis = sig.pop("visual", None)
            kwargs["signals"] = SignalConfig(
                visual=VisualConfig(**vis) if isinstance(vis, dict) else VisualConfig(),
                **sig,
            )
        elif key == "shifts":
            kwargs["shifts"] = [
                s if isinstance(s, ShiftConfig) else ShiftConfig(**s)
                for s in (value or [])
            ]
        else:
            kwargs[key] = value
    return DemoConfig(**kwargs)
