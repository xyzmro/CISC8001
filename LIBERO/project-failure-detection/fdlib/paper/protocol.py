"""Experiment protocol: everything that defines *which* runs the tables are built from.

One :class:`Protocol` fully determines the numbers in all five tables.  Three presets
exist so that the same code path can produce a paper-scale result set and a feasible
result set on this machine:

``smoke``   ~2 min   — 1 suite, 1 task, 1 seed, tiny budgets (pipeline self-test)
``local``   hours    — 3 suites, 2 tasks, 3 seeds, n_cal=12 (what this machine runs)
``paper``   days     — 3 suites, 10 tasks, 3 seeds, n_cal=100 (the paper's numbers)

Nothing in the analysis/table code knows about presets: it only reads artefacts tagged
with the protocol name (and ``tag``), so a partially finished ``paper`` run and a
complete ``local`` run can coexist under ``runs/``.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

#: the four shift families of the protocol, in the order used by every table
SHIFTS: List[str] = ["object_layout", "occlusion", "paraphrase", "appearance"]

#: shift families that a language-free (per-task) policy can even be exposed to
LANGUAGE_FREE_SHIFTS: List[str] = ["object_layout", "occlusion", "appearance"]

#: severities tried by the tuner; the working point is the one closest to 50% success
SEVERITY_GRID: List[float] = [0.2, 0.3, 0.4, 0.5, 0.65, 0.8]

#: the acceptance band required by Table 1's caption
SEVERITY_BAND = (0.30, 0.70)


@dataclass
class Protocol:
    """One complete experiment design."""

    name: str = "local"
    suites: List[str] = field(
        default_factory=lambda: ["libero_spatial", "libero_object", "libero_goal"]
    )
    #: number of tasks per suite to use (``-1`` = all)
    n_tasks: int = 2
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    shifts: List[str] = field(default_factory=lambda: list(SHIFTS))
    #: policies that the tables can contain
    policies: List[str] = field(default_factory=lambda: ["dp", "fm", "smolvla"])
    #: working severity per shift family; missing entry -> tuned at collection time
    severities: Dict[str, float] = field(default_factory=dict)

    # ---- budgets ---------------------------------------------------------
    n_probe: int = 12          # cap on nominal initial-state attempts across split roles
    n_fit: int = 4             # nominal initial states reserved for detector fitting
    n_cal: int = 12            # attempts reserved for calibration; only successes are used
    n_eval: int = 6            # held-out nominal episodes (FPR_nom)
    n_shift_inits: int = 6     # initial states per shifted cell
    max_steps: int = 300

    # ---- detector settings ----------------------------------------------
    alpha: float = 0.05
    alarm_window: int = 5
    horizon: int = 8           # action-chunk length H
    n_samples: int = 8         # K samples per control step
    monitor_samples: int = 0   # total draws; execution uses only the first n_samples
    demos_per_task: int = 20   # retrieval bank size (learned-policy training is separate)
    knn_k: int = 10
    density: str = "knn"
    time_bins: int = 10        # J of the time-conditioned density signal
    encoder: str = "mobilenet_v3_large"
    execution_horizon: int = 1
    camera_size: int = 256
    settle_steps: int = 10
    include_supervised_baselines: bool = False
    protocol_version: int = 2  # disjoint initial-state groups, assigned before outcomes

    # ---- bookkeeping -----------------------------------------------------
    out_root: str = "runs"
    tag: str = "main"          # separates e.g. the K-sweep from the default run

    # ------------------------------------------------------------------ util
    def applicable_shifts(self, policy: str) -> List[str]:
        """Shift families a policy is exposed to (paraphrase is language-only)."""
        if policy in ("smolvla", "vla", "smolvla_adapter"):
            return list(self.shifts)
        return [s for s in self.shifts if s in LANGUAGE_FREE_SHIFTS]

    def task_ids(self, suite: str) -> List[int]:
        """Task indices used for ``suite`` (``-1``/0 means every task)."""
        if self.n_tasks is not None and self.n_tasks > 0:
            return list(range(int(self.n_tasks)))
        from libero.libero import benchmark

        return list(range(len(benchmark.get_benchmark_dict()[suite]().tasks)))

    # ------------------------------------------------------------------ paths
    @property
    def root(self) -> Path:
        return Path(self.out_root)

    def run_dir(
        self, policy: str, suite: str, seed: int, tag: Optional[str] = None
    ) -> Path:
        return self.root / "episodes" / (tag or self.tag) / policy / suite / f"seed{seed}"

    def analysis_path(
        self, policy: str, suite: str, seed: int, tag: Optional[str] = None
    ) -> Path:
        return (
            self.root
            / "analysis"
            / (tag or self.tag)
            / f"{policy}__{suite}__seed{seed}.npz"
        )

    @property
    def aggregate_dir(self) -> Path:
        return self.root / "aggregate" / self.tag

    @property
    def ckpt_dir(self) -> Path:
        return self.root / "ckpt"

    def to_dict(self) -> Dict:
        return asdict(self)


def allocate_initial_states(n_init: int, proto: Protocol, seed: int, n_tune: int = 0) -> Dict[str, List[int]]:
    """Assign disjoint groups BEFORE observing outcomes, identically across policies.

    Budgets count attempted initial states, not guaranteed successes. If the available
    pool is smaller than requested, shrink proportionally while retaining one initial
    state per requested role. Never reuse fitting/calibration states for evaluation.
    """
    import numpy as np

    requested = {"fit": int(proto.n_fit), "cal": int(proto.n_cal), "eval": int(proto.n_eval)}
    if min(requested.values()) < 1 or n_tune < 0:
        raise ValueError("n_fit, n_cal, n_eval must be positive; n_tune must be nonnegative")
    if n_tune:
        requested["tune"] = int(n_tune)
    capacity = min(int(n_init), int(proto.n_probe)) if proto.n_probe > 0 else int(n_init)
    if capacity < len(requested):
        raise ValueError("not enough initial states for independent fit/cal/eval/tune groups")
    budget = min(capacity, sum(requested.values()))
    allocated = {key: 1 for key in requested}
    for _ in range(budget - len(allocated)):
        key = max(requested, key=lambda k: (requested[k] - allocated[k]) / requested[k])
        allocated[key] += 1
    ids = np.random.default_rng(int(seed)).permutation(int(n_init))[:budget].tolist()
    groups, start = {}, 0
    for key, count in allocated.items():
        groups[key] = ids[start:start + count]
        start += count
    return groups


def get_preset(name: str, **overrides) -> Protocol:
    """Return one of the named presets (with optional field overrides)."""
    name = (name or "local").lower()
    if name == "smoke":
        proto = Protocol(
            name="smoke",
            suites=["libero_spatial"],
            n_tasks=1,
            seeds=[0],
            policies=["knn", "dp"],
            n_probe=6,
            n_fit=2,
            n_cal=2,
            n_eval=2,
            n_shift_inits=2,
            max_steps=200,
            tag="smoke",
        )
    elif name == "local":
        proto = Protocol(name="local", tag="local")
    elif name == "paper":
        proto = Protocol(
            name="paper",
            n_tasks=-1,
            n_probe=40,
            n_cal=100,
            n_eval=20,
            n_shift_inits=20,
            max_steps=300,
            tag="paper",
        )
    elif name == "smolvla_smoke":
        proto = Protocol(
            name=name, tag=name, policies=["smolvla"], suites=["libero_spatial"],
            n_tasks=1, seeds=[0], n_probe=6, n_fit=2, n_cal=2, n_eval=2,
            n_shift_inits=2, max_steps=200, n_samples=2,
        )
    elif name == "cross_arch":
        proto = Protocol(
            name=name, tag=name, n_tasks=-1, n_probe=50, n_fit=8,
            n_cal=24, n_eval=12, n_shift_inits=12, max_steps=300,
        )
    elif name == "paper_baselines":
        proto = Protocol(
            name=name, tag=name, policies=["dp", "knn", "smolvla"],
            n_tasks=-1, n_probe=50, n_fit=8, n_cal=24, n_eval=12,
            n_shift_inits=12, max_steps=300, include_supervised_baselines=True,
            monitor_samples=16, demos_per_task=50,
        )
    else:
        raise ValueError(f"unknown preset {name!r}")
    for key, value in (overrides or {}).items():
        if not hasattr(proto, key):
            raise AttributeError(f"Protocol has no field {key!r}")
        setattr(proto, key, value)
    return proto


def severity_for(proto: Protocol, shift: str) -> float:
    """Working severity of ``shift`` (the tuned value if the collector stored one)."""
    if shift in proto.severities:
        return float(proto.severities[shift])
    return 0.5


def tune_from_curve(
    magnitudes: Sequence[float], success_rates: Sequence[float], target: float = 0.5
) -> Optional[float]:
    """Pick the magnitude whose success rate is closest to ``target``.

    Prefers points inside :data:`SEVERITY_BAND`; falls back to the globally closest
    point when no magnitude lands in the band (the caller records that fact).
    """
    pairs = [(m, s) for m, s in zip(magnitudes, success_rates) if s is not None]
    if not pairs:
        return None
    inside = [p for p in pairs if SEVERITY_BAND[0] <= p[1] <= SEVERITY_BAND[1]]
    pool = inside or pairs
    best = min(pool, key=lambda p: abs(p[1] - target))
    return float(best[0])
