"""Figures and videos — the visualisation deliverable of the project.

Everything here is pure matplotlib (+ OpenCV for videos) so the figures can be
regenerated from saved ``.npz`` artefacts with ``scripts/make_figures.py``.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SIGNAL_COLORS = {
    "action_disagreement": "#1f77b4",
    "temporal_inconsistency": "#ff7f0e",
    "obs_density": "#2ca02c",
    "time_state_density": "#d62728",
    "multimodal_anomaly": "#9467bd",
}


def _style() -> None:
    for name in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        try:
            plt.style.use(name)
            return
        except Exception:
            continue


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- protocol viz
def plot_perturbation_preview(
    frames_by_shift: Dict[str, np.ndarray],
    path,
    camera_names: Sequence[str] = ("agentview", "eye-in-hand"),
    fracs: Sequence[float] = (0.05, 0.6),
    title: str = "Distribution-shift protocol: what the policy actually sees",
) -> Path:
    """Rows = shift family, columns = (camera x relative episode time)."""
    _style()
    shifts = sorted(frames_by_shift, key=lambda s: (s != "nominal", s))
    n_cam = frames_by_shift[shifts[0]].shape[1]
    n_col = len(fracs) * n_cam
    fig, axes = plt.subplots(
        len(shifts), n_col, figsize=(2.6 * n_col, 2.6 * len(shifts)), squeeze=False
    )
    for i, shift in enumerate(shifts):
        frames = frames_by_shift[shift]
        T = frames.shape[0]
        for j, frac in enumerate(fracs):
            t = int(min(frac * (T - 1), T - 1))
            for c in range(n_cam):
                ax = axes[i][j * n_cam + c]
                ax.imshow(frames[t, c])
                ax.set_xticks([])
                ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(shift.replace("_", " "), fontsize=10)
                if i == 0:
                    cam = camera_names[c] if c < len(camera_names) else f"cam{c}"
                    ax.set_title(f"{cam}  (t={t}/{T - 1})", fontsize=9)
    fig.suptitle(title, fontsize=12)
    return _save(fig, path)


def plot_signal_timeseries(
    scores: Dict[str, np.ndarray],
    thresholds: Dict[str, float],
    path,
    signals: Sequence[str],
    subtitle: str = "",
    onset: Optional[int] = None,
    title: str = "Failure signals over one episode",
) -> Path:
    """Per-signal traces with the conformal threshold, alarm and true onset."""
    _style()
    fig, axes = plt.subplots(
        len(signals), 1, figsize=(10, 1.9 * len(signals)), sharex=True
    )
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, signals):
        s = np.asarray(scores[name], dtype=float)
        color = SIGNAL_COLORS.get(name, "C0")
        ax.plot(s, lw=1.7, color=color, label="score")
        thr = thresholds.get(name)
        if thr is not None:
            ax.axhline(thr, ls="--", lw=1.2, color="grey", label="conformal thresh.")
            hits = np.nonzero(s > thr)[0]
            if hits.size:
                ax.axvline(hits[0], color="crimson", lw=1.8, label="alarm")
        if onset is not None:
            ax.axvline(onset, color="black", ls=":", lw=1.8, label="failure onset")
        ax.set_ylabel(name.replace("_", "\n"), fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].legend(loc="upper left", fontsize=7, ncol=4, framealpha=0.9)
    axes[-1].set_xlabel("control step")
    fig.suptitle(f"{title}\n{subtitle}", fontsize=11)
    return _save(fig, path)


# ----------------------------------------------------------------- matrix viz
def plot_signal_matrix(
    matrix: Dict[str, Dict[str, float]],
    path,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str = "Episode-level AUROC: signal x shift",
    cmap: str = "viridis",
    vmin: float = 0.4,
    vmax: float = 1.0,
    best_per_column: bool = True,
) -> Path:
    """Heat-map of the proposal's signal x shift matrix (one policy slice)."""
    _style()
    arr = np.full((len(row_labels), len(col_labels)), np.nan)
    for i, r in enumerate(row_labels):
        for j, c in enumerate(col_labels):
            arr[i, j] = matrix.get(c, {}).get(r, np.nan)
    fig, ax = plt.subplots(
        figsize=(1.5 * len(col_labels) + 2.0, 0.8 * len(row_labels) + 2.0)
    )
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels([c.replace("_", "\n") for c in col_labels], fontsize=9)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels([r.replace("_", " ") for r in row_labels], fontsize=9)
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            if np.isnan(arr[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", color="w", fontsize=8)
                continue
            ax.text(
                j,
                i,
                f"{arr[i, j]:.2f}",
                ha="center",
                va="center",
                color="w" if arr[i, j] < 0.75 else "black",
                fontsize=9,
                fontweight="bold",
            )
    if best_per_column and np.isfinite(arr).any():
        for j in range(len(col_labels)):
            col = arr[:, j]
            if np.isfinite(col).any():
                i = int(np.nanargmax(col))
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="crimson", lw=2.2
                    )
                )
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="AUROC (higher = better)")
    ax.set_title(title + "\n(red box = best signal per shift)", fontsize=11)
    return _save(fig, path)


def plot_roc_pr(
    per_signal: Dict[str, Dict[str, np.ndarray]],
    path,
    title: str = "Episode-level detection curves",
) -> Path:
    """ROC (left) and precision-recall (right) curves per signal."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, curves in per_signal.items():
        color = SIGNAL_COLORS.get(name, None)
        label = name.replace("_", " ")
        if "fpr" in curves and "tpr" in curves:
            axes[0].plot(
                curves["fpr"],
                curves["tpr"],
                lw=1.8,
                color=color,
                label=f"{label} (AUROC {curves['auroc']:.2f})",
            )
        if "recall" in curves and "precision" in curves:
            axes[1].plot(
                curves["recall"],
                curves["precision"],
                lw=1.8,
                color=color,
                label=f"{label} (AUPRC {curves['auprc']:.2f})",
            )
    axes[0].plot([0, 1], [0, 1], ls=":", color="grey", label="chance (0.5)")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].set_title("ROC")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-Recall")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle(title, fontsize=12)
    return _save(fig, path)


def plot_lead_time(
    lead_by_signal: Dict[str, List[float]],
    path,
    title: str = "Detection lead time (steps between alarm and failure onset)",
) -> Path:
    """Distribution of lead times per signal (positive = alarm before onset)."""
    _style()
    names = list(lead_by_signal)
    data = [np.asarray(lead_by_signal[n], dtype=float) for n in names]
    fig, ax = plt.subplots(figsize=(1.4 * max(len(names), 2) + 3, 4.2))
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showmeans=True)
    for patch, name in zip(bp["boxes"], names):
        patch.set_facecolor(SIGNAL_COLORS.get(name, "C0"))
        patch.set_alpha(0.55)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data, start=1):
        if vals.size:
            jitter = rng.normal(0, 0.045, vals.size)
            ax.scatter(
                np.full(vals.size, i) + jitter, vals, s=14, color="black", alpha=0.6
            )
    ax.axhline(0, ls="--", color="grey", lw=1.2)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("lead time (steps, + = early)")
    ax.set_title(title, fontsize=11)
    return _save(fig, path)


def plot_score_distributions(
    by_group: Dict[str, Dict[str, np.ndarray]],
    path,
    signals: Sequence[str],
    title: str = "Episode-level detector scores: nominal vs shifted",
) -> Path:
    """Violin plot of episode-level scores per shift group and signal."""
    _style()
    groups = list(by_group)
    fig, axes = plt.subplots(
        1, len(signals), figsize=(2.4 * len(signals) + 2, 4.2), sharey=False
    )
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, signals):
        data = [np.asarray(by_group[g][name], dtype=float) for g in groups]
        parts = ax.violinplot(data, showmeans=True, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(SIGNAL_COLORS.get(name, "C0"))
            body.set_alpha(0.5)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([g.replace("_", "\n") for g in groups], fontsize=7)
        ax.set_title(name.replace("_", " "), fontsize=9)
    axes[0].set_ylabel("episode score (max over steps)")
    fig.suptitle(title, fontsize=11)
    return _save(fig, path)


# ---------------------------------------------------------------- video output
def _draw_sparkline(
    canvas: np.ndarray,
    series: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    threshold: Optional[float],
    cursor: int,
) -> None:
    """Draw a tiny score trace with threshold line and current-step cursor."""
    import cv2

    lo = float(min(series.min(), threshold if threshold is not None else series.min()))
    hi = float(max(series.max(), threshold if threshold is not None else series.max()))
    span = max(hi - lo, 1e-6)
    n = len(series)
    pts = []
    for i in range(min(cursor + 1, n)):
        x = int(x0 + w * (i / max(n - 1, 1)))
        y = int(y0 + h - h * (float(series[i]) - lo) / span)
        pts.append((x, max(min(y, y0 + h), y0)))
    if len(pts) > 1:
        cv2.polylines(canvas, [np.array(pts, np.int32)], False, (60, 60, 60), 1)
    if threshold is not None:
        ty = int(y0 + h - h * (float(threshold) - lo) / span)
        cv2.line(canvas, (x0, ty), (x0 + w, ty), (80, 80, 200), 1)
    if pts:
        cv2.circle(canvas, pts[-1], 3, (30, 30, 220), -1)


def write_rollout_video(
    frames: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    alarm_step: Optional[int],
    path,
    onset: Optional[int] = None,
    signal_name: str = "score",
    subtitle: str = "",
    fps: int = 10,
) -> Path:
    """Camera video with signal trace, conformal threshold, alarm and onset."""
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = np.asarray(frames)
    T, n_cam, H, W, _ = frames.shape
    header, strip = 26, 58
    canvas_w, canvas_h = n_cam * W, H + header + strip
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (canvas_w, canvas_h)
    )
    scores = np.asarray(scores, dtype=float)
    for t in range(T):
        canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
        for c in range(n_cam):
            img = cv2.cvtColor(frames[t, c], cv2.COLOR_RGB2BGR)
            canvas[header : header + H, c * W : (c + 1) * W] = img
        alarmed = alarm_step is not None and t >= alarm_step
        color = (30, 30, 220) if alarmed else (40, 40, 40)
        cv2.putText(
            canvas,
            f"{subtitle} | step {t}/{T - 1}",
            (6, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "ALARM: failure imminent" if alarmed else "nominal",
            (max(canvas_w - 250, 10), 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2 if alarmed else 1,
            cv2.LINE_AA,
        )
        if alarmed:
            cv2.rectangle(
                canvas, (0, header), (canvas_w - 1, header + H - 1), (30, 30, 220), 3
            )
        _draw_sparkline(
            canvas,
            scores,
            x0=8,
            y0=header + H + 6,
            w=canvas_w - 130,
            h=strip - 12,
            threshold=threshold,
            cursor=t,
        )
        cv2.putText(
            canvas,
            f"{signal_name}: {scores[t]:.3f}",
            (max(canvas_w - 118, 10), header + H + 6 + strip // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        if onset is not None and 0 <= onset < T:
            x = int(8 + (canvas_w - 130) * (onset / max(T - 1, 1)))
            cv2.line(
                canvas,
                (x, header + H + 4),
                (x, header + H + strip - 6),
                (0, 0, 0),
                1,
            )
        writer.write(canvas)
    writer.release()
    return path



