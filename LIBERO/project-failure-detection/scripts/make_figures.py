"""Regenerate every figure and video from saved artefacts (no simulation).

Reads ``<out_dir>/config.json`` and ``<out_dir>/episodes/*.npz``, refits the
signals + conformal thresholds on the nominal calibration episodes, recomputes
the metrics and rewrites

    <out_dir>/metrics.json, figures/*.png, videos/*.mp4

This is how you iterate on plots quickly: the expensive rollouts are never
repeated.  Videos also need the ``<out_dir>/frames/*.npy`` files saved by the
rollout run.

Usage
-----
    python scripts/make_figures.py --out-dir results/demo
    python scripts/make_figures.py --out-dir results/smoke --no-video
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def _load_run_demo():
    """Import ``scripts/run_demo.py`` (the figure code lives next to it)."""
    spec = importlib.util.spec_from_file_location(
        "run_demo", PROJECT_DIR / "scripts" / "run_demo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default=str(PROJECT_DIR / "results" / "demo"))
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    config_path = out_dir / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"missing {config_path}; run scripts/run_demo.py first")

    rd = _load_run_demo()
    from fdlib.config import config_from_dict
    from fdlib.rollouts import load_episode
    from fdlib.scoring import SIGNALS

    cfg = config_from_dict(json.loads(config_path.read_text()))
    cfg.save_video = not args.no_video

    episode_paths = sorted((out_dir / "episodes").glob("*.npz"))
    if not episode_paths:
        raise SystemExit(f"no episodes in {out_dir / 'episodes'}")
    episodes = [load_episode(p) for p in episode_paths]
    print(f"[load] {len(episodes)} episodes from {out_dir / 'episodes'}")

    scorer, conformal = rd.fit_detectors(cfg, episodes)
    report, scores, ep_score, labels, alarms = rd.evaluate(
        cfg, episodes, scorer, conformal
    )
    report["episodes"] = [
        {
            **e.meta,
            "success": bool(e.success),
            "length": e.length,
            "onset": e.onset,
            "onset_alt": e.onset_alt,
            "final_progress": float(e.progress[-1]) if e.progress.size else 0.0,
        }
        for e in episodes
    ]
    report["config"] = cfg.to_dict()
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"[metrics] -> {out_dir / 'metrics.json'}")

    rd.make_figures(
        cfg, episodes, report, scores, ep_score, labels, alarms,
        out_dir / "frames", out_dir,
    )
    rd.print_summary(report, cfg)
    return report


if __name__ == "__main__":
    main()
