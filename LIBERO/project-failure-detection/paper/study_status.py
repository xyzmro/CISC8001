"""Print actual SmolVLA progress, using saved real episodes (not inferred results)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdlib.paper.scope import active_seeds

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "result/paper_baselines_20261116"


def status(root):
    root = Path(root).resolve()
    seeds = active_seeds(root)
    seed_dirs = {f"seed{seed}" for seed in seeds}
    excluded = 0
    counts, successes, seconds, steps = Counter(), Counter(), Counter(), Counter()
    splits = Counter()
    sample_counts = Counter()
    for path in (root / "episodes/paper_baselines/smolvla").glob("*/seed*/*.npz"):
        if path.name.endswith(".tmp.npz"):
            continue
        if path.parent.name not in seed_dirs:
            excluded += 1
            continue
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            suite = meta["suite"]
            counts[suite] += 1
            successes[suite] += int(bool(data["success"]))
            steps[suite] += len(data["actions"])
            seconds[suite] += meta.get("wall_time_s", 0)
            splits[meta["split"] + "/" + meta["shift"]] += 1
            sample_counts[meta.get("policy_info", {}).get("monitor_samples", "unknown")] += 1
    jobs_file = root / "jobs.json"
    jobs = json.loads(jobs_file.read_text()) if jobs_file.exists() else {}
    completion_file = root / "completion.json"
    completion = json.loads(completion_file.read_text()) if completion_file.exists() else {}
    result = {"updated_at": time.time(), "planned_episodes": 920 * 3 * len(seeds),
              "seeds": seeds, "excluded_saved_episodes": excluded,
              "saved_episodes": sum(counts.values()), "saved_steps": sum(steps.values()),
              "successful_episodes": sum(successes.values()), "split_counts": dict(splits),
              "monitor_draw_counts": dict(sample_counts),
              "suites": {suite: {"saved": counts[suite], "planned": 920 * len(seeds),
                                 "successes": successes[suite], "steps": steps[suite],
                                 "rollout_wall_time_s": round(seconds[suite], 2)}
                         for suite in ["libero_spatial", "libero_object", "libero_goal"]},
              "jobs": jobs, "completion": completion}
    target = root / "progress.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()
    progress = status(args.root)
    print(json.dumps({key: value for key, value in progress.items() if key not in ("jobs",)}, indent=2))
