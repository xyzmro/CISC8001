"""Select active runs without changing the identity of already collected data."""
import json
from pathlib import Path


def active_seeds(root, seeds=None):
    if seeds is None:
        path = Path(root) / "active_scope.json"
        seeds = json.loads(path.read_text())["seeds"] if path.exists() else [0, 1, 2]
    seeds = list(seeds)
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or seed < 0 for seed in seeds)):
        raise ValueError("active seeds must be distinct nonnegative integers")
    return seeds
