"""Robust path resolution for LIBERO assets.

The public LIBERO release expects ``<datasets>/<suite>/<task>_demo.hdf5`` while
``--download-dir`` based downloads of the HF mirror frequently end up one level
deeper (``<datasets>/<suite>/<suite>/<task>_demo.hdf5``).  This module accepts
both layouts (and an explicit ``LIBERO_DATASET_DIR`` override) so that nothing
has to be moved on disk and ``~/.libero/config.yaml`` is left untouched.
"""

import os
from pathlib import Path
from typing import List, Optional

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent

SUITES = [
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
]


def dataset_roots() -> List[Path]:
    """Candidate dataset roots, most specific first."""
    roots: List[Path] = []
    env_dir = os.environ.get("LIBERO_DATASET_DIR")
    if env_dir:
        roots.append(Path(env_dir))
    try:  # respects ~/.libero/config.yaml
        from libero.libero import get_libero_path

        roots.append(Path(get_libero_path("datasets")))
    except Exception:  # pragma: no cover - libero always importable in practice
        pass
    roots += [REPO_DIR / "datasets", REPO_DIR / "libero" / "datasets"]
    seen, uniq = set(), []
    for root in roots:
        root = Path(os.path.abspath(str(root)))
        if root not in seen:
            seen.add(root)
            uniq.append(root)
    return uniq


def find_demo_file(suite: str, task_name: str) -> Optional[Path]:
    """Return the demonstration hdf5 for ``suite/task_name`` in any layout."""
    fname = f"{task_name}_demo.hdf5"
    for root in dataset_roots():
        for candidate in (root / suite / fname, root / suite / suite / fname):
            if candidate.is_file():
                return candidate
    return None


def bddl_file_path(task) -> Path:
    """Absolute path of a ``benchmark.Task`` bddl file."""
    from libero.libero import get_libero_path

    return Path(
        os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
    )


def init_states_path(task) -> Path:
    """Absolute path of a ``benchmark.Task`` pruned init-state file."""
    from libero.libero import get_libero_path

    return Path(
        os.path.join(
            get_libero_path("init_states"),
            task.problem_folder,
            task.init_states_file,
        )
    )


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_path(*parts) -> Path:
    return PROJECT_DIR.joinpath(*parts)
